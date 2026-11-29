"""Shared evaluation protocol for saved RCR rankings.

Rankings are scored as integer gallery indices with NumPy. Average precision
keeps the reference float64 arithmetic of ``rcr.evaluation.metrics``: each
positive adds ``hits / rank`` to one running sum, in rank order, so every
per-query value is identical to the scalar definition.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

import numpy as np
import torch

from rcr.common.data import RCRData, required_identity_ids, split_image_ids
from rcr.dataset.cases import CASE_TYPES

RECALL_KS = (1, 5, 10)
_METRIC_KEYS = (
    "id_ap",
    "full_ap",
    *(f"{target}_r{k}" for k in RECALL_KS for target in ("id", "full")),
)
# Rows of positive-rank comparisons per block in TopMSelectionEvaluator.
_RANK_BLOCK = 4096


def candidate_cutoffs(cfg: dict) -> list[int]:
    """Candidate-recall cutoffs: the configured ks plus the retrieval shortlist."""
    cutoffs = set(cfg.get("evaluation", {}).get("candidate_ks", (500,)))
    if "top_m" in cfg.get("retrieval", {}):
        cutoffs.add(cfg["retrieval"]["top_m"])
    return sorted(cutoffs)


def selection_metrics(result: dict) -> dict[str, float]:
    """Validation criterion shared by checkpoint and shortlist selection."""
    full_map = float(result["overall"]["full_map"])
    macro = fmean(float(row["full_map"]) for row in result["by_case"].values())
    return {
        "full_map": full_map,
        "macro_full_map": macro,
        "checkpoint_score": 0.5 * (full_map + macro),
    }


class TopMSelectionEvaluator:
    """Reuse the fixed coarse tail while scoring complete-gallery validation AP.

    The source artifact and labels must first pass evaluate_retrieval_output.
    Candidate orders permute only the existing Top-M; no positive is discarded.
    """

    def __init__(self, samples: Sequence[dict], output: dict):
        gallery = {image: index for index, image in enumerate(output["gallery_ids"])}
        self.width = output["coarse_topm"].shape[1]
        tails, denominators, masks = [], [], []
        for sample, top, coarse in zip(
            samples,
            output["coarse_topm"].numpy(),
            output["coarse_rankings"].numpy(),
            strict=True,
        ):
            positives = {gallery[image] for image in sample["positive_image_ids"]}
            denominators.append(len(positives))
            positive_indices = np.fromiter(positives, dtype=np.int64)
            masks.append(np.isin(top, positive_indices))
            tails.append(
                (
                    np.flatnonzero(np.isin(coarse[self.width :], positive_indices))
                    + self.width
                    + 1
                ).tolist()
            )
        self.positives = torch.from_numpy(np.stack(masks))
        counts = self.positives.sum(1).numpy()
        self._head_rows, self._head_columns = self.positives.nonzero().numpy().T
        starts = counts.cumsum() - counts
        self._head_slots = np.arange(len(self._head_rows)) - starts[self._head_rows]
        self._head_hits = (self._head_slots + 1).astype(np.float64)
        width = max(
            int(count) + len(tail) for count, tail in zip(counts, tails, strict=True)
        )
        self._precision = np.zeros((len(samples), width), dtype=np.float64)
        for index, (count, tail) in enumerate(zip(counts, tails, strict=True)):
            self._precision[index, count : count + len(tail)] = (
                count + np.arange(1, len(tail) + 1, dtype=np.float64)
            ) / np.asarray(tail)
        self._denominators = np.asarray(denominators, dtype=np.float64)
        self.cases = {
            case: [i for i, row in enumerate(samples) if row["case_type"] == case]
            for case in CASE_TYPES
        }

    def evaluate(self, order: torch.Tensor) -> dict:
        """Use the official AP summation order for each shortlist permutation."""
        if order.shape != self.positives.shape or order.device.type != "cpu":
            raise ValueError("selection requires CPU orders aligned with coarse_topm")
        positions = self.positives.gather(1, order).numpy().nonzero()[1] + 1
        return self._summary(positions)

    def evaluate_scores(self, scores: torch.Tensor) -> dict:
        """Evaluate ``argsort(scores, descending=True, stable=True)`` without sorting.

        A positive's 1-based position is one plus the number of larger scores
        plus the equal scores earlier in the coarse shortlist, which is exactly
        the stable descending order. NaN rows use the sort itself.
        """
        if scores.shape != self.positives.shape or scores.device.type != "cpu":
            raise ValueError("selection requires CPU scores aligned with coarse_topm")
        values = scores.detach().numpy()
        if np.isnan(values).any():
            return self.evaluate(
                torch.argsort(scores, dim=1, descending=True, stable=True)
            )
        positions = np.empty(len(self._head_rows), dtype=np.int64)
        columns = np.arange(self.width)
        for start in range(0, len(positions), _RANK_BLOCK):
            rows = self._head_rows[start : start + _RANK_BLOCK]
            heads = self._head_columns[start : start + _RANK_BLOCK]
            candidates = values[rows]
            target = candidates[np.arange(len(rows)), heads][:, None]
            positions[start : start + len(rows)] = (
                1
                + np.count_nonzero(candidates > target, axis=1)
                + np.count_nonzero(
                    (candidates == target) & (columns < heads[:, None]), axis=1
                )
            )
        # Visit each query's positives in rank order, as a sorted shortlist does.
        offsets = self._head_rows * (self.width + 1)
        return self._summary(np.sort(offsets + positions) - offsets)

    def _summary(self, positions: np.ndarray) -> dict:
        precision = self._precision.copy()
        precision[self._head_rows, self._head_slots] = self._head_hits / positions
        # Accumulate positives in official rank order, including the fixed tail.
        # A separately reduced tail sum would change float64 rounding and ties.
        aps = (
            np.add.accumulate(precision, axis=1)[:, -1] / self._denominators
        ).tolist()
        return {
            "overall": {"num_queries": len(aps), "full_map": fmean(aps)},
            "by_case": {
                case: {
                    "num_queries": len(indices),
                    "full_map": fmean(aps[index] for index in indices),
                }
                for case, indices in self.cases.items()
                if indices
            },
        }


def _ranking_error(sample_id) -> str:
    return (
        f"{sample_id}: ranking must contain the full gallery "
        "except the query image, with each image exactly once"
    )


def _rank_positions(matrix: np.ndarray, gallery_size: int) -> np.ndarray:
    """0-based rank of each gallery image per row, or -1 when it is not ranked.

    Index ``gallery_size`` marks padding and is dropped. Rows with repeated
    images have fewer ranked images than entries and are rejected before use.
    """
    positions = np.full((len(matrix), gallery_size + 1), -1, dtype=np.int32)
    positions[np.arange(len(matrix))[:, None], matrix] = np.arange(
        matrix.shape[1], dtype=np.int32
    )
    return positions[:, :gallery_size]


class _IndexRows:
    """Validate equal-length integer rankings (indices in range) all at once."""

    def __init__(self, matrix: np.ndarray, queries: np.ndarray, gallery_size: int):
        self.positions = _rank_positions(matrix, gallery_size)
        known = queries >= 0
        query_positions = self.positions[
            np.arange(len(matrix)), np.where(known, queries, 0)
        ]
        self.distinct = np.count_nonzero(self.positions >= 0, axis=1) == matrix.shape[1]
        self.has_query = known & (query_positions >= 0)
        self.complete = (
            self.distinct & ~self.has_query & (matrix.shape[1] == gallery_size - known)
        )

    def check_complete(self, row, sample_id, query_id):
        if not self.complete[row]:
            raise ValueError(_ranking_error(sample_id))

    def check_subset(self, row, sample_id, query_id):
        if not self.distinct[row]:
            raise ValueError(f"{sample_id}: coarse ranking contains duplicates")
        if self.has_query[row]:
            raise ValueError(
                f"{sample_id}: coarse ranking contains query or unknown image"
            )

    def rank_positions(self, count: int) -> np.ndarray:
        return self.positions


class _NamedRows:
    """Check image-ID rankings exactly as given, then rank their indices."""

    def __init__(self, rankings: Mapping[str, Sequence[str]], gallery: dict):
        self.rankings = rankings
        self.gallery = gallery
        self.gallery_set = gallery.keys()
        self.rows = {}

    def check_complete(self, row, sample_id, query_id):
        ranking = self.rankings[sample_id]
        valid_gallery = self.gallery_set - {query_id}
        if len(ranking) != len(valid_gallery) or set(ranking) != valid_gallery:
            raise ValueError(_ranking_error(sample_id))
        self.rows[row] = ranking

    def check_subset(self, row, sample_id, query_id):
        ranking = self.rankings[sample_id]
        ranked = set(ranking)
        if len(ranking) != len(ranked):
            raise ValueError(f"{sample_id}: coarse ranking contains duplicates")
        if not ranked <= self.gallery_set - {query_id}:
            raise ValueError(
                f"{sample_id}: coarse ranking contains query or unknown image"
            )
        self.rows[row] = ranking

    def rank_positions(self, count: int) -> np.ndarray:
        width = max(map(len, self.rows.values()), default=0)
        matrix = np.full((count, width), len(self.gallery), dtype=np.int64)
        for row, ranking in self.rows.items():
            matrix[row, : len(ranking)] = [self.gallery[image] for image in ranking]
        return _rank_positions(matrix, len(self.gallery))


@dataclass(frozen=True)
class _Labels:
    """Validated targets as (query row, gallery index) pairs and their counts."""

    samples: list[tuple[str, str]]
    identity: tuple[np.ndarray, np.ndarray]
    full: tuple[np.ndarray, np.ndarray]
    num_identity: np.ndarray
    num_full: np.ndarray


def _gallery_index(gallery_ids: Sequence[str], candidate_ks: Sequence[int]) -> dict:
    gallery = {image_id: index for index, image_id in enumerate(gallery_ids)}
    if len(gallery_ids) != len(gallery):
        raise ValueError("gallery_ids must be unique")
    if any(k <= 0 for k in candidate_ks):
        raise ValueError("candidate_ks must be positive")
    return gallery


def _query_labels(samples, gallery_ids, identities_by_image, rankings, coarse):
    """Validate each query in order, exactly as the scalar protocol did."""
    gallery = {image_id: index for index, image_id in enumerate(gallery_ids)}
    images_by_identity = _identity_image_index(gallery_ids, identities_by_image)
    identity_rows, identity_images, full_rows, full_images = [], [], [], []
    num_identity = np.zeros(len(samples), dtype=np.int64)
    num_full = np.zeros_like(num_identity)
    rows = []
    seen_sample_ids = set()

    for row, sample in enumerate(samples):
        sample_id = sample["sample_id"]
        if sample_id in seen_sample_ids:
            raise ValueError(f"duplicate sample_id {sample_id}")
        seen_sample_ids.add(sample_id)

        if sample["case_type"] not in CASE_TYPES:
            raise ValueError(f"{sample_id}: invalid case_type {sample['case_type']!r}")
        query_id = sample["query_image_id"]
        rankings.check_complete(row, sample_id, query_id)

        full_positives = set(sample["positive_image_ids"])
        if not full_positives:
            raise ValueError(f"{sample_id}: no Full Positives")

        id_positives = _identity_positive_set(sample, images_by_identity)
        if not full_positives <= id_positives:
            raise ValueError(
                f"{sample_id}: every Full Positive must also be an ID Positive"
            )
        if coarse is not None:
            coarse.check_subset(row, sample_id, query_id)

        identity_rows += [row] * len(id_positives)
        identity_images += [gallery[image] for image in id_positives]
        full_rows += [row] * len(full_positives)
        full_images += [gallery[image] for image in full_positives]
        num_identity[row] = len(id_positives)
        num_full[row] = len(full_positives)
        rows.append((sample_id, sample["case_type"]))
    return _Labels(
        rows,
        (np.asarray(identity_rows, np.int64), np.asarray(identity_images, np.int64)),
        (np.asarray(full_rows, np.int64), np.asarray(full_images, np.int64)),
        num_identity,
        num_full,
    )


def _positive_ranks(positions, positives):
    """Ranked positives as query rows and ascending 0-based ranks per query."""
    rows, images = positives
    ranks = positions[rows, images].astype(np.int64)
    rows, ranks = rows[ranks >= 0], ranks[ranks >= 0]
    order = np.argsort(rows * (positions.shape[1] + 1) + ranks)
    return rows[order], ranks[order]


def _found(rows, ranks, k, count):
    return np.bincount(rows[ranks < k], minlength=count)


def _average_precisions(rows, ranks, num_positives) -> list[float]:
    """Scalar-identical AP: sequential float64 sums of ``hits / rank`` per row."""
    counts = np.bincount(rows, minlength=len(num_positives))
    slots = np.arange(len(rows)) - (counts.cumsum() - counts)[rows]
    precision = np.zeros((len(num_positives), max(1, int(counts.max(initial=0)))))
    precision[rows, slots] = (slots + 1) / (ranks + 1.0)
    # Trailing zeros leave each running sum unchanged.
    return (np.add.accumulate(precision, axis=1)[:, -1] / num_positives).tolist()


def _evaluation_rows(labels, positions, coarse, candidate_ks) -> list[dict]:
    """Score validated rank positions; ``coarse`` adds candidate recall."""
    count = len(labels.samples)
    columns = {}
    for target, positives, num_positives in (
        ("id", labels.identity, labels.num_identity),
        ("full", labels.full, labels.num_full),
    ):
        rows, ranks = _positive_ranks(positions, positives)
        columns[f"{target}_ap"] = _average_precisions(rows, ranks, num_positives)
        for k in RECALL_KS:
            found = _found(rows, ranks, k, count) > 0
            columns[f"{target}_r{k}"] = found.astype(float).tolist()
    rows = [
        {
            "sample_id": sample_id,
            "case_type": case_type,
            "num_id_positives": num_identity,
            "num_full_positives": num_full,
            **dict(zip(_METRIC_KEYS, values, strict=True)),
        }
        for (sample_id, case_type), num_identity, num_full, *values in zip(
            labels.samples,
            labels.num_identity.tolist(),
            labels.num_full.tolist(),
            *(columns[key] for key in _METRIC_KEYS),
            strict=True,
        )
    ]
    if coarse is None:
        return rows
    ranked, ranks = _positive_ranks(coarse, labels.full)
    for k in candidate_ks:
        found = _found(ranked, ranks, k, count)
        recall = (found / labels.num_full).tolist()
        hit = (found > 0).astype(float).tolist()
        for row, row_recall, row_hit in zip(rows, recall, hit, strict=True):
            row[f"candidate_recall_{k}"] = row_recall
            row[f"candidate_hit_{k}"] = row_hit
    return rows


def _summarize(rows: list[dict], candidate_ks: Sequence[int]) -> dict:
    return {
        "overall": _aggregate_overall(rows, candidate_ks),
        "by_case": _aggregate_cases(rows),
        "per_query": rows,
    }


def evaluate_retrieval_output(
    data: RCRData,
    samples: Sequence[dict],
    output: dict,
    candidate_ks: Sequence[int] = (500,),
    *,
    split: str,
) -> dict:
    """Decode saved rankings and use the official RCR evaluator.

    Coarse shortlist diagnostics are evaluated when ``coarse_topm`` is present.
    """
    gallery_ids = output["gallery_ids"]
    sample_ids = output["sample_ids"]
    expected_sample_ids = [sample["sample_id"] for sample in samples]
    if gallery_ids != split_image_ids(data, split):
        raise ValueError(f"saved gallery_ids do not match the {split} gallery")
    if not set(expected_sample_ids) <= set(data.splits[split]):
        raise ValueError(f"requested samples do not belong to {split}")
    if sample_ids != expected_sample_ids:
        raise ValueError("saved sample_ids do not match the requested samples")

    def decode(rows: torch.Tensor, label: str) -> np.ndarray:
        if not isinstance(rows, torch.Tensor) or rows.ndim != 2:
            raise ValueError(f"{label} must be a two-dimensional tensor")
        if rows.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{label} must contain integer gallery indices")
        if len(rows) != len(sample_ids):
            raise ValueError(f"{label} row count does not match sample_ids")
        if rows.numel() and (rows.min() < 0 or rows.max() >= len(gallery_ids)):
            raise ValueError(f"{label} contains an invalid gallery index")
        return rows.detach().cpu().numpy()

    rankings = decode(output["rankings"], "rankings")
    # CandidateRecall@K uses the complete coarse order, independently of the
    # fine shortlist size. Shortlist-only callers retain their existing input.
    coarse_field = "coarse_rankings" if "coarse_rankings" in output else "coarse_topm"
    coarse = (
        decode(output[coarse_field], coarse_field) if coarse_field in output else None
    )
    candidate_ks = tuple(candidate_ks)
    gallery = _gallery_index(gallery_ids, candidate_ks)
    queries = np.array(
        [gallery.get(sample.get("query_image_id"), -1) for sample in samples],
        dtype=np.int64,
    )
    ranked = _IndexRows(rankings, queries, len(gallery_ids))
    shortlist = (
        None if coarse is None else _IndexRows(coarse, queries, len(gallery_ids))
    )
    identities_by_image = {
        image_id: {
            box["identity_id"] for box in data.gt_head_boxes_by_image.get(image_id, [])
        }
        for image_id in gallery_ids
    }
    labels = _query_labels(samples, gallery_ids, identities_by_image, ranked, shortlist)
    result = _summarize(
        _evaluation_rows(
            labels,
            ranked.positions,
            None if shortlist is None else shortlist.positions,
            candidate_ks,
        ),
        candidate_ks,
    )
    # Proposed outputs retain a full coarse order as well as the shortlist.
    # Reuse the exact same protocol so coarse/fine mAP have the same denominator.
    for field, prefix in (
        ("coarse_rankings", "coarse"),
        ("fine_rankings", "fine"),
        ("fafa_rankings", "fafa"),
    ):
        if field not in output:
            continue
        branch = (
            shortlist
            if field == "coarse_rankings"
            else _IndexRows(decode(output[field], field), queries, len(gallery_ids))
        )
        for row, (sample_id, _) in enumerate(labels.samples):
            branch.check_complete(row, sample_id, None)
        branch_result = _summarize(
            _evaluation_rows(labels, branch.positions, None, ()), ()
        )
        for key, value in branch_result["overall"].items():
            if key != "num_queries":
                result["overall"][f"{prefix}_{key}"] = value
        for case, metrics in branch_result["by_case"].items():
            result["by_case"][case].update(
                {
                    f"{prefix}_{key}": value
                    for key, value in metrics.items()
                    if key != "num_queries"
                }
            )
        for row, branch_row in zip(
            result["per_query"], branch_result["per_query"], strict=True
        ):
            row.update(
                {
                    f"{prefix}_{key}": value
                    for key, value in branch_row.items()
                    if key.startswith(("id_", "full_"))
                }
            )
    return result


def _identity_image_index(gallery_ids, identities_by_image):
    """Index gallery images once for repeated identity-positive lookups."""
    images = defaultdict(set)
    for image_id in gallery_ids:
        for identity in identities_by_image.get(image_id, ()):
            images[identity].add(image_id)
    return images


def _identity_positive_set(sample, images_by_identity):
    required_ids = set(required_identity_ids(sample))
    if not required_ids:
        raise ValueError(f"{sample['sample_id']}: no required identities")
    pools = [images_by_identity.get(identity, set()) for identity in required_ids]
    return set.intersection(*pools) - {sample["query_image_id"]}


def _mean(rows: Sequence[dict], key: str) -> float:
    return fmean(row[key] for row in rows)


def _aggregate_overall(rows: Sequence[dict], candidate_ks: Sequence[int]) -> dict:
    if not rows:
        raise ValueError("cannot aggregate an empty evaluation")

    output = {
        "num_queries": len(rows),
        "id_map": _mean(rows, "id_ap"),
        "id_r1": _mean(rows, "id_r1"),
        "id_r5": _mean(rows, "id_r5"),
        "id_r10": _mean(rows, "id_r10"),
        "full_map": _mean(rows, "full_ap"),
        "full_r1": _mean(rows, "full_r1"),
        "full_r5": _mean(rows, "full_r5"),
        "full_r10": _mean(rows, "full_r10"),
    }
    for k in candidate_ks:
        for metric in ("candidate_recall", "candidate_hit"):
            key = f"{metric}_{k}"
            if key in rows[0]:
                output[key] = _mean(rows, key)
    return output


def _aggregate_cases(rows: Sequence[dict]) -> dict[str, dict]:
    output = {}
    for case_type in CASE_TYPES:
        case_rows = [row for row in rows if row["case_type"] == case_type]
        if not case_rows:
            continue
        output[case_type] = {
            "num_queries": len(case_rows),
            "id_map": _mean(case_rows, "id_ap"),
            "id_r1": _mean(case_rows, "id_r1"),
            "full_map": _mean(case_rows, "full_ap"),
            "full_r1": _mean(case_rows, "full_r1"),
        }
    return output


def evaluate_rankings(
    samples: Sequence[dict],
    gallery_ids: Sequence[str],
    identities_by_image: Mapping[str, set[str]],
    rankings: Mapping[str, Sequence[str]],
    coarse_rankings: Mapping[str, Sequence[str]] | None = None,
    candidate_ks: Sequence[int] = (500,),
) -> dict:
    """Evaluate final rankings and optional coarse rankings.

    The same final ranking is scored against two target sets:
    identity positives and reviewed Full Positives. CandidateRecall@K is a
    proposed-method diagnostic and is computed from the coarse ranking against
    Full Positives.
    """
    gallery = _gallery_index(gallery_ids, candidate_ks)
    ranked = _NamedRows(rankings, gallery)
    coarse = None if coarse_rankings is None else _NamedRows(coarse_rankings, gallery)
    labels = _query_labels(samples, gallery_ids, identities_by_image, ranked, coarse)
    rows = _evaluation_rows(
        labels,
        ranked.rank_positions(len(samples)),
        None if coarse is None else coarse.rank_positions(len(samples)),
        candidate_ks,
    )
    return _summarize(rows, candidate_ks)
