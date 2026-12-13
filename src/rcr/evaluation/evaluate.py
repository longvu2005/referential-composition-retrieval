"""Shared evaluation protocol for saved RCR rankings."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean

import torch

from rcr.common.data import RCRData, required_identity_ids, split_image_ids
from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.metrics import (
    average_precision,
    candidate_recall_at_k,
    recall_at_k,
)

RECALL_KS = (1, 5, 10)


def selection_metrics(result: dict) -> dict[str, float]:
    """Validation criterion shared by checkpoint and shortlist selection."""
    full_map = float(result["overall"]["full_map"])
    macro = fmean(float(row["full_map"]) for row in result["by_case"].values())
    return {
        "full_map": full_map,
        "macro_full_map": macro,
        "validation_selection_score": 0.5 * (full_map + macro),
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

    Coarse shortlist diagnostics are evaluated when ``shortlist_indices`` is present.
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

    def decode(rows: torch.Tensor, label: str) -> dict[str, list[str]]:
        if not isinstance(rows, torch.Tensor) or rows.ndim != 2:
            raise ValueError(f"{label} must be a two-dimensional tensor")
        if rows.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{label} must contain integer gallery indices")
        if len(rows) != len(sample_ids):
            raise ValueError(f"{label} row count does not match sample_ids")
        decoded = {}
        for sample_id, row in zip(sample_ids, rows, strict=True):
            indices = row.tolist()
            if any(index < 0 or index >= len(gallery_ids) for index in indices):
                raise ValueError(f"{label} contains an invalid gallery index")
            decoded[sample_id] = [gallery_ids[index] for index in indices]
        return decoded

    rankings = decode(output["rankings"], "rankings")
    # CandidateRecall@K uses the complete coarse order, independently of the
    # fine shortlist size. Shortlist-only callers retain their existing input.
    coarse_field = (
        "initial_rankings" if "initial_rankings" in output else "shortlist_indices"
    )
    coarse = (
        decode(output[coarse_field], coarse_field) if coarse_field in output else None
    )
    identities_by_image = {
        image_id: {
            box["identity_id"] for box in data.gt_head_boxes_by_image.get(image_id, [])
        }
        for image_id in gallery_ids
    }
    result = evaluate_rankings(
        samples,
        gallery_ids,
        identities_by_image,
        rankings,
        initial_rankings=coarse,
        candidate_ks=tuple(candidate_ks),
    )
    # WhoWeave outputs retain a full coarse order as well as the shortlist.
    # Reuse the exact same protocol so coarse/fine mAP have the same denominator.
    if "initial_rankings" in output:
        branch = evaluate_rankings(
            samples, gallery_ids, identities_by_image, coarse, candidate_ks=()
        )
        result["overall"].update(
            {
                f"initial_{key}": value
                for key, value in branch["overall"].items()
                if key != "num_queries"
            }
        )
        for case, metrics in branch["by_case"].items():
            result["by_case"][case].update(
                {
                    f"initial_{key}": value
                    for key, value in metrics.items()
                    if key != "num_queries"
                }
            )
        for row, coarse_row in zip(
            result["per_query"], branch["per_query"], strict=True
        ):
            row.update(
                {
                    f"initial_{key}": value
                    for key, value in coarse_row.items()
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


def validate_gallery(gallery_ids):
    """Return a unique gallery set shared by canonical and packed evaluation."""
    gallery = set(gallery_ids)
    if len(gallery_ids) != len(gallery):
        raise ValueError("gallery_ids must be unique")
    return gallery


def validate_ranking(ranking, gallery, query_id, sample_id):
    """Require every eligible gallery image exactly once, excluding the query."""
    valid = gallery - {query_id}
    if len(ranking) != len(valid) or set(ranking) != valid:
        raise ValueError(
            f"{sample_id}: ranking must contain the full gallery "
            "except the query image, with each image exactly once"
        )


def positive_sets(sample, images_by_identity):
    """The shared Full/Same-ID label contract for evaluation and evidence banks."""
    full = set(sample["positive_image_ids"])
    if not full:
        raise ValueError(f"{sample['sample_id']}: no Full Positives")
    same = _identity_positive_set(sample, images_by_identity)
    if not full <= same:
        raise ValueError(
            f"{sample['sample_id']}: every Full Positive must also be an ID Positive"
        )
    return full, same


def _mean(rows: Sequence[dict], key: str) -> float:
    return fmean(row[key] for row in rows)


def _aggregate_overall(rows: Sequence[dict], candidate_ks: Sequence[int]) -> dict:
    if not rows:
        raise ValueError("cannot aggregate_results an empty evaluation")

    output = {
        "num_queries": len(rows),
        "id_map": _mean(rows, "id_ap"),
        "id_r1": _mean(rows, "id_r1"),
        "id_r5": _mean(rows, "id_r5"),
        "id_r10": _mean(rows, "id_r10"),
        "full_map": _mean(rows, "full_ap"),
        "id_filtered_full_map": _mean(rows, "id_filtered_full_ap"),
        "full_r1": _mean(rows, "full_r1"),
        "full_r5": _mean(rows, "full_r5"),
        "full_r10": _mean(rows, "full_r10"),
    }
    subset = [
        row for row in rows if row["num_id_positives"] > row["num_full_positives"]
    ]
    output["id_negative_subset_n"] = len(subset)
    output["id_negative_subset_full_map"] = _mean(subset, "full_ap") if subset else None
    means = [
        _mean([r for r in rows if r["case_type"] == c], "full_ap")
        for c in CASE_TYPES
        if any(r["case_type"] == c for r in rows)
    ]
    output["macro_full_map"] = fmean(means) if len(means) == len(CASE_TYPES) else None
    for k in candidate_ks:
        for metric in ("candidate_recall", "candidate_success_at"):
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
            "id_filtered_full_map": _mean(case_rows, "id_filtered_full_ap"),
            "full_r1": _mean(case_rows, "full_r1"),
        }
    return output


def evaluate_rankings(
    samples: Sequence[dict],
    gallery_ids: Sequence[str],
    identities_by_image: Mapping[str, set[str]],
    rankings: Mapping[str, Sequence[str]],
    initial_rankings: Mapping[str, Sequence[str]] | None = None,
    candidate_ks: Sequence[int] = (500,),
) -> dict:
    """Evaluate final rankings and optional coarse rankings.

    The same final ranking is scored against two target sets:
    identity positives and reviewed Full Positives. CandidateRecall@K is a
    WhoWeave diagnostic and is computed from the coarse ranking against
    Full Positives.
    """

    gallery_set = validate_gallery(gallery_ids)
    if any(k <= 0 for k in candidate_ks):
        raise ValueError("candidate_ks must be positive")

    images_by_identity = _identity_image_index(gallery_ids, identities_by_image)
    rows = []
    seen_sample_ids = set()

    for sample in samples:
        sample_id = sample["sample_id"]
        if sample_id in seen_sample_ids:
            raise ValueError(f"duplicate sample_id {sample_id}")
        seen_sample_ids.add(sample_id)

        if sample["case_type"] not in CASE_TYPES:
            raise ValueError(f"{sample_id}: invalid case_type {sample['case_type']!r}")
        query_id = sample["query_image_id"]
        valid_gallery = gallery_set - {query_id}
        ranking = rankings[sample_id]
        validate_ranking(ranking, gallery_set, query_id, sample_id)
        full_positives, id_positives = positive_sets(sample, images_by_identity)

        row = {
            "sample_id": sample_id,
            "case_type": sample["case_type"],
            "num_id_positives": len(id_positives),
            "num_full_positives": len(full_positives),
            "id_ap": average_precision(ranking, id_positives),
            "full_ap": average_precision(ranking, full_positives),
            "id_filtered_full_ap": average_precision(
                [image for image in ranking if image in id_positives], full_positives
            ),
        }
        for k in RECALL_KS:
            row[f"id_r{k}"] = recall_at_k(ranking, id_positives, k)
            row[f"full_r{k}"] = recall_at_k(ranking, full_positives, k)

        if initial_rankings is not None:
            coarse = initial_rankings[sample_id]
            coarse_set = set(coarse)
            if len(coarse) != len(coarse_set):
                raise ValueError(f"{sample_id}: coarse ranking contains duplicates")
            if not coarse_set <= valid_gallery:
                raise ValueError(
                    f"{sample_id}: coarse ranking contains query or unknown image"
                )
            for k in candidate_ks:
                row[f"candidate_recall_{k}"] = candidate_recall_at_k(
                    coarse, full_positives, k
                )
                row[f"candidate_success_at_{k}"] = recall_at_k(
                    coarse, full_positives, k
                )

        rows.append(row)

    return {
        "overall": _aggregate_overall(rows, candidate_ks),
        "by_case": _aggregate_cases(rows),
        "per_query": rows,
    }
