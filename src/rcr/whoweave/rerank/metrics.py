"""Stage 2 APSI: TRAIN listwise objective and complete-gallery AP/binding
diagnostics."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.evaluate import validate_gallery, validate_ranking
from rcr.evaluation.metrics import masked_average_precision

METRIC_DECIMALS = 3


def listwise_loss(scores: torch.Tensor, full: torch.Tensor) -> torch.Tensor:
    """Mean over Full Positives of softplus(logsumexp(negatives) - positive).

    Lists without a positive, or with only positives, carry no ranking signal
    and are skipped.
    """
    most = int(full.sum(1).max())
    if most == 0:
        return scores.sum() * 0.0
    # Canonical column order resolves equal labels, including padding negatives.
    index = full.to(torch.int8).argsort(dim=1, descending=True, stable=True)[:, :most]
    real = full.gather(1, index)
    positive = scores.gather(1, index)
    others = scores.masked_fill(full, float("-inf")).logsumexp(1, keepdim=True)
    per_list = (F.softplus(others - positive) * real).sum(1) / real.sum(1).clamp_min(1)
    usable = real.any(1) & ~full.all(1)
    if not usable.any():
        return scores.sum() * 0.0
    return per_list[usable].mean()


def _validate(labels, scores):
    required = {
        "full_positive_mask",
        "id_positive_mask",
        "num_full_positives",
        "tail_full_positive_mask",
        "tail_id_positive_mask",
        "candidate_image_indices",
        "tail_image_indices",
        "gallery_image_indices",
        "reference_image_indices",
        "sample_ids",
    }
    if missing := required - labels.keys():
        raise ValueError(
            "complete-gallery metrics require bank fields (including tails): "
            f"{sorted(missing)}"
        )
    if scores.ndim != 2 or not scores.shape[1] or not torch.isfinite(scores).all():
        raise ValueError("scores must be a finite nonempty two-dimensional tensor")
    q, k = scores.shape
    ids = labels["sample_ids"]
    if len(ids) != q or len(set(ids)) != q:
        raise ValueError("sample_ids must be unique and match the query count")
    for name in ("full_positive_mask", "id_positive_mask"):
        if labels[name].shape != (q, k) or labels[name].dtype != torch.bool:
            raise ValueError(f"{name} must be a boolean tensor matching scores")
    tail = labels["tail_full_positive_mask"]
    if tail.ndim != 2 or tail.shape[0] != q or tail.dtype != torch.bool:
        raise ValueError(
            "tail_full_positive_mask must be a boolean tensor with one row per query"
        )
    if (
        labels["tail_id_positive_mask"].shape != tail.shape
        or labels["tail_id_positive_mask"].dtype != torch.bool
    ):
        raise ValueError(
            "tail_id_positive_mask must be boolean and match tail_full_positive_mask"
        )
    full = torch.cat((labels["full_positive_mask"].cpu(), tail.cpu()), 1)
    same = torch.cat(
        (labels["id_positive_mask"].cpu(), labels["tail_id_positive_mask"].cpu()), 1
    )
    if (full & ~same).any():
        raise ValueError("every Full Positive must also be an ID Positive")
    total = labels["num_full_positives"].cpu()
    if (
        total.shape != (q,)
        or not torch.isfinite(total).all()
        or not (total > 0).all()
        or not torch.equal(total, full.sum(1).to(total.dtype))
    ):
        raise ValueError(
            "total must equal the positive count across Top-K and coarse tail"
        )
    for name, shape in (
        ("candidate_image_indices", (q, k)),
        ("tail_image_indices", tail.shape),
        ("reference_image_indices", (q,)),
    ):
        if labels[name].shape != shape or labels[name].dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                f"{name} must contain integer gallery indices with shape {shape}"
            )
    gallery = labels["gallery_image_indices"]
    if gallery.ndim != 1 or gallery.dtype not in (torch.int32, torch.int64):
        raise ValueError("gallery must contain integer image indices")
    gallery_set = validate_gallery(gallery.tolist())
    ranking = torch.cat(
        (labels["candidate_image_indices"].cpu(), labels["tail_image_indices"].cpu()), 1
    )
    for sid, query, row in zip(
        ids, labels["reference_image_indices"].tolist(), ranking.tolist(), strict=True
    ):
        validate_ranking(row, gallery_set, query, sid)


def per_query_gallery_metrics(
    labels: dict, scores: torch.Tensor, *, diagnostics: bool = False
) -> dict[str, np.ndarray]:
    """Per-query metrics on the complete gallery (re-ranked Top-K plus the coarse
    tail).

    ``labels`` holds ``full`` and ``same`` (Q, K) for the re-ranked shortlist,
    ``tail_full_positive_mask`` and ``tail_id_positive_mask`` for the rest of the
    coarse ranking and
    ``total``, the number of Full Positives of each query in the gallery.

    """
    _validate(labels, scores)
    scores = scores.cpu()
    order = scores.argsort(dim=1, descending=True, stable=True)
    full = labels["full_positive_mask"].cpu().gather(1, order)
    same = labels["id_positive_mask"].cpu().gather(1, order)
    tail_full_positive_mask, tail_id_positive_mask = (
        labels["tail_full_positive_mask"].cpu(),
        labels["tail_id_positive_mask"].cpu(),
    )
    total = labels["num_full_positives"].cpu()
    ones, tail_ones = torch.ones_like(full), torch.ones_like(tail_full_positive_mask)
    result = {
        "full_ap": masked_average_precision(
            ones, full, tail_ones, tail_full_positive_mask, total
        ).numpy(),
        "id_filtered_full_ap": masked_average_precision(
            same, full, tail_id_positive_mask, tail_full_positive_mask, total
        ).numpy(),
        "full_r1": full[:, 0].double().numpy(),
        "id_r1": same[:, 0].double().numpy(),
    }
    if not diagnostics:
        return result
    # Diagnostics use this same ranking; no additional model/evaluation pass.
    complete_full = torch.cat((full, tail_full_positive_mask), 1)
    complete_id = torch.cat((same, tail_id_positive_mask), 1)
    initial_full = torch.cat(
        (labels["full_positive_mask"].cpu(), tail_full_positive_mask), 1
    )
    result["candidate_recall_500"] = (
        initial_full[:, :500].sum(1).double() / total.double()
    ).numpy()
    result["candidate_success_at_500"] = initial_full[:, :500].any(1).double().numpy()
    result["has_id_negative"] = (complete_id & ~complete_full).any(1).numpy()
    # Candidate rows retain S_init order. Zero equal scores preserve that order.
    result["initial_full_ap"] = masked_average_precision(
        ones,
        labels["full_positive_mask"].cpu(),
        tail_ones,
        tail_full_positive_mask,
        total,
    ).numpy()
    result["initial_id_filtered_full_ap"] = masked_average_precision(
        labels["id_positive_mask"].cpu(),
        labels["full_positive_mask"].cpu(),
        tail_id_positive_mask,
        tail_full_positive_mask,
        total,
    ).numpy()
    result["initial_id_r1"] = labels["id_positive_mask"][:, 0].cpu().double().numpy()
    result["initial_full_r1"] = (
        labels["full_positive_mask"][:, 0].cpu().double().numpy()
    )
    result["id_ap"] = masked_average_precision(
        ones, same, tail_ones, tail_id_positive_mask, complete_id.sum(1)
    ).numpy()
    for k in (5, 10):
        result[f"full_r{k}"] = complete_full[:, :k].any(1).double().numpy()
        result[f"id_r{k}"] = complete_id[:, :k].any(1).double().numpy()
    return result


def summarize(per_query: dict[str, np.ndarray], cases: np.ndarray) -> dict[str, float]:
    """Percentage metrics from per-query arrays [Q] and case labels [Q]."""
    row = {
        "full_map": 100 * float(per_query["full_ap"].mean()),
        "id_filtered_full_map": 100 * float(per_query["id_filtered_full_ap"].mean()),
        "full_r1": 100 * float(per_query["full_r1"].mean()),
        "id_r1": 100 * float(per_query["id_r1"].mean()),
    }
    for metric, key in (
        ("id_map", "id_ap"),
        ("full_r5", "full_r5"),
        ("full_r10", "full_r10"),
        ("id_r5", "id_r5"),
        ("id_r10", "id_r10"),
    ):
        if key in per_query:
            row[metric] = 100 * float(per_query[key].mean())
    if len(cases) != len(per_query["full_ap"]) or not set(cases) <= set(CASE_TYPES):
        raise ValueError("cases must match queries and use canonical case types")
    for case in CASE_TYPES:
        use = cases == case
        if use.any():
            row[case] = 100 * float(per_query["full_ap"][use].mean())
    row["macro_full_map"] = float(np.mean([row[c] for c in CASE_TYPES if c in row]))
    return {key: round(value, METRIC_DECIMALS) for key, value in row.items()}


def paired_album_bootstrap(
    differences: np.ndarray, groups: np.ndarray, *, draws: int = 8000, seed: int = 94
) -> list[float]:
    """Mean paired difference in points and its 95% album-bootstrap interval."""
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=differences)
    pick = np.random.default_rng(seed).integers(
        0, len(counts), size=(draws, len(counts))
    )
    values = sums[pick].sum(1) / counts[pick].sum(1)
    low, high = np.quantile(values, (0.025, 0.975))
    return [
        round(100 * float(differences.mean()), METRIC_DECIMALS),
        round(100 * float(low), METRIC_DECIMALS),
        round(100 * float(high), METRIC_DECIMALS),
    ]
