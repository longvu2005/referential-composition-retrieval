"""Ranking objective and canonical evaluation metrics of the reranker."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.evaluate import validate_gallery, validate_ranking
from rcr.evaluation.metrics import masked_average_precision


def listwise_loss(scores: torch.Tensor, full: torch.Tensor) -> torch.Tensor:
    """Mean over Full Positives of softplus(logsumexp(negatives) - positive).

    Lists without a positive, or with only positives, carry no ranking signal
    and are skipped.
    """
    most = int(full.sum(1).max())
    if most == 0:
        return scores.sum() * 0.0
    index = full.float().topk(most, dim=1).indices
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
        "full",
        "same",
        "total",
        "tail_full",
        "tail_same",
        "cand",
        "tail_cand",
        "gallery",
        "query",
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
    for name in ("full", "same"):
        if labels[name].shape != (q, k) or labels[name].dtype != torch.bool:
            raise ValueError(f"{name} must be a boolean tensor matching scores")
    tail = labels["tail_full"]
    if tail.ndim != 2 or tail.shape[0] != q or tail.dtype != torch.bool:
        raise ValueError("tail_full must be a boolean tensor with one row per query")
    if (
        labels["tail_same"].shape != tail.shape
        or labels["tail_same"].dtype != torch.bool
    ):
        raise ValueError("tail_same must be boolean and match tail_full")
    full = torch.cat((labels["full"].cpu(), tail.cpu()), 1)
    same = torch.cat((labels["same"].cpu(), labels["tail_same"].cpu()), 1)
    if (full & ~same).any():
        raise ValueError("every Full Positive must also be an ID Positive")
    total = labels["total"].cpu()
    if (
        total.shape != (q,)
        or not torch.isfinite(total).all()
        or not (total > 0).all()
        or not torch.equal(total, full.sum(1).to(total.dtype))
    ):
        raise ValueError(
            "total must equal the positive count across Top-K and coarse tail"
        )
    for name, shape in (("cand", (q, k)), ("tail_cand", tail.shape), ("query", (q,))):
        if labels[name].shape != shape or labels[name].dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                f"{name} must contain integer gallery indices with shape {shape}"
            )
    gallery = labels["gallery"]
    if gallery.ndim != 1 or gallery.dtype not in (torch.int32, torch.int64):
        raise ValueError("gallery must contain integer image indices")
    gallery_set = validate_gallery(gallery.tolist())
    ranking = torch.cat((labels["cand"].cpu(), labels["tail_cand"].cpu()), 1)
    for sid, query, row in zip(
        ids, labels["query"].tolist(), ranking.tolist(), strict=True
    ):
        validate_ranking(row, gallery_set, query, sid)


def query_metrics(labels: dict, scores: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-query metrics on the complete gallery (re-ranked Top-K plus the coarse tail).

    ``labels`` holds ``full`` and ``same`` (Q, K) for the re-ranked shortlist,
    ``tail_full`` and ``tail_same`` for the rest of the coarse ranking and
    ``total``, the number of Full Positives of each query in the gallery.
    """
    _validate(labels, scores)
    scores = scores.cpu()
    order = scores.argsort(dim=1, descending=True, stable=True)
    full = labels["full"].cpu().gather(1, order)
    same = labels["same"].cpu().gather(1, order)
    tail_full, tail_same = labels["tail_full"].cpu(), labels["tail_same"].cpu()
    total = labels["total"].cpu()
    ones, tail_ones = torch.ones_like(full), torch.ones_like(tail_full)
    return {
        "full_ap": masked_average_precision(
            ones, full, tail_ones, tail_full, total
        ).numpy(),
        "same_id_ap": masked_average_precision(
            same, full, tail_same, tail_full, total
        ).numpy(),
        "full_r1": full[:, 0].double().numpy(),
        "id_r1": same[:, 0].double().numpy(),
    }


def mean_metrics(rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Per-query mean over runs (coarse seeds, fit seeds)."""
    return {key: np.mean([row[key] for row in rows], 0) for key in rows[0]}


def summarize(per_query: dict[str, np.ndarray], cases: np.ndarray) -> dict[str, float]:
    row = {
        "full_map": 100 * float(per_query["full_ap"].mean()),
        "same_id_ap": 100 * float(per_query["same_id_ap"].mean()),
        "full_r1": 100 * float(per_query["full_r1"].mean()),
        "id_r1": 100 * float(per_query["id_r1"].mean()),
    }
    if len(cases) != len(per_query["full_ap"]) or not set(cases) <= set(CASE_TYPES):
        raise ValueError("cases must match queries and use canonical case types")
    for case in CASE_TYPES:
        use = cases == case
        if use.any():
            row[case] = 100 * float(per_query["full_ap"][use].mean())
    row["macro_full_map"] = float(np.mean([row[c] for c in CASE_TYPES if c in row]))
    return {key: round(value, 3) for key, value in row.items()}


def paired_ci(
    differences: np.ndarray, groups: np.ndarray, *, draws: int = 8000, seed: int = 94
):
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
        round(100 * float(differences.mean()), 3),
        round(100 * float(low), 3),
        round(100 * float(high), 3),
    ]
