"""Initial retrieval and the four correspondence base components."""

from __future__ import annotations

import torch
from torch import Tensor


def gallery_population_zscore(scores: Tensor, support: Tensor) -> Tensor:
    """Population z-score per query over the non-self split gallery."""
    scores = scores.float().masked_fill(~support, 0)
    count = support.sum(1, keepdim=True).clamp_min(1)
    centered = (scores - scores.sum(1, keepdim=True) / count).masked_fill(~support, 0)
    scale = (centered.square().sum(1, keepdim=True) / count).sqrt().clamp_min(1e-6)
    return (centered / scale).masked_fill(~support, -torch.inf)


def population_zscore(values: Tensor) -> Tensor:
    """Z-score each row with the population deviation, floored at 1e-6."""
    return (values - values.mean(-1, keepdim=True)) / values.std(
        -1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)


def subject_weights(membership: Tensor) -> Tensor:
    """w[i]: membership normalized within each Subject, averaged over Subjects.

    Absent Subjects (no owned detection) still count in the average.
    """
    role = membership / membership.sum(-1, keepdim=True).clamp_min(1e-6)
    return role.sum(0) / len(membership)


def gallery_identity_score(importance: Tensor, maxima: Tensor) -> Tensor:
    """sum_i w[i] max_j M[i,j] - (1 - sum_i w[i]); maxima are -1 without people."""
    return importance @ maxima - (1.0 - float(importance.sum()))


def assigned_identity_score(
    similarity: Tensor, assignment: Tensor, membership: Tensor
) -> Tensor:
    """Raw matched identity sum_i w[i] M[i, a(i)] with NULL edges contributing 0."""
    role = membership / membership.sum(-1, keepdim=True).clamp_min(1e-6)
    if similarity.shape[-1]:
        values = similarity.gather(
            2, assignment.clamp_min(0).long()[..., None]
        ).squeeze(-1)
    else:
        values = torch.zeros_like(assignment, dtype=similarity.dtype)
    return (values.masked_fill(assignment.lt(0), 0) * role.mean(0)).sum(1)


def correspondence_base_scores(components: Tensor, weights: list[float]) -> Tensor:
    """S_base: identity coarse, caption, coverage and matched identity components."""
    return components @ components.new_tensor(weights)
