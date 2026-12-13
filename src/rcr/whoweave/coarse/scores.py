"""Initial retrieval over the non-self gallery."""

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


def subject_weights(membership: Tensor) -> Tensor:
    """w[i]: membership normalized within each Subject, averaged over Subjects.

    Absent Subjects (no owned detection) still count in the average.
    """
    role = membership / membership.sum(-1, keepdim=True).clamp_min(1e-6)
    return role.sum(0) / len(membership)


def gallery_identity_score(importance: Tensor, maxima: Tensor) -> Tensor:
    """sum_i w[i] max_j M[i,j] - (1 - sum_i w[i]); maxima are -1 without people."""
    return importance @ maxima - (1.0 - float(importance.sum()))
