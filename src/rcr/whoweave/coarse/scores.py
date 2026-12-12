"""Initial and correspondence scores, identity confidence and the Bound Hybrid Context
context
readout.
"""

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


def single_target_per_subject(
    membership: Tensor, assignment: Tensor
) -> tuple[Tensor, Tensor]:
    """Matched target per Subject when every Subject has at most one match."""
    belongs = membership.gt(0)[None] & assignment.ge(0)[:, None]
    counts = belongs.sum(-1)
    selected = torch.where(belongs, assignment[:, None].long(), -1)
    slots = selected.amax(-1) if selected.shape[-1] else torch.full_like(counts, -1)
    eligible = (counts <= 1).all(-1)
    return slots.masked_fill(~eligible[:, None], -1), eligible


def assignment_support(
    similarity: Tensor, assignment: Tensor, membership: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Ordered target slots, complete support and minimum owned-edge similarity."""
    slots, at_most_one = single_target_per_subject(membership, assignment)
    complete = at_most_one & slots.ge(0).all(-1)
    if similarity.shape[-1]:
        values = similarity.gather(
            2, assignment.clamp_min(0).long()[..., None]
        ).squeeze(-1)
        values = values.masked_fill(assignment.lt(0), -1)
        selected = membership.gt(0).any(0)
        minimum = (
            values[:, selected].amin(-1)
            if selected.any()
            else values.new_full((len(values),), -1.0)
        )
    else:
        minimum = similarity.new_full((len(assignment),), -1.0)
    return slots, complete, minimum


def confidence_features(
    similarity: Tensor,
    valid: Tensor,
    target_slots: Tensor,
    membership: Tensor,
    membership_posterior: float | None,
    heads: Tensor,
) -> Tensor:
    """Six identity-confidence features for complete candidates with singletons.

    ``similarity`` [N,Kref,Kt] and ``valid`` [N,Kt] cover the supported
    candidates. Returns None unless every Subject owns exactly one reference
    detection.
    """
    member = membership.gt(0)
    if not len(similarity) or not member.sum(1).eq(1).all():
        return None
    sources = member.long().argmax(1)
    assigned = target_slots.long()
    values = similarity[:, sources]
    diag = values.gather(2, assigned[..., None]).squeeze(-1)
    off = values.gather(2, assigned.flip(1)[..., None]).squeeze(-1)
    alternative = torch.arange(values.shape[-1], device=values.device)[None, None]
    alternative = alternative == assigned[..., None]
    alternative |= ~valid[:, None]
    competitors = values.masked_fill(alternative, -torch.inf).amax(-1)
    x = torch.stack(
        (
            diag.amin(-1),
            diag.mean(-1),
            (diag - competitors).amin(-1),
            (diag - off).mean(-1),
            torch.full_like(diag[:, 0], membership_posterior or 0.0),
            heads.all(1).float(),
        ),
        dim=-1,
    )
    if not torch.isfinite(x).all():
        raise ValueError("non-finite identity-confidence features")
    return x


def identity_confidence(
    complete: Tensor,
    minimum: Tensor,
    threshold: float,
    calibration: dict,
    features: Tensor | None = None,
) -> Tensor:
    """g: logistic confidence of both identity links, with a margin fallback."""
    margin = calibration["fallback_identity_margin"]
    gate = ((minimum - threshold) / margin).clamp(0, 1).masked_fill(~complete, 0.0)
    model = calibration["confidence"]
    if features is not None and model is not None:
        norm = (features - features.new_tensor(model["center"])) / features.new_tensor(
            model["scale"]
        )
        gate[complete] = (
            norm @ features.new_tensor(model["coef"]) + model["bias"]
        ).sigmoid()
    return gate


def normalized_context_scores(
    bound: Tensor, unbound: Tensor, support: Tensor, scale: Tensor
) -> Tensor:
    """R = tanh((H_bound - median_q H_avg) / sigma), zero outside support."""
    center = unbound.masked_fill(~support, torch.nan).nanmedian(1).values
    center = center.nan_to_num(0)[:, None]
    readout = ((bound - center) / scale).tanh().masked_fill(~support, 0.0)
    return readout, center.squeeze(1)


def coarse_retrieval_scores(
    base: Tensor,
    confidence: Tensor,
    readout: Tensor,
    confidence_weight: float,
    context_weight: float,
) -> Tensor:
    """S_coarse = S_base + w_g g + w_c g R, evaluated in the locked order."""
    identity = base + confidence_weight * confidence
    return identity + (context_weight * confidence) * readout
