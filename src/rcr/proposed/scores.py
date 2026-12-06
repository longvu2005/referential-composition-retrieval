"""D coarse/fine scores, identity confidence and the A4 context readout."""

import torch
from torch import Tensor


def normalize_fusion_rows(scores: Tensor, support: Tensor) -> Tensor:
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


def coarse_identity(importance: Tensor, maxima: Tensor) -> Tensor:
    """sum_i w[i] max_j M[i,j] - (1 - sum_i w[i]); maxima are -1 without people."""
    return importance @ maxima - (1.0 - float(importance.sum()))


def matched_identity(similarity: Tensor, assignment: Tensor, membership: Tensor):
    """Raw matched identity sum_i w[i] M[i, a(i)] with NULL edges contributing 0."""
    role = membership / membership.sum(-1, keepdim=True).clamp_min(1e-6)
    if similarity.shape[-1]:
        values = similarity.gather(
            2, assignment.clamp_min(0).long()[..., None]
        ).squeeze(-1)
    else:
        values = torch.zeros_like(assignment, dtype=similarity.dtype)
    return (values.masked_fill(assignment.lt(0), 0) * role.mean(0)).sum(1)


def base_scores(components: Tensor, weights) -> Tensor:
    """S_D: identity coarse, caption, coverage and matched identity components."""
    return components @ components.new_tensor(weights)


def single_slots(membership: Tensor, assignment: Tensor):
    """Matched target per Subject when every Subject has at most one match."""
    belongs = membership.gt(0)[None] & assignment.ge(0)[:, None]
    counts = belongs.sum(-1)
    selected = torch.where(belongs, assignment[:, None].long(), -1)
    slots = selected.amax(-1) if selected.shape[-1] else torch.full_like(counts, -1)
    eligible = (counts <= 1).all(-1)
    return slots.masked_fill(~eligible[:, None], -1), eligible


def pair_evidence(similarity: Tensor, assignment: Tensor, membership: Tensor):
    """Ordered target slots, complete support and minimum owned-edge similarity."""
    slots, at_most_one = single_slots(membership, assignment)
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


def confidence_features(similarity, valid, target_slots, membership, selector, heads):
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
            torch.full_like(diag[:, 0], selector or 0.0),
            heads.all(1).float(),
        ),
        dim=-1,
    )
    if not torch.isfinite(x).all():
        raise ValueError("non-finite identity-confidence features")
    return x


def identity_confidence(complete, minimum, threshold, calibration, features=None):
    """g: logistic confidence of both identity links, with a margin fallback."""
    margin = calibration["identity_margin"]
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


def context_readout(bound, unbound, support, scale):
    """R = tanh((H_bound - median_q H_unbound) / sigma), zero outside support."""
    center = unbound.masked_fill(~support, torch.nan).nanmedian(1).values
    center = center.nan_to_num(0)[:, None]
    readout = ((bound - center) / scale).tanh().masked_fill(~support, 0.0)
    return readout, center.squeeze(1)


def final_scores(base, confidence, readout, identity_weight, context_weight):
    """S_final = S_D + w_g g + w_c g R, evaluated in the locked order."""
    identity = base + identity_weight * confidence
    return identity + (context_weight * confidence) * readout
