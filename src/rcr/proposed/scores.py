"""Identity scores and FAFA pooling over a shared person assignment."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from rcr.common.tensor_checks import check_tensor, checked
from rcr.proposed.contracts import CONTEXT_SCALE_DEFAULTS
from rcr.proposed.identity import identity_similarity
from rcr.proposed.matching import (
    PersonMatching,
    ownership_log_probs,
)

if TYPE_CHECKING:
    from rcr.proposed.cache.native import NativeTargetBatch

POOLING_MODES = ("subject_mean",)
DEFAULT_CONTEXT_WEIGHT = 0.1
DEFAULT_COVERAGE_WEIGHT = 0.04
FINE_SCORE_MODE = "linear"
BOUNDED_SCORE_MODE = "bounded"
FINE_SCORE_MODES = (FINE_SCORE_MODE, BOUNDED_SCORE_MODE)
CONTEXT_CENTER = CONTEXT_SCALE_DEFAULTS["context_center"]
CONTEXT_STD = CONTEXT_SCALE_DEFAULTS["context_scale"]


def bounded_context(
    context: Tensor,
    coverage: Tensor,
    weight: float,
    context_center: float = CONTEXT_CENTER,
    context_scale: float = CONTEXT_STD,
) -> Tensor:
    residual = weight * ((context.float() - context_center) / context_scale).tanh()
    return residual.masked_fill(coverage <= 0, 0)


def context_scale_settings(settings: dict) -> dict:
    values = {
        key: settings.get(key, value) for key, value in CONTEXT_SCALE_DEFAULTS.items()
    }
    if (
        any(
            type(value) not in (float, int) or not math.isfinite(value)
            for value in values.values()
        )
        or values["context_scale"] <= 0
    ):
        raise ValueError("context_center must be finite and context_scale positive")
    return values


@checked
def linear_score_components(
    binding: Tensor,
    context: Tensor,
    coverage: Tensor,
    binding_scale: float | Tensor,
    context_weight: float = DEFAULT_CONTEXT_WEIGHT,
    coverage_weight: float = DEFAULT_COVERAGE_WEIGHT,
) -> dict[str, Tensor]:
    """Combine native binding, coverage and raw context independently per pair."""
    if binding.shape != context.shape or binding.shape != coverage.shape:
        raise ValueError("binding, context and coverage must have matching shapes")
    for name, value in (("context", context_weight), ("coverage", coverage_weight)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} weight must be finite and nonnegative")
    scale = torch.as_tensor(binding_scale, device=binding.device).float()
    if scale.numel() != 1:
        raise ValueError("binding scale must be finite and nonnegative")
    binding, context, coverage = binding.float(), context.float(), coverage.float()
    bonus = coverage_weight * coverage
    contribution = context_weight * context
    fine = scale * binding + bonus + contribution
    for valid, message in zip(
        (
            torch.isfinite(scale).all() & (scale >= 0).all(),
            torch.stack(
                [torch.isfinite(x).all() for x in (binding, context, coverage)]
            ).all(),
            ((coverage >= 0) & (coverage <= 1)).all(),
            torch.isfinite(fine).all(),
        ),
        (
            "binding scale must be finite and nonnegative",
            "fine score components contain NaN/Inf",
            "coverage must be in [0, 1]",
            "fine scores overflowed float32",
        ),
        strict=True,
    ):
        check_tensor(valid, message)
    return {
        "coverage_bonus": bonus,
        "context_contribution": contribution,
        "fine_scores": fine,
    }


def pool_fafa_scores(
    fda: Tensor, matching: PersonMatching, missing_penalty: float = 1.1
) -> dict[str, Tensor]:
    """Average matched FDA within each Subject, retaining every active role."""
    member = matching.membership.float()
    active = matching.subjects.bool()
    subject_count = active.sum(-1).clamp_min(1)
    empty = ~active.any(-1)
    denominator = member.sum(-1)
    weights = member / denominator[..., None].clamp_min(1e-6)

    matched = matching.matched[:, None] & (member > 0) & active[..., None]
    matched_weights = weights.masked_fill(~matched, 0)
    evidence = fda.masked_fill(~matched, 0)
    numerator = (evidence * matched_weights).sum(-1)
    mass = matched_weights.sum(-1)

    # Subject normalization keeps every active role, including an empty role.
    subject_values = numerator / mass.clamp_min(1e-6)
    subject_values = subject_values.masked_fill(mass == 0, -missing_penalty)
    subject_values = subject_values.masked_fill(~active, 0)
    subject_mean = subject_values.sum(-1) / subject_count
    subject_mean = subject_mean.masked_fill(empty, -missing_penalty)
    return {"subject_mean": subject_mean}


def identity_scores(
    query_identity: Tensor,
    grounding_logits: Tensor,
    gallery_identity: Tensor,
    gallery_mask: Tensor | None = None,
    query_mask: Tensor | None = None,
    subject_mask: Tensor | None = None,
    eps: float = 1e-6,
    *,
    body_head=False,
) -> Tensor:
    """Score gallery images from soft query-person membership and identity similarity.

    query_identity: [Kq, D]
    grounding_logits: [S, Kq]
    gallery_identity: [G, Kt, D]
    gallery_mask: [G, Kt], True for valid target persons
    """

    return identity_scores_batched(
        query_identity[None],
        grounding_logits[None],
        gallery_identity,
        gallery_mask,
        None if query_mask is None else query_mask[None],
        None if subject_mask is None else subject_mask[None],
        eps,
        body_head=body_head,
    )[0]


def identity_scores_batched(
    query_identity: Tensor,
    grounding_logits: Tensor,
    gallery_identity: Tensor,
    gallery_mask: Tensor | None = None,
    query_mask: Tensor | None = None,
    subject_mask: Tensor | None = None,
    eps: float = 1e-6,
    *,
    body_head=False,
) -> Tensor:
    """Score [B,Kq,D] queries against one [G,Kt,D] gallery chunk, returning [B,G]."""
    similarity = identity_similarity(
        "bqd,gkd->bgqk", query_identity, gallery_identity, body_head=body_head
    )
    return _pool_identity_similarity(
        similarity,
        grounding_logits,
        None if gallery_mask is None else gallery_mask[None],
        query_mask,
        subject_mask,
        eps,
    )


def identity_scores_paired(
    query_identity: Tensor,
    grounding_logits: Tensor,
    target_identity: Tensor,
    target_mask: Tensor | None = None,
    query_mask: Tensor | None = None,
    subject_mask: Tensor | None = None,
    eps: float = 1e-6,
    *,
    body_head=False,
) -> Tensor:
    """Score each query's own [B,C,Kt,D] candidates without a Python batch loop."""
    similarity = identity_similarity(
        "bqd,bckd->bcqk", query_identity, target_identity, body_head=body_head
    )
    return _pool_identity_similarity(
        similarity, grounding_logits, target_mask, query_mask, subject_mask, eps
    )


def _pool_identity_similarity(
    similarity, grounding_logits, gallery_mask, query_mask, subject_mask, eps
):
    if similarity.shape[-1] == 0:
        return similarity.new_full(similarity.shape[:2], -torch.inf)
    if similarity.shape[-2] == 0:
        scores = similarity.new_zeros(similarity.shape[:2])
        return (
            scores.masked_fill(~gallery_mask.any(-1), -torch.inf)
            if gallery_mask is not None
            else scores
        )
    weight = ownership_log_probs(grounding_logits, subject_mask, query_mask)[
        :, 1:
    ].exp()
    if gallery_mask is not None:
        similarity = similarity.masked_fill(~gallery_mask[:, :, None, :], -torch.inf)
    best = similarity.amax(dim=-1)
    empty = ~torch.isfinite(best).any(dim=-1)
    best = best.masked_fill(empty[..., None], 0)
    per_subject = (best[:, :, None, :] * weight[:, None]).sum(-1) / weight.sum(
        -1
    ).clamp_min(eps)[:, None]
    if subject_mask is not None:
        scores = per_subject.sum(-1) / subject_mask.sum(-1).clamp_min(1)[:, None]
    else:
        scores = per_subject.mean(-1)
    return scores.masked_fill(empty, -torch.inf)


def combine_scores(
    identity: Tensor,
    state: Tensor | None,
    *,
    beta: float = 0.4,
    exclude_index: int | None = None,
    eps: float = 1e-6,
) -> Tensor:
    """Combine raw scores AFTER scoring the complete split gallery for one query.

    Z-scores use population standard deviation on the same eligible images for
    both branches. Self and non-finite scores do not enter the statistics.
    Missing target persons retain the identity policy (-inf).
    Constant branches become 0. beta=0 skips the state branch.
    """
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("coarse_beta must be finite and nonnegative")
    branches = [(identity, 1.0)] + ([(state, beta)] if beta != 0 else [])
    if any(scores is None for scores, _ in branches):
        raise ValueError("coarse scoring requires its active score branches")
    first = branches[0][0]
    valid = torch.ones_like(first, dtype=torch.bool)
    for scores, _ in branches:
        valid &= torch.isfinite(scores)
    if exclude_index is not None:
        valid[exclude_index] = False
    result = torch.full_like(first, -torch.inf, dtype=torch.float32)
    if not valid.any():
        return result
    result[valid] = 0
    for scores, weight in branches:
        values = scores[valid].float()
        values = (values - values.mean()) / values.std(unbiased=False).clamp_min(eps)
        result[valid] += weight * values
    return result


@torch.no_grad()
def fafa_binding_scores(
    query: Tensor,
    targets: Tensor | NativeTargetBatch,
    *,
    matching: PersonMatching,
    k: int = 6,
    missing_penalty: float = 1.1,
    pooling: str = "subject_mean",
    return_poolings: bool = False,
    return_body: bool = False,
    aligned_targets: Tensor | None = None,
):
    """Pool the same query-selected body tokens for FDA and optional context."""
    from rcr.proposed.cache.native import load_context_tokens

    if pooling not in POOLING_MODES:
        raise ValueError(f"unknown FAFA pooling: {pooling!r}")
    if not math.isfinite(missing_penalty) or missing_penalty <= 1:
        raise ValueError("missing_penalty must exceed 1 for normalized FDA scores")
    if type(k) is not int or k < 1:
        raise ValueError("fda_k must be a positive integer")
    aligned = aligned_targets
    if aligned is None:
        aligned = load_context_tokens(
            targets, matching.indices, query.device, indices_cpu=matching.indices_cpu
        )
    if (
        query.ndim != 4
        or query.shape[:3] != matching.membership.shape
        or aligned.ndim != 4
        or aligned.shape[:2] != matching.indices.shape
        or aligned.shape[-1] != query.shape[-1]
        or aligned.shape[2] < 1
    ):
        raise ValueError("incompatible FAFA query/target/matching shapes")
    with torch.autocast(query.device.type, enabled=False):
        # Each selected reference crop has one predicted Subject owner.
        member = matching.membership.masked_fill(~matching.subjects[..., None], 0)
        confidence, owner = member.max(1)
        present = matching.matched & (confidence > 0)
        dim = query.shape[-1]
        q = query.gather(1, owner[:, None, :, None].expand(-1, 1, -1, dim)).squeeze(1)
        q = F.normalize(q.float().masked_fill(~present[..., None], 0), dim=-1)
        u = F.normalize(
            aligned.float().masked_fill(~present[..., None, None], 0), dim=-1
        )
        similarity = torch.einsum("bqd,bqld->bql", q, u)
        indices = similarity.topk(min(k, u.shape[2]), dim=-1).indices
        body = u.gather(2, indices[..., None].expand(-1, -1, -1, dim)).mean(2)
        # Keep the vector magnitude: q dot mean(u) equals mean of the top-k cosines.
        fda = (q * body).sum(-1)
        scores = pool_fafa_scores(fda[:, None], matching, missing_penalty)
        binding = scores if return_poolings else scores[pooling]
        return (binding, body) if return_body else binding
