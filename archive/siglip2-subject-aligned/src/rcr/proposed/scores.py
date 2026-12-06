"""Native FAFA coarse scores and the bounded RCR context residual."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from rcr.proposed.contracts import CONTEXT_SCALE_DEFAULTS

DEFAULT_CONTEXT_WEIGHT = 0.12
DEFAULT_COVERAGE_WEIGHT = 0.06
FDA_MISSING = -1.1


def bounded_context(context, coverage, weight, context_center=0.0, context_scale=1.0):
    residual = weight * ((context.float() - context_center) / context_scale).tanh()
    return residual.masked_fill(coverage <= 0, 0)


def context_scale_settings(settings):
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


def normalize_fusion_rows(scores: Tensor, support: Tensor) -> Tensor:
    """Population z-score per query over the non-self split gallery."""
    scores = scores.float().masked_fill(~support, 0)
    count = support.sum(1, keepdim=True).clamp_min(1)
    centered = (scores - scores.sum(1, keepdim=True) / count).masked_fill(~support, 0)
    scale = (centered.square().sum(1, keepdim=True) / count).sqrt().clamp_min(1e-6)
    return (centered / scale).masked_fill(~support, -torch.inf)


def score_shortlist(coarse, coverage, context, settings):
    """The input coarse scores have already been standardized across the gallery."""
    bonus = settings["coverage_weight"] * coverage.float()
    residual = bounded_context(
        context,
        coverage,
        settings["context_weight"],
        settings["context_center"],
        settings["context_scale"],
    )
    return {
        "coverage_bonus": bonus,
        "context_contribution": residual,
        "fused_topm_scores": coarse.float() + bonus + residual,
    }


def native_fda_scores(query, normalized_targets, mask, k):
    """Mean of FAFA's top-k projected token cosines, then best detection per image.

    Query is [selected reference crops,D], targets are [G,Kt,L,D]. A crop
    is allowed to support retrieval independently of all other crops.
    """
    gallery, people, tokens, dim = normalized_targets.shape
    if not len(query) or not people:
        return query.new_full((len(query), gallery), FDA_MISSING)
    cosine = (query @ normalized_targets.reshape(-1, dim).T).reshape(
        len(query), gallery, people, tokens
    )
    crop_score = cosine.topk(min(k, tokens), dim=-1).values.mean(-1)
    return crop_score.masked_fill(~mask, FDA_MISSING).amax(-1)


def fda_query_rows(query, membership, subjects):
    """Select native composed features for the predicted owner of each crop."""
    membership = membership.float().masked_fill(~subjects[..., None], 0)
    total = membership.sum(-1, keepdim=True)
    count = subjects.sum(1).clamp_min(1).float()
    weights = (membership / total.clamp_min(1e-6)).sum(1) / count[:, None]
    missing = ((total.squeeze(-1) == 0) & subjects).sum(1) * FDA_MISSING / count
    owner = membership.argmax(1, keepdim=True)
    composed = query.gather(
        1, owner[..., None].expand(-1, -1, -1, query.shape[-1])
    ).squeeze(1)
    return F.normalize(composed.float(), dim=-1), weights, missing
