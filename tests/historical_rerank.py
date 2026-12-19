"""Immutable protocol adapter for historical golden regression only.

Never imported by production. Retains the old prefix and FP32 image statistics.
"""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from rcr.whoweave.ablation import normalization_probe
from rcr.whoweave.rerank.model import Eq8Reranker as IdentityBoundReranker


@torch.no_grad()
def fit_normalization_moments(
    ev, runs: list[dict], pool: torch.Tensor, cfg: dict
) -> dict:
    """Fit TRAIN normalization moments of frozen pair and image evidence."""
    settings = cfg["rerank"]["train"]
    flat = torch.cat([run["image_features"][pool].flatten(0, 1) for run in runs])
    stats = {"image_features": (flat.mean(0), flat.std(0).clamp_min(1e-6))}
    probe = normalization_probe(cfg).to(ev.device)
    total, square, count = 0.0, 0.0, 0.0
    limit, step = (
        min(len(pool), 6),
        settings["normalization_batch_size"],
    )
    for run in runs:
        for start in range(0, limit, step):
            x, _, member, owner = probe.features(ev, run, pool[start : start + step])
            rows = x[member[owner]].double()
            total, square, count = (
                total + rows.sum(0),
                square + (rows**2).sum(0),
                count + len(rows),
            )
    mean = total / count
    std = (square / count - mean**2).clamp_min(0).sqrt().clamp_min(1e-6)
    stats["pair_features"] = (mean.float(), std.float())
    return stats


def old_reassign(seg, position, counts, seed, **unused):
    n = counts.long()[seg.long()]
    generator = torch.Generator(device=seg.device).manual_seed(seed)
    offset = 1 + (
        torch.rand(len(seg), device=seg.device, generator=generator)
        * (n - 1).clamp_min(1)
    ).long().clamp_max((n - 2).clamp_min(0))
    moved = torch.where(
        n > 1, (position.long() + offset) % n.clamp_min(1), position.long()
    )
    return torch.arange(len(seg), device=seg.device) - position.long() + moved


@torch.no_grad()
def old_score_shortlist(
    ev, model, stats, run, batch_size, diagnostic=None, reassignment_seed=None
):
    model.diagnostic = diagnostic
    out = torch.zeros_like(run["correspondence_base_scores"])
    for start in range(0, len(out), batch_size):
        pick = torch.arange(start, min(start + batch_size, len(out)), device=out.device)
        out[pick] = model(
            ev,
            run,
            pick,
            stats,
            None if reassignment_seed is None else reassignment_seed + start,
        )
    model.diagnostic = None
    return run["correspondence_base_scores"] + out


# Only the archived golden tests read the historical three random rows.
# The production sentence cache always has rank 2.

_original_features = IdentityBoundReranker.features


def _features(self, ev, run, pick, *args, **kwargs):
    import copy

    ev = copy.copy(ev)
    slots = run["reference_subject_indices"]
    if getattr(self, "diagnostic", None) == "membership-swap":
        slots = torch.where(
            run["has_two_subjects"][:, None] & (slots >= 0), 1 - slots, slots
        )
        run = dict(run, reference_subject_indices=slots)
    from types import SimpleNamespace

    ev.condition_views = SimpleNamespace(
        batch=lambda data, chosen: ev.historical_text[
            data["condition_sentence_rows"][chosen], :2
        ]
    )
    ev.condition_sentences = ev.historical_text[:, 2]
    return _original_features(self, ev, run, pick, *args, **kwargs)


@contextmanager
def historical_reassignment():
    from types import MethodType

    from rcr.whoweave.ablation import build_reranker as production_build
    from rcr.whoweave.ablation import normalization_probe as production_probe

    def old_model(cfg):
        if cfg["ablation"] is None:
            return IdentityBoundReranker(cfg["rerank"]["model"])
        model = production_build(cfg)
        del model.log_temperature, model.absent_similarity
        del model.pair_encoder, model.pair_output
        model.forward = MethodType(IdentityBoundReranker.forward, model)
        return model

    def old_probe(cfg):
        return (
            IdentityBoundReranker.normalization_probe(cfg["rerank"]["model"])
            if cfg["ablation"] is None
            else production_probe(cfg)
        )

    from rcr.whoweave.ablation.with_position_bias import PositionBiasedSceneInteraction

    with (
        patch(
            "rcr.whoweave.rerank.model.AdaptivePersonSceneInteraction",
            PositionBiasedSceneInteraction,
        ),
        patch("test_whoweave.build_reranker", old_model),
        patch("historical_rerank.normalization_probe", old_probe),
        patch.object(IdentityBoundReranker, "features", _features),
        patch("rcr.whoweave.rerank.model.reassign_condition_rows", old_reassign),
        patch("test_whoweave.score_shortlist", old_score_shortlist),
        patch(
            "rcr.whoweave.rerank.model.rho_input_layer",
            lambda dim, hidden, extra: torch.nn.Linear(dim + 5 + extra, hidden),
        ),
    ):
        yield
