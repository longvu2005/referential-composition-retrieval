"""Prepare variant-owned public views before TRAIN moments and reranker fitting."""

from pathlib import Path

from rcr.common.protocol import require_training
from rcr.whoweave.evidence import build_frozen_evidence
from rcr.whoweave.evidence.condition_views import (
    initial_ownership_weights,
    ownership_mode,
)
from rcr.whoweave.fitted import phase_path, publish_phase


def prepare_ablation(cfg):
    require_training(cfg)
    mode = ownership_mode(cfg)
    if mode == "learned":
        return
    if cfg["ablation"] == "frozen-init-ownership-end-to-end":
        # This is a declaration of frozen initialization, never a learned fit.
        publish_phase(
            cfg,
            "ownership",
            {"weights": initial_ownership_weights(cfg)},
            [phase_path(cfg, "pretrained")],
            details={"procedure": "frozen-initialization", "updates": 0},
        )
        build_frozen_evidence(cfg, split="train", part="condition-views")
        from rcr.whoweave.evidence.scene_tokens import fit_scene_projection

        fit_scene_projection(cfg)
        for split in ("train", "val"):
            build_frozen_evidence(cfg, split=split, part="scene-tokens")
    for split in ("train", "val"):
        build_frozen_evidence(cfg, split=split, part="condition-views")
    return Path(cfg["evidence"]["condition_views_path"])
