"""Ablation-local position phases using the shared five-fold fitting engine."""

from rcr.whoweave.ablation.sentence_free_position import ConstantPositionReader
from rcr.whoweave.ablation.unary_position import unary_training_geometry
from rcr.whoweave.rerank.position import PositionReader

POSITION_CONTROLS = frozenset(("unary-position", "sentence-free-position"))


def reader_class(cfg):
    return (
        ConstantPositionReader
        if cfg["ablation"] == "sentence-free-position"
        else PositionReader
    )


def train_control(cfg):
    from rcr.common.protocol import (
        pipeline_seeds,
        require_locked_upstream,
        require_training,
        seed_config,
    )
    from rcr.common.provenance import fit_extension
    from rcr.whoweave.rerank.fit_position import fit_position_phase, training_geometry

    require_training(cfg)
    if cfg["pipeline"]["seed"] is None:
        for seed in pipeline_seeds(cfg):
            train_control(seed_config(cfg, seed))
        return
    require_locked_upstream(cfg)
    fit_extension(cfg["rerank"]["output_dir"], create=True)

    return fit_position_phase(
        cfg,
        reader_class(cfg),
        unary_training_geometry
        if cfg["ablation"] == "unary-position"
        else training_geometry,
    )
