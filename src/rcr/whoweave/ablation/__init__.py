"""Module-replacement reranker ablations selected by one top-level name."""

from __future__ import annotations

import torch
from torch.nn import Module

from rcr.common.official import study
from rcr.whoweave.ablation.global_crop_share import GlobalCropShare
from rcr.whoweave.ablation.image_level_fusion import ImageLevelFusion
from rcr.whoweave.ablation.independent_pooling import IndependentPooling
from rcr.whoweave.ablation.joint_role_coefficient import JointRoleCoefficient
from rcr.whoweave.ablation.non_antisymmetric_role_term import NonAntisymmetricRoleTerm
from rcr.whoweave.ablation.refit_views import RefitViews
from rcr.whoweave.ablation.sentence_free_position import SentenceFreePosition
from rcr.whoweave.ablation.subject_balanced_pooling import SubjectBalancedPooling
from rcr.whoweave.ablation.swap_gradient_role_coefficient import (
    SwapGradientRoleCoefficient,
)
from rcr.whoweave.ablation.unary_position import UnaryPosition
from rcr.whoweave.ablation.unbound_pooling import UnboundPooling
from rcr.whoweave.ablation.with_position_bias import WithPositionBias
from rcr.whoweave.ablation.without_apsi import WithoutApsi
from rcr.whoweave.ablation.without_bilinear_reader import WithoutBilinearReader
from rcr.whoweave.ablation.without_cross_fitting import WithoutCrossFitting
from rcr.whoweave.ablation.without_image_features import WithoutImageFeatures
from rcr.whoweave.ablation.without_max_pooling import WithoutMaxPooling
from rcr.whoweave.ablation.without_position_reader import WithoutPositionReader
from rcr.whoweave.ablation.without_role_term import WithoutRoleTerm
from rcr.whoweave.ablation.without_swap_loss import WithoutSwapLoss
from rcr.whoweave.rerank.evidence import RerankerEvidence
from rcr.whoweave.rerank.model import IdentityBoundReranker

ABLATION_REGISTRY = {
    "shared-condition": IdentityBoundReranker,
    "unanchored-roles": IdentityBoundReranker,
    "independent-pooling": IndependentPooling,
    "unbound-pooling": UnboundPooling,
    "shared-independent-pooling": IndependentPooling,
    "without-apsi": WithoutApsi,
    "with-position-bias": WithPositionBias,
    "without-bilinear-reader": WithoutBilinearReader,
    "image-level-fusion": ImageLevelFusion,
    "without-cross-fitting": WithoutCrossFitting,
    "without-max-pooling": WithoutMaxPooling,
    "subject-balanced-pooling": SubjectBalancedPooling,
    "global-crop-share": GlobalCropShare,
    "without-image-features": WithoutImageFeatures,
    "without-role-term": WithoutRoleTerm,
    "joint-role-coefficient": JointRoleCoefficient,
    "swap-gradient-role-coefficient": SwapGradientRoleCoefficient,
    "non-antisymmetric-role-term": NonAntisymmetricRoleTerm,
    "without-swap-loss": WithoutSwapLoss,
    "without-position-reader": WithoutPositionReader,
    "unary-position": UnaryPosition,
    "sentence-free-position": SentenceFreePosition,
    "refit-views": RefitViews,
}
TRAINED_METHODS = ABLATION_REGISTRY
ABLATION_LABELS = {
    name: entry[2] for name, entry in study()["retrieval"].items() if name != "main"
}


def reranker_class(cfg: dict) -> type[Module]:
    """Resolve a configuration's single architecture or fail on an unknown name."""
    model_keys = {
        "person_evidence_dim",
        "person_hidden_dim",
        "fusion_hidden_dim",
        "condition_reader_rank",
        "apsi",
    }
    apsi_keys = {
        "grid_size",
        "basis_rank",
        "appearance_rank",
        "initial_text_scale",
        "initial_crop_share",
    }
    for section, values, allowed in (
        ("rerank.model", cfg["rerank"]["model"], model_keys),
        ("rerank.model.apsi", cfg["rerank"]["model"]["apsi"], apsi_keys),
    ):
        unknown = values.keys() - allowed
        if unknown:
            raise ValueError(f"unknown {section} settings: {sorted(unknown)}")
    name = cfg["ablation"]
    if name is None:
        return IdentityBoundReranker
    try:
        return TRAINED_METHODS[name]
    except KeyError as exc:
        raise ValueError(f"unknown reranker ablation: {name}") from exc


def build_reranker(cfg: dict) -> Module:
    """Construct the final model or one module-replacement ablation."""
    return reranker_class(cfg)(cfg["rerank"]["model"])


def reranker_evidence_class(cfg: dict) -> type[RerankerEvidence]:
    """Resolve the frozen input loader paired with the selected model."""
    if cfg["ablation"] in {
        "shared-condition",
        "shared-independent-pooling",
        "unanchored-roles",
    }:
        from rcr.whoweave.ablation.views import ConditionEvidence

        return ConditionEvidence
    return getattr(reranker_class(cfg), "reranker_evidence_class", RerankerEvidence)


def load_reranker_evidence(
    cfg: dict, splits: tuple[str, ...] | list[str], device: str | torch.device
) -> RerankerEvidence:
    """Load only the inputs required by the selected architecture."""
    if cfg["ablation"] is not None and "train" in splits and "val" in splits:
        from rcr.common.provenance import fit_extension

        fit_extension(cfg["rerank"]["output_dir"], create=True)
    return reranker_evidence_class(cfg)(cfg, splits, device)


def normalization_probe(cfg: dict) -> Module:
    """Build the frozen probe while preserving the main RNG stream."""
    model_cfg = cfg["rerank"]["model"]
    state = torch.get_rng_state()
    main = IdentityBoundReranker.normalization_probe(model_cfg)
    if cfg["ablation"] is None:
        return main
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state)
        return reranker_class(cfg).normalization_probe(model_cfg)


def prepare_ablation(cfg):
    """Fit only the local replacement required by this registered arm."""
    if cfg["ablation"] in ("refit-views", "without-cross-fitting"):
        from rcr.whoweave.ablation.refit_views import train_refit

        train_refit(cfg)
    if cfg["ablation"] in ("unary-position", "sentence-free-position"):
        from rcr.whoweave.rerank.fit_position import train_position_reader

        train_position_reader(cfg)
