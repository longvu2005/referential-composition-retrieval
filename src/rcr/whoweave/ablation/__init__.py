"""Module-replacement reranker ablations selected by one top-level name."""

from __future__ import annotations

import torch
from torch.nn import Module

from rcr.whoweave.ablation.fixed_crop_share import FixedCropShare
from rcr.whoweave.ablation.fixed_token_ownership import FixedTokenOwnership
from rcr.whoweave.ablation.frozen_init_ownership import FrozenInitOwnership
from rcr.whoweave.ablation.frozen_init_ownership_end_to_end import (
    FrozenInitOwnershipEndToEnd,
)
from rcr.whoweave.ablation.global_crop_share import GlobalCropShare
from rcr.whoweave.ablation.image_sentence_context import ImageSentenceContext
from rcr.whoweave.ablation.next_candidate_scene import NextCandidateScene
from rcr.whoweave.ablation.reassigned_conditions import ReassignedConditions
from rcr.whoweave.ablation.sentence_condition import SentenceCondition
from rcr.whoweave.ablation.separate_scene_channel import SeparateSceneChannel
from rcr.whoweave.ablation.subject_balanced_pooling import SubjectBalancedPooling
from rcr.whoweave.ablation.subject_nonempty_pooling import SubjectNonemptyPooling
from rcr.whoweave.ablation.unbound_pooling import UnboundPooling
from rcr.whoweave.ablation.with_appearance_affinity import WithAppearanceAffinity
from rcr.whoweave.ablation.without_apsi import WithoutApsi
from rcr.whoweave.ablation.without_bilinear_reader import WithoutBilinearReader
from rcr.whoweave.ablation.without_image_features import WithoutImageFeatures
from rcr.whoweave.ablation.without_max_pooling import WithoutMaxPooling
from rcr.whoweave.ablation.without_position_logits import WithoutPositionLogits
from rcr.whoweave.rerank.evidence import RerankerEvidence
from rcr.whoweave.rerank.model import IdentityBoundReranker

ABLATION_REGISTRY = {
    "without-apsi": WithoutApsi,
    "image-sentence-context": ImageSentenceContext,
    "sentence-condition": SentenceCondition,
    "without-bilinear-reader": WithoutBilinearReader,
    "without-max-pooling": WithoutMaxPooling,
    "without-image-features": WithoutImageFeatures,
    "reassigned-conditions": ReassignedConditions,
    "next-candidate-scene": NextCandidateScene,
    "separate-scene-channel": SeparateSceneChannel,
    "without-position-logits": WithoutPositionLogits,
    "with-appearance-affinity": WithAppearanceAffinity,
}

LEGACY_ABLATIONS = tuple(ABLATION_REGISTRY)
ABLATION_REGISTRY.update(
    {
        "subject-balanced-pooling": SubjectBalancedPooling,
        "subject-nonempty-pooling": SubjectNonemptyPooling,
        "fixed-token-ownership": FixedTokenOwnership,
        "frozen-init-ownership": FrozenInitOwnership,
        "frozen-init-ownership-end-to-end": FrozenInitOwnershipEndToEnd,
        "global-crop-share": GlobalCropShare,
        "fixed-crop-share": FixedCropShare,
        "unbound-pooling": UnboundPooling,
    }
)
PRIORITY_ABLATIONS = (
    "unbound-pooling",
    "sentence-condition",
    "without-apsi",
    "without-position-logits",
    "global-crop-share",
    "without-bilinear-reader",
    "subject-balanced-pooling",
    "fixed-token-ownership",
    "frozen-init-ownership",
)


ABLATION_LABELS = {
    "without-apsi": "w/o APSI",
    "image-sentence-context": "APSI → image–sentence score",
    "sentence-condition": "Subject views → sentence view",
    "without-bilinear-reader": "w/o bilinear condition reader",
    "without-max-pooling": "w/o max pooling",
    "without-image-features": "w/o image features in fusion",
    "reassigned-conditions": "conditions → reassigned detection",
    "next-candidate-scene": "own scene → next candidate's scene",
    "separate-scene-channel": "crop–scene mixture → separate channel",
    "without-position-logits": "w/o relative-position logits",
    "with-appearance-affinity": "+ appearance-conditioned affinity",
}
ABLATION_LABELS.update(
    {name: name for name in ABLATION_REGISTRY if name not in ABLATION_LABELS}
)


def reranker_class(cfg: dict) -> type[Module]:
    """Resolve a configuration's single architecture or fail on an unknown name."""
    model_keys = {
        "person_evidence_dim",
        "person_hidden_dim",
        "residual_hidden_dim",
        "condition_reader_rank",
        "apsi",
    }
    apsi_keys = {
        "grid_size",
        "basis_rank",
        "appearance_rank",
        "initial_position_decay",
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
        return ABLATION_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"unknown reranker ablation: {name}") from exc


def build_reranker(cfg: dict) -> Module:
    """Construct the final model or one module-replacement ablation."""
    return reranker_class(cfg)(cfg["rerank"]["model"])


def reranker_evidence_class(cfg: dict) -> type[RerankerEvidence]:
    """Resolve the frozen input loader paired with the selected model."""
    return getattr(reranker_class(cfg), "reranker_evidence_class", RerankerEvidence)


def load_reranker_evidence(
    cfg: dict, splits: tuple[str, ...] | list[str], device: str | torch.device
) -> RerankerEvidence:
    """Load only the inputs required by the selected architecture."""
    return reranker_evidence_class(cfg)(cfg, splits, device)


def normalization_probe(cfg: dict) -> Module:
    """Preserve frozen-cosine standardization, including the separate scene channel."""
    model_cfg = cfg["rerank"]["model"]
    # Probe factories can differ; only the main probe advances the shared RNG.
    state = torch.get_rng_state()
    main = IdentityBoundReranker.normalization_probe(model_cfg)
    if cfg["ablation"] is None:
        return main
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state)
        return reranker_class(cfg).normalization_probe(model_cfg)
