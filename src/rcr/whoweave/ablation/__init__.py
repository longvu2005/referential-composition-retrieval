"""Module-replacement reranker ablations selected by one top-level name."""

from __future__ import annotations

import torch
from torch.nn import Module

from rcr.common.official import study
from rcr.whoweave.ablation.fixed_crop_share import FixedCropShare
from rcr.whoweave.ablation.global_crop_share import GlobalCropShare
from rcr.whoweave.ablation.image_level_fusion import ImageLevelFusion
from rcr.whoweave.ablation.image_sentence_context import ImageSentenceContext
from rcr.whoweave.ablation.independent_pooling import IndependentPooling
from rcr.whoweave.ablation.next_candidate_scene import NextCandidateScene
from rcr.whoweave.ablation.reassigned_conditions import ReassignedConditions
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
    "without-bilinear-reader": WithoutBilinearReader,
    "without-max-pooling": WithoutMaxPooling,
    "without-image-features": WithoutImageFeatures,
    "reassigned-conditions": ReassignedConditions,
    "next-candidate-scene": NextCandidateScene,
    "separate-scene-channel": SeparateSceneChannel,
    "without-position-logits": WithoutPositionLogits,
    "with-appearance-affinity": WithAppearanceAffinity,
}

ABLATION_REGISTRY.update(
    {
        "subject-balanced-pooling": SubjectBalancedPooling,
        "subject-nonempty-pooling": SubjectNonemptyPooling,
        "global-crop-share": GlobalCropShare,
        "fixed-crop-share": FixedCropShare,
        "unbound-pooling": UnboundPooling,
        "independent-pooling": IndependentPooling,
        "shared-condition": IdentityBoundReranker,
        "unanchored-roles": IdentityBoundReranker,
        "shared-independent-pooling": IndependentPooling,
        "without-cross-fitting": IdentityBoundReranker,
    }
)
TRAINED_METHODS = {**ABLATION_REGISTRY, "image-level-fusion": ImageLevelFusion}

_OTHER_LABELS = {
    "image-sentence-context": "APSI → image–sentence score",
    "reassigned-conditions": "conditions → reassigned detection",
    "next-candidate-scene": "own scene → next candidate's scene",
    "separate-scene-channel": "crop–scene mixture → separate channel",
    "with-appearance-affinity": "+ appearance-conditioned affinity",
}
_STUDY_LABELS = {name: entry[2] for name, entry in study()["retrieval"].items()}
ABLATION_LABELS = {
    name: _STUDY_LABELS.get(name, _OTHER_LABELS.get(name, name))
    for name in ABLATION_REGISTRY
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
        "without-cross-fitting",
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
