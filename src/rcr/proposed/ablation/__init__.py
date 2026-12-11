"""Module-replacement reranker ablations selected by one top-level name."""

import torch

from rcr.proposed.ablation.apsi_channel import APSIChannel
from rcr.proposed.ablation.binding_moved import BindingMoved
from rcr.proposed.ablation.image_context import ImageContext
from rcr.proposed.ablation.no_apsi import NoAPSI
from rcr.proposed.ablation.no_image_scores import NoImageScores
from rcr.proposed.ablation.no_position import NoPosition
from rcr.proposed.ablation.person_term import PersonTerm
from rcr.proposed.ablation.pool_mean import PoolMean
from rcr.proposed.ablation.reader_rank0 import ReaderRank0
from rcr.proposed.ablation.scene_shuffled import SceneShuffled
from rcr.proposed.ablation.sentence_views import SentenceViews
from rcr.proposed.rerank.evidence import Evidence
from rcr.proposed.rerank.model import BoundReranker

REGISTRY = {
    "no-apsi": NoAPSI,
    "image-context": ImageContext,
    "sentence-views": SentenceViews,
    "reader-rank0": ReaderRank0,
    "pool-mean": PoolMean,
    "no-image-scores": NoImageScores,
    "binding-moved": BindingMoved,
    "scene-shuffled": SceneShuffled,
    "apsi-channel": APSIChannel,
    "no-position": NoPosition,
    "person-term": PersonTerm,
}


def model_factory(cfg):
    """Resolve a configuration's single architecture or fail on an unknown name."""
    model_keys = {"width", "phi_hidden", "hidden", "reader_rank", "apsi"}
    apsi_keys = {
        "grid",
        "basis_rank",
        "person_rank",
        "locality",
        "text_scale",
        "initial_crop_share",
        "temperature",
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
        return BoundReranker
    try:
        return REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"unknown reranker ablation: {name}") from exc


def build_model(cfg):
    """Construct the final model or one module-replacement ablation."""
    return model_factory(cfg)(cfg["rerank"]["model"])


def evidence_class(cfg):
    """Resolve the frozen input loader paired with the selected model."""
    return getattr(model_factory(cfg), "evidence_class", Evidence)


def build_evidence(cfg, splits, device):
    """Load only the inputs required by the selected architecture."""
    return evidence_class(cfg)(cfg, splits, device)


def moment_probe(cfg):
    """Preserve frozen-cosine standardization, including the separate scene channel."""
    model_cfg = cfg["rerank"]["model"]
    # Probe factories can differ; only the main probe advances the shared RNG.
    state = torch.get_rng_state()
    main = BoundReranker.moment_probe(model_cfg)
    if cfg["ablation"] is None:
        return main
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state)
        return model_factory(cfg).moment_probe(model_cfg)
