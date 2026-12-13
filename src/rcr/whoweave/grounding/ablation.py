"""Grounding-only registry. Variants never enter reranker ablation selection."""

from copy import deepcopy
from pathlib import Path

from rcr.common.protocol import pipeline_seed, seed_config
from rcr.whoweave.grounding.model import ReferenceSetGrounder


class WithoutLearnedMatching(ReferenceSetGrounder):
    learned_matching = False


class WithoutTextGeometry(ReferenceSetGrounder):
    text_geometry = False


class WithoutPersonContext(ReferenceSetGrounder):
    person_context = False


class WithoutCountPrior(ReferenceSetGrounder):
    use_count = False


class WithoutWithinSetContrast(ReferenceSetGrounder):
    within_set_contrast = False


GROUNDING_ABLATIONS = {
    "without-learned-matching": WithoutLearnedMatching,
    "without-text-geometry": WithoutTextGeometry,
    "without-person-context": WithoutPersonContext,
    "without-count-prior": WithoutCountPrior,
    "without-within-set-contrast": WithoutWithinSetContrast,
}


def build_grounder(settings, arm=None):
    return (ReferenceSetGrounder if arm is None else GROUNDING_ABLATIONS[arm])(settings)


def grounding_variant_config(cfg, arm):
    """Dedicated full pipeline; only independent frozen public caches are shared."""
    if arm not in GROUNDING_ABLATIONS:
        raise ValueError(f"unknown grounding ablation: {arm}")
    if cfg["ablation"] is not None:
        raise ValueError(
            "grounding and reranker ablations must have separate experiments"
        )
    cfg = deepcopy(cfg)
    for key in ("output_root", "results_root"):
        cfg["pipeline"][key] = str(
            Path(cfg["pipeline"][key]) / "grounding-ablations" / arm
        )
    return (
        seed_config(cfg, pipeline_seed(cfg))
        if cfg["pipeline"]["seed"] is not None
        else cfg
    )
