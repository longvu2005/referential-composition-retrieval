"""Architecture, cache and frozen scoring contracts shared by entry points."""

ARCHITECTURE_VERSION = "siglip2-subject-aligned"
DEFAULT_TAU_BG = 0.0
OWNERSHIP_BACKGROUND_LOGIT = 0.0
CONTEXT_SCALE_DEFAULTS = {"context_center": 0.0, "context_scale": 1.0}
CALIBRATION_PARAMETERS = {
    "coverage_weights": "coverage_weight",
    "context_weights": "context_weight",
}
CALIBRATED_RETRIEVAL_KEYS = tuple(CALIBRATION_PARAMETERS.values())
SELECTED_RETRIEVAL_KEYS = (
    *CALIBRATED_RETRIEVAL_KEYS,
    *CONTEXT_SCALE_DEFAULTS,
    "tau_bg",
    "top_m",
    "fda_k",
)


def selected_retrieval_values(settings):
    return {key: settings[key] for key in SELECTED_RETRIEVAL_KEYS}


def validate_checkpoint_contract(checkpoint):
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError(
            "unsupported checkpoint architecture; train with configs/proposed.yaml"
        )
    return ARCHITECTURE_VERSION
