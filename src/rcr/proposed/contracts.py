"""Checkpoint names and validation selection fields; no model runtime imports."""

ARCHITECTURE_VERSION = "fafa-aligned-pair-cls-v12"
BASELINE_ARCHITECTURE_VERSION = "fafa-aligned-pair-cls-v6"
DEFAULT_TAU_BG = 0.0
OWNERSHIP_BACKGROUND_LOGIT = 0.0
# Historical bounded artifacts omitted these values.
CONTEXT_SCALE_DEFAULTS = {
    "context_center": 0.013627292588353157,
    "context_scale": 4.114328861236572,
}

FIXED_FINE_KEYS = (
    "pooling",
    "fine_score_mode",
    *CONTEXT_SCALE_DEFAULTS,
)

CALIBRATION_PARAMETERS = {
    "coverage_weights": "coverage_weight",
    "context_weights": "context_weight",
    "fine_coarse_weights": "fine_coarse_weight",
}
CALIBRATED_RETRIEVAL_KEYS = tuple(CALIBRATION_PARAMETERS.values())

SELECTED_RETRIEVAL_KEYS = (
    *FIXED_FINE_KEYS,
    *CALIBRATED_RETRIEVAL_KEYS,
    "coarse_beta",
    "top_m",
    "tau_bg",
)


def selected_retrieval_values(settings: dict) -> dict:
    """Keep the selection fields recorded by the source scorer."""
    return {
        key: settings[key]
        for key in SELECTED_RETRIEVAL_KEYS
        if key in settings or key not in ("tau_bg", *CONTEXT_SCALE_DEFAULTS)
    }


def validate_checkpoint_contract(checkpoint: dict) -> str:
    """The selector and matching base must use the trained architecture."""
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError(
            "unsupported checkpoint architecture. Train with configs/proposed.yaml."
        )
    return ARCHITECTURE_VERSION
