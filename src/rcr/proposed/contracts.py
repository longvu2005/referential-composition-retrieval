"""Checkpoint names and validation selection fields; no model runtime imports."""

ARCHITECTURE_VERSION = "fafa-aligned-pair-cls-v10"
BASELINE_ARCHITECTURE_VERSION = "fafa-aligned-pair-cls-v6"

DEFAULT_OWNER_MODE = "crop_log_softmax"
OWNER_MODES = (DEFAULT_OWNER_MODE,)

FIXED_FINE_KEYS = (
    "pooling",
    "fine_score_mode",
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
)


def validate_checkpoint_contract(checkpoint: dict) -> str:
    """Context weights trained with an older person representation are incompatible."""
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError(
            "unsupported checkpoint architecture. Train with configs/proposed.yaml."
        )
    return ARCHITECTURE_VERSION
