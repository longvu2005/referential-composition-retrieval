"""Checkpoint names and validation selection fields; no model runtime imports."""

ARCHITECTURE_VERSION = "fafa-aligned-pair-cls-v7"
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
    """Allow v6 import only when copying its metric preserves the scorer.

    Older defaults were raw-logit ownership and penalized pooling. Resolving a
    missing v6 setting with today's defaults would silently change the method.
    Current checkpoints use the single v7 architecture; no legacy scorer runs.
    """
    architecture = checkpoint.get("architecture_version")
    if architecture not in (BASELINE_ARCHITECTURE_VERSION, ARCHITECTURE_VERSION):
        raise ValueError(
            "checkpoint requires the v6 baseline or current matching architecture"
        )
    if architecture == BASELINE_ARCHITECTURE_VERSION:
        config = checkpoint["config"]
        matching = config.get("model", {}).get("fine_matching") or {}
        if matching.get("owner_mode") != DEFAULT_OWNER_MODE:
            raise ValueError(
                "v6 checkpoint requires explicit owner_mode=crop_log_softmax; "
                "a missing legacy owner_mode means raw_logit"
            )
        if config.get("retrieval", {}).get("pooling") != "subject_mean":
            raise ValueError(
                "v6 checkpoint requires explicit pooling=subject_mean; "
                "a missing legacy pooling means penalized"
            )
    return architecture
