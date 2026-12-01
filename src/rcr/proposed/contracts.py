"""Checkpoint names and validation selection fields; no model runtime imports."""

ARCHITECTURE_VERSION = "fafa-aligned-pair-cls-v8"
BASELINE_ARCHITECTURE_VERSION = "fafa-aligned-pair-cls-v6"
LEGACY_MATCHING_ARCHITECTURE_VERSION = "fafa-aligned-pair-cls-v7"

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
    """Accept the current contract and check legacy inference settings.

    A missing v6 owner or pooling setting had different defaults. Retrieval
    also checks that legacy model weights can use the shared identity head.
    """
    architecture = checkpoint.get("architecture_version")
    if architecture not in (
        ARCHITECTURE_VERSION,
        BASELINE_ARCHITECTURE_VERSION,
        LEGACY_MATCHING_ARCHITECTURE_VERSION,
    ):
        raise ValueError(
            "unsupported checkpoint architecture. Train with configs/proposed.yaml."
        )
    config = checkpoint["config"]
    text_lora = config["model"].get("text_lora")
    if "lora" in checkpoint["text_encoder"] or (
        text_lora is not None
        and (
            not isinstance(text_lora, dict)
            or text_lora.get("enabled", False) is not False
        )
    ):
        raise ValueError(
            "checkpoint requires CLIP LoRA adapters. Use the original code to "
            "reproduce its rankings or train a new checkpoint."
        )
    if architecture == BASELINE_ARCHITECTURE_VERSION:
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
