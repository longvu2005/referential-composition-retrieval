"""Checkpoint names and validation selection fields; no model runtime imports."""

ARCHITECTURE_VERSION = "fafa-aligned-pair-cls-v6"
POOLED_PERSON_ARCHITECTURE = "fafa-aligned-pair-cls-v5"
SHARED_BINDING_ARCHITECTURE = "fafa-aligned-pair-cls-v4"


def checkpoint_state_trained(checkpoint: dict) -> bool:
    """Older checkpoints without a pair counter retain their original state policy."""
    return (
        checkpoint["config"].get("loss", {}).get("state_weight", 1.0) > 0
        and checkpoint.get("state_supervised_pairs", 1) > 0
    )


def checkpoint_context_trained(checkpoint: dict) -> bool:
    """Resolve context support from the training checkpoint, including older runs."""
    if "context_trained" in checkpoint:
        trained = checkpoint["context_trained"]
        if type(trained) is not bool:
            raise ValueError("checkpoint context availability must be a boolean")
        return trained
    config = checkpoint["config"]
    loss = config.get("loss", {})
    return (
        loss.get("context_weight", 1.0) > 0
        and checkpoint.get("epoch", 1)
        > config.get("train", {}).get("context_warmup_epochs", 0)
        and (
            config.get("retrieval", {}).get("context_weight", 1.0) > 0
            # Older checkpoints could train H solely on edited conditions.
            or loss.get("context_swap_weight", 0.0) > 0
        )
    )


DEFAULT_OWNER_MODE = "raw_logit"
OWNER_MODES = (DEFAULT_OWNER_MODE, "crop_log_softmax")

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
