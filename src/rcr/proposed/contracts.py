"""Architecture, checkpoint and score contracts of the SigLIP 2 D + A4 recipe."""

import hashlib
import json
import math

import torch

ARCHITECTURE_VERSION = "siglip2-d-a4"
CHECKPOINT_FORMAT = 1
SCORE_SCHEMA_VERSION = 8

NATIVE_DIM = 768
IDENTITY_DIM = 256
TOP_M = 500

# Frozen fallback grounding and both matchers keep every BPJDet slot.
GROUNDING_TAU_BG = 0.0
OWNERSHIP_BACKGROUND_LOGIT = 0.0
DUPLICATE_IOU = 1.0

# Locked Bound Hybrid Context (A4) constants.
LOCAL_BODY_WEIGHT = 0.85
LOCAL_HEAD_WEIGHT = 0.15
HYBRID_WEIGHTS = {
    "local": 0.65,
    "local_scene_delta": 0.35,
    "role_margin": 0.5,
    "horizontal": 1.1,
    "position": 0.3,
}
HORIZONTAL_SCALE = 0.035

RECIPE_KEYS = (
    "top_m",
    "coarse_weights",
    "fine_weights",
    "identity_threshold",
    "identity_weight",
    "context_weight",
)
CALIBRATION_KEYS = ("confidence", "identity_margin", "context_scale")
CONFIDENCE_KEYS = ("center", "scale", "coef", "bias")
CONFIDENCE_FEATURES = (
    "min_matched_cosine",
    "mean_matched_cosine",
    "min_margin_to_best_alternative",
    "mean_margin_to_swapped_targets",
    "selector_posterior",
    "both_target_heads_valid",
)
# Settings bound to validation selection; TEST must reuse them unchanged.
SELECTED_RETRIEVAL_KEYS = RECIPE_KEYS


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def recipe_values(recipe):
    """Validate the locked score recipe of one seed."""
    if not isinstance(recipe, dict) or set(recipe) != set(RECIPE_KEYS):
        raise ValueError(f"recipe must contain exactly {', '.join(RECIPE_KEYS)}")
    if type(recipe["top_m"]) is not int or recipe["top_m"] < 1:
        raise ValueError("recipe.top_m must be a positive integer")
    for key, size in (("coarse_weights", 2), ("fine_weights", 4)):
        values = recipe[key]
        if (
            not isinstance(values, list | tuple)
            or len(values) != size
            or not all(_finite(value) for value in values)
        ):
            raise ValueError(f"recipe.{key} must contain {size} finite numbers")
    if not _finite(recipe["identity_threshold"]) or not (
        -1 <= recipe["identity_threshold"] <= 1
    ):
        raise ValueError("recipe.identity_threshold must be in [-1, 1]")
    for key in ("identity_weight", "context_weight"):
        if not _finite(recipe[key]) or recipe[key] < 0:
            raise ValueError(f"recipe.{key} must be finite and nonnegative")
    return {
        "top_m": recipe["top_m"],
        "coarse_weights": [float(v) for v in recipe["coarse_weights"]],
        "fine_weights": [float(v) for v in recipe["fine_weights"]],
        "identity_threshold": float(recipe["identity_threshold"]),
        "identity_weight": float(recipe["identity_weight"]),
        "context_weight": float(recipe["context_weight"]),
    }


def calibration_values(calibration):
    """Validate TRAIN-fitted confidence, fallback margin and context scale."""
    if not isinstance(calibration, dict) or set(calibration) != set(CALIBRATION_KEYS):
        raise ValueError(
            f"calibration must contain exactly {', '.join(CALIBRATION_KEYS)}"
        )
    confidence = calibration["confidence"]
    if confidence is not None:
        if not isinstance(confidence, dict) or not set(CONFIDENCE_KEYS) <= set(
            confidence
        ):
            raise ValueError("calibration.confidence needs center/scale/coef/bias")
        for key in ("center", "scale", "coef"):
            values = confidence[key]
            if len(values) != len(CONFIDENCE_FEATURES) or not all(
                _finite(v) for v in values
            ):
                raise ValueError(f"calibration.confidence.{key} must have 6 values")
        if any(value <= 0 for value in confidence["scale"]):
            raise ValueError("calibration.confidence.scale must be positive")
        if not _finite(confidence["bias"]):
            raise ValueError("calibration.confidence.bias must be finite")
    for key in ("identity_margin", "context_scale"):
        if not _finite(calibration[key]) or calibration[key] <= 0:
            raise ValueError(f"calibration.{key} must be finite and positive")
    return calibration


def tensor_digest(value):
    """Stable digest of nested tensors and JSON values, independent of paths."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous().reshape(-1)
            digest.update(f"T{tensor.dtype}{tuple(item.shape)}".encode())
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"{")
            for key in sorted(item):
                digest.update(json.dumps(str(key)).encode())
                visit(item[key])
            digest.update(b"}")
        elif isinstance(item, list | tuple):
            digest.update(b"[")
            for element in item:
                visit(element)
            digest.update(b"]")
        else:
            digest.update(json.dumps(item, sort_keys=True).encode())

    visit(value)
    return digest.hexdigest()


CHECKPOINT_CONTENT = (
    "seed",
    "encoder",
    "detector",
    "contracts",
    "identity",
    "selector",
    "grounding",
    "recipe",
    "calibration",
    "training",
    "provenance",
)


def checkpoint_fingerprint(checkpoint):
    return tensor_digest({key: checkpoint[key] for key in CHECKPOINT_CONTENT})


def validate_checkpoint_contract(checkpoint):
    """Reject other architectures, schema changes and modified checkpoint content."""
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a mapping")
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError(
            "unsupported checkpoint architecture "
            f"{checkpoint.get('architecture_version')!r}; train or import a "
            f"{ARCHITECTURE_VERSION} checkpoint with tools/run.py train"
        )
    if checkpoint.get("checkpoint_format") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported D + A4 checkpoint format")
    missing = [key for key in CHECKPOINT_CONTENT if key not in checkpoint]
    if missing:
        raise ValueError(f"checkpoint is missing {', '.join(missing)}")
    if checkpoint.get("fingerprint") != checkpoint_fingerprint(checkpoint):
        raise ValueError("checkpoint content differs from its recorded fingerprint")
    recipe_values(checkpoint["recipe"])
    calibration_values(checkpoint["calibration"])
    identity = checkpoint["identity"]
    for view in ("body", "head"):
        weight = identity.get(view)
        if not isinstance(weight, torch.Tensor) or weight.shape != (
            IDENTITY_DIM,
            NATIVE_DIM,
        ):
            raise ValueError(f"identity.{view} must be a [256, 768] projection")
    return ARCHITECTURE_VERSION
