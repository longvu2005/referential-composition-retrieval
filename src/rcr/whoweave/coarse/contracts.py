"""Architecture, checkpoint and score contracts of the SigLIP 2 identity correspondence
coarse.scoring.
"""

from __future__ import annotations

import math

import torch

from rcr.common.torch_io import tensor_digest
from rcr.whoweave.coarse.schema import SCORING_KEYS as SCORING_KEYS
from rcr.whoweave.features import NATIVE_DIM
from rcr.whoweave.features.crops import CROP_POLICY
from rcr.whoweave.features.encoders import NATIVE_TEXT_POLICY

COARSE_ARCHITECTURE_ID = "whoweave-reference-grounded-coarse"
COARSE_CHECKPOINT_FORMAT = 5
SCORE_SCHEMA_VERSION = 12

IDENTITY_DIM = 256


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def scoring_values(scoring: dict) -> dict:
    """Validate the identity correspondence scoring settings."""
    if not isinstance(scoring, dict) or set(scoring) != set(SCORING_KEYS):
        raise ValueError(f"scoring must contain exactly {', '.join(SCORING_KEYS)}")
    if type(scoring["shortlist_size"]) is not int or scoring["shortlist_size"] < 1:
        raise ValueError("coarse.scoring.shortlist_size must be a positive integer")
    for key, size in (("initial_weights", 2), ("correspondence_weights", 4)):
        values = scoring[key]
        if (
            not isinstance(values, list | tuple)
            or len(values) != size
            or not all(_finite(value) for value in values)
        ):
            raise ValueError(f"coarse.scoring.{key} must contain {size} finite numbers")
    if not _finite(scoring["assignment_threshold"]) or not (
        -1 <= scoring["assignment_threshold"] <= 1
    ):
        raise ValueError("coarse.scoring.assignment_threshold must be in [-1, 1]")
    return {
        "shortlist_size": scoring["shortlist_size"],
        "initial_weights": [float(v) for v in scoring["initial_weights"]],
        "correspondence_weights": [float(v) for v in scoring["correspondence_weights"]],
        "assignment_threshold": float(scoring["assignment_threshold"]),
    }


CHECKPOINT_CONTENT = (
    "seed",
    "encoder",
    "detector",
    "contracts",
    "identity_projections",
    "scoring",
    "training",
    "provenance",
)


def checkpoint_fingerprint(checkpoint: dict) -> str:
    """Hash checkpoint contents excluding the fingerprint field itself."""
    return tensor_digest({key: checkpoint[key] for key in CHECKPOINT_CONTENT})


def validate_checkpoint_contract(checkpoint: dict) -> None:
    """Reject other architectures, schema changes and modified checkpoint content."""
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a mapping")
    if checkpoint.get("architecture_version") != COARSE_ARCHITECTURE_ID:
        raise ValueError(
            "unsupported checkpoint architecture "
            f"{checkpoint.get('architecture_version')!r}; "
            "rebuild with the current code"
        )
    if checkpoint.get("checkpoint_format") != COARSE_CHECKPOINT_FORMAT:
        raise ValueError(
            "unsupported coarse checkpoint format; rebuild with the current code"
        )
    missing = [key for key in CHECKPOINT_CONTENT if key not in checkpoint]
    if missing:
        raise ValueError(f"checkpoint is missing {', '.join(missing)}")
    if checkpoint.get("fingerprint") != checkpoint_fingerprint(checkpoint):
        raise ValueError("checkpoint content differs from its recorded fingerprint")
    scoring_values(checkpoint["scoring"])
    for key in ("training", "provenance"):
        digest = checkpoint[key].get("membership_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError(
                f"{key}.membership_sha256 is missing or invalid; "
                "rebuild with the current code"
            )
    if (
        checkpoint["training"]["membership_sha256"]
        != checkpoint["provenance"]["membership_sha256"]
    ):
        raise ValueError("checkpoint membership sha256 records differ")
    identity = checkpoint["identity_projections"]
    for view in ("body", "head"):
        weight = identity.get(view)
        if not isinstance(weight, torch.Tensor) or weight.shape != (
            IDENTITY_DIM,
            NATIVE_DIM,
        ):
            raise ValueError(f"identity.{view} must be a [256, 768] projection")
    return COARSE_ARCHITECTURE_ID


def contracts_record() -> dict:
    """Frozen feature and text policies required by an identity checkpoint."""
    return {
        "crop_preprocessing": CROP_POLICY,
        "native_text_policy": NATIVE_TEXT_POLICY,
    }
