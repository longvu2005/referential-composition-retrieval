"""Checkpoint and initial ranking contracts for projected identity and caption."""

from __future__ import annotations

import math

import torch

from rcr.common.torch_io import tensor_digest
from rcr.whoweave.coarse.schema import SCORE_SCHEMA_VERSION as SCORE_SCHEMA_VERSION
from rcr.whoweave.coarse.schema import SCORING_KEYS as SCORING_KEYS
from rcr.whoweave.features import NATIVE_DIM
from rcr.whoweave.features.crops import CROP_POLICY
from rcr.whoweave.features.encoders import CAPTION_TEXT_POLICY

COARSE_ARCHITECTURE_ID = "whoweave-reference-grounded-coarse"
COARSE_CHECKPOINT_FORMAT = 6

IDENTITY_DIM = 256


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def scoring_values(scoring: dict) -> dict:
    """Validate the initial ranking settings."""
    if not isinstance(scoring, dict) or set(scoring) != set(SCORING_KEYS):
        raise ValueError(f"scoring must contain exactly {', '.join(SCORING_KEYS)}")
    if type(scoring["shortlist_size"]) is not int or scoring["shortlist_size"] < 1:
        raise ValueError("coarse.scoring.shortlist_size must be a positive integer")
    values = scoring["initial_weights"]
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 2
        or not all(_finite(v) for v in values)
    ):
        raise ValueError(
            "coarse.scoring.initial_weights must contain two finite numbers"
        )
    return {
        "shortlist_size": scoring["shortlist_size"],
        "initial_weights": [float(v) for v in scoring["initial_weights"]],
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
    caption = checkpoint["training"].get("native_text", {})
    upstream = checkpoint["provenance"].get("upstream_sha256", {})
    if (
        checkpoint["contracts"] != contracts_record()
        or caption.get("policy") != CAPTION_TEXT_POLICY
        or upstream.get("native_text") != caption
    ):
        raise ValueError("coarse feature contracts or caption text policy differ")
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
        "native_text_policy": CAPTION_TEXT_POLICY,
    }
