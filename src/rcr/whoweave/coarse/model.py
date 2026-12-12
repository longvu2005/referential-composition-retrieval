"""Restore frozen identity correspondence + Bound Hybrid Context inference components
and construct validated coarse
checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rcr.whoweave.coarse.contracts import (
    COARSE_ARCHITECTURE_ID,
    COARSE_CHECKPOINT_FORMAT,
    calibration_values,
    checkpoint_fingerprint,
    scoring_values,
    validate_checkpoint_contract,
)
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions


@dataclass
class CoarseRetrievalModel:
    """Frozen inference components restored from one validated checkpoint."""

    identity_weights: tuple[torch.Tensor, torch.Tensor]
    memberships: ReferenceMembershipPredictions
    scoring: dict
    calibration: dict

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: dict,
        memberships: ReferenceMembershipPredictions,
    ) -> CoarseRetrievalModel:
        """Restore validated identity correspondence + Bound Hybrid Context parameters
        bound to the membership SHA.
        """
        validate_checkpoint_contract(checkpoint)
        memberships.check_checkpoint(checkpoint)
        identity_projections = checkpoint["identity_projections"]
        return cls(
            identity_weights=(
                identity_projections["body"].float(),
                identity_projections["head"].float(),
            ),
            memberships=memberships,
            scoring=scoring_values(checkpoint["scoring"]),
            calibration=calibration_values(checkpoint["calibration"]),
        )


def build_checkpoint(
    *,
    seed: int,
    encoder: dict,
    detector: dict,
    contracts: dict,
    identity_projections: dict,
    scoring: dict,
    calibration: dict,
    training: dict,
    provenance: dict,
) -> dict:
    """Assemble and fingerprint a identity correspondence + Bound Hybrid Context
    checkpoint.
    """
    checkpoint = {
        "architecture_version": COARSE_ARCHITECTURE_ID,
        "checkpoint_format": COARSE_CHECKPOINT_FORMAT,
        "seed": seed,
        "encoder": encoder,
        "detector": detector,
        "contracts": contracts,
        "identity_projections": {
            "body": identity_projections["body"].detach().cpu().float().contiguous(),
            "head": identity_projections["head"].detach().cpu().float().contiguous(),
        },
        "scoring": scoring_values(scoring),
        "calibration": calibration_values(calibration),
        "training": training,
        "provenance": provenance,
    }
    checkpoint["fingerprint"] = checkpoint_fingerprint(checkpoint)
    validate_checkpoint_contract(checkpoint)
    return checkpoint
