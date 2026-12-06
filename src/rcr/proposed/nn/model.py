"""The single production architecture: SigLIP 2 identity D with Bound Hybrid A4."""

from dataclasses import dataclass

import torch

from rcr.proposed.contracts import (
    ARCHITECTURE_VERSION,
    CHECKPOINT_FORMAT,
    calibration_values,
    checkpoint_fingerprint,
    recipe_values,
    validate_checkpoint_contract,
)
from rcr.proposed.nn.grounding import load_grounding
from rcr.proposed.nn.selector import SelectorScorer


@dataclass
class RCRModel:
    """Frozen inference components restored from one validated checkpoint."""

    seed: int
    identity_weights: tuple[torch.Tensor, torch.Tensor]
    selector: SelectorScorer
    selector_null: float
    grounding: torch.nn.Module
    recipe: dict
    calibration: dict
    checkpoint: dict

    architecture_version = ARCHITECTURE_VERSION

    @classmethod
    def from_checkpoint(cls, checkpoint, device):
        validate_checkpoint_contract(checkpoint)
        selector = SelectorScorer(residual=True)
        selector.load_state_dict(checkpoint["selector"]["state"])
        selector = selector.to(device).eval().requires_grad_(False)
        identity = checkpoint["identity"]
        return cls(
            seed=checkpoint["seed"],
            identity_weights=(identity["body"].float(), identity["head"].float()),
            selector=selector,
            selector_null=float(checkpoint["selector"]["null"]),
            grounding=load_grounding(checkpoint["grounding"], device),
            recipe=recipe_values(checkpoint["recipe"]),
            calibration=calibration_values(checkpoint["calibration"]),
            checkpoint=checkpoint,
        )


def build_checkpoint(
    *,
    seed,
    encoder,
    detector,
    contracts,
    identity,
    selector,
    grounding,
    recipe,
    calibration,
    training,
    provenance,
):
    """Assemble and fingerprint a D + A4 checkpoint."""
    checkpoint = {
        "architecture_version": ARCHITECTURE_VERSION,
        "checkpoint_format": CHECKPOINT_FORMAT,
        "seed": seed,
        "encoder": encoder,
        "detector": detector,
        "contracts": contracts,
        "identity": {
            "body": identity["body"].detach().cpu().float().contiguous(),
            "head": identity["head"].detach().cpu().float().contiguous(),
        },
        "selector": selector,
        "grounding": grounding,
        "recipe": recipe_values(recipe),
        "calibration": calibration_values(calibration),
        "training": training,
        "provenance": provenance,
    }
    checkpoint["fingerprint"] = checkpoint_fingerprint(checkpoint)
    validate_checkpoint_contract(checkpoint)
    return checkpoint
