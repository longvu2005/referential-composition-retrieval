"""Frozen SigLIP 2 Subject grounding used when the selector route does not apply."""

import torch
from torch import nn

from rcr.proposed.contracts import DUPLICATE_IOU, GROUNDING_TAU_BG
from rcr.proposed.matching import exclusive_membership
from rcr.proposed.nn.binding import EvidenceBinding, masked_mean

GROUNDING_PREFIX = "grounding."
DEFAULT_GROUNDING_CONFIG = {
    "input_dim": 768,
    "text_input_dim": 768,
    "dim": 256,
    "num_heads": 4,
    "dropout": 0.1,
}


class SubjectGrounding(nn.Module):
    """Predict a description-conditioned logit for every Subject/detection pair."""

    def __init__(self, input_dim, text_input_dim, dim, num_heads, dropout):
        super().__init__()
        self.text_proj = nn.Linear(text_input_dim, dim)
        self.binding = EvidenceBinding(input_dim, dim, num_heads, dropout)
        self.score = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )

    def forward(self, evidence, selections, selection_mask):
        description = masked_mean(
            self.text_proj(
                selections.float().masked_fill(~selection_mask[..., None], 0)
            ),
            selection_mask,
            2,
        )
        projected = self.binding.project(evidence)
        seeds = description[:, None].expand(-1, evidence.roi.shape[1], -1, -1)
        bound = self.binding(seeds, projected)
        # Preserve both description and visual support in the ownership classifier.
        return (
            self.score(torch.cat((bound, seeds, bound * seeds), -1))
            .squeeze(-1)
            .transpose(1, 2)
        )


def grounding_state(state):
    """Keep only the fallback grounding weights of a schema-7 or D + A4 state."""
    if all(key.startswith(GROUNDING_PREFIX) for key in state):
        state = {
            key.removeprefix(GROUNDING_PREFIX): value for key, value in state.items()
        }
    else:
        state = {
            key.removeprefix(GROUNDING_PREFIX): value
            for key, value in state.items()
            if key.startswith(GROUNDING_PREFIX)
        }
    if not state:
        raise ValueError("checkpoint has no grounding.* weights")
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def load_grounding(record, device):
    """Instantiate the frozen fallback module in eval mode."""
    module = SubjectGrounding(**record["config"])
    module.load_state_dict(record["state"])
    return module.to(device).eval().requires_grad_(False)


@torch.no_grad()
def fallback_membership(module, evidence, text, person_mask):
    """Exclusive ownership with background logit 0 and no box suppression."""
    logits = module(evidence, text["selections"], text["selection_mask"])
    valid = person_mask & evidence.roi_mask.any(-1)
    return exclusive_membership(
        logits,
        text["subject_mask"],
        valid,
        evidence.boxes,
        duplicate_iou=DUPLICATE_IOU,
        tau_bg=GROUNDING_TAU_BG,
    )
