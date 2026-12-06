"""Ground Subject descriptions using only SigLIP and shared geometry."""

import torch
from torch import nn

from rcr.proposed.nn.binding import EvidenceBinding, masked_mean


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
