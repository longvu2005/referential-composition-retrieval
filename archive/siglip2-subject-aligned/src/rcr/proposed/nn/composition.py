"""Bind each condition marker to its Subject slot and role in the sentence."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from rcr.proposed.nn.binding import masked_mean, read_attention


@dataclass
class ConditionEncoding:
    roles: Tensor
    summary: Tensor
    order: Tensor
    subjects: Tensor


class StructuredComposition(nn.Module):
    """Build one condition read per Subject, using all of its bound mentions."""

    def __init__(self, input_dim, dim, num_heads, dropout, max_subjects=2):
        super().__init__()
        self.text_proj = nn.Linear(input_dim, dim)
        self.role = nn.Embedding(max_subjects, dim)
        self.attention = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, change, mask, mentions, subjects):
        tokens = self.text_proj(change.float().masked_fill(~mask[..., None], 0))
        mentions = mentions.bool() & mask[:, None] & subjects[..., None]
        positions = torch.arange(change.shape[1], device=change.device)
        first = (
            positions.expand_as(mentions)
            .masked_fill(~mentions, change.shape[1])
            .amin(-1)
        )
        order = first.argsort(dim=1, stable=True)
        rank = order.argsort(dim=1)
        marker = masked_mean(tokens[:, None], mentions, 2)
        roles = marker + self.role(rank)
        roles = self.norm(roles + read_attention(self.attention, roles, tokens, mask))
        roles = roles.masked_fill(~subjects[..., None], 0)
        return ConditionEncoding(roles, masked_mean(tokens, mask, 1), order, subjects)
