"""Constant geometry preferences by mention order, fit with the main protocol."""

import torch
from torch import nn

from rcr.whoweave.rerank.model import IdentityBoundReranker


class ConstantPositionReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(2, 5))

    def forward(self, tokens, rows, dropout=0.0):
        value = self.value[None].expand(len(rows), -1, -1)
        return torch.where(tokens["reverse"][rows, None, None], value.flip(1), value)


class SentenceFreePosition(IdentityBoundReranker):
    pass
