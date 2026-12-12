"""Test whether max pooling supplies useful existential person evidence."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import Module

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import PersonEvidencePooling


class SumOnlyPersonPooling(PersonEvidencePooling):
    def maximum(self, total: Tensor, local: Tensor, e: Tensor) -> Tensor:
        """Segment maximum of person evidence e [N, R, F]."""
        return torch.zeros_like(total)


class WithoutMaxPooling(SharedInitializationAblation):
    def make_person_pooling(self, cfg: dict) -> Module:
        """Construct the candidate-person pooling component."""
        return SumOnlyPersonPooling()
