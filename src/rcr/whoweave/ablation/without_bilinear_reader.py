"""Test the learned bilinear condition reader against frozen cosine evidence."""

from __future__ import annotations

from torch.nn import Module

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import FrozenCosinePairReader


class WithoutBilinearReader(SharedInitializationAblation):
    def make_pair_reader(self, cfg: dict) -> Module:
        """Construct the identity and condition evidence reader."""
        return FrozenCosinePairReader()
