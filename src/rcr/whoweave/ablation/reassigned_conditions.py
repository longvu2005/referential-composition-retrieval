"""Test binding by moving condition evidence to another candidate person."""

from __future__ import annotations

from torch import Tensor
from torch.nn import Module

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import FrozenCosinePairReader, IdentityBoundPairReader


class ReassignedConditionRows:
    def condition_rows(
        self, rows: Tensor, run: dict, index: Tensor, reassignment_seed: int
    ) -> Tensor:
        """Candidate row indices [N], optionally moved within each image."""
        return super().condition_rows(
            rows, run, index, 11 if reassignment_seed is None else reassignment_seed
        )


class ReassignedPairReader(ReassignedConditionRows, IdentityBoundPairReader):
    pass


class ReassignedCosineReader(ReassignedConditionRows, FrozenCosinePairReader):
    pass


class ReassignedConditions(SharedInitializationAblation):
    def make_pair_reader(self, cfg: dict) -> Module:
        """Construct the identity and condition evidence reader."""
        return ReassignedPairReader(cfg)

    def make_normalization_pair_reader(self, cfg: dict) -> Module:
        """Construct the frozen pair reader for TRAIN moment estimation."""
        return ReassignedCosineReader()
