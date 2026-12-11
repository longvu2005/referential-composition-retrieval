"""Test binding by moving condition evidence to another candidate person."""

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.model import CosineEvidence, PairEvidence


class MovedCondition:
    def condition_rows(self, rows, run, index, move_seed):
        return super().condition_rows(
            rows, run, index, 11 if move_seed is None else move_seed
        )


class MovedPair(MovedCondition, PairEvidence):
    pass


class MovedCosines(MovedCondition, CosineEvidence):
    pass


class BindingMoved(FairAblation):
    def make_pair(self, cfg):
        return MovedPair(cfg)

    def make_moment_pair(self, cfg):
        return MovedCosines()
