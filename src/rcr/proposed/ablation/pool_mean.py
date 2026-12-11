"""Test whether max pooling supplies useful existential person evidence."""

import torch

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.model import Pooling


class MeanPooling(Pooling):
    def maximum(self, total, local, e):
        return torch.zeros_like(total)


class PoolMean(FairAblation):
    def make_pool(self, cfg):
        return MeanPooling()
