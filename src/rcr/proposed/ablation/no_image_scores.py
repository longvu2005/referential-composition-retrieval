"""Test the contribution of coarse image scores to residual fusion."""

import torch

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.model import Fusion


class NoImageFusion(Fusion):
    def image_features(self, run, pick, stats):
        return torch.zeros_like(super().image_features(run, pick, stats))


class NoImageScores(FairAblation):
    def make_fusion(self, cfg):
        return NoImageFusion(cfg)
