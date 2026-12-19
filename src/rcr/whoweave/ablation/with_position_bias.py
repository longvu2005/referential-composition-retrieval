"""C2 appendix: restore the former main's person-relative APSI adjustment."""

import torch
from torch import nn

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import AdaptivePersonSceneInteraction


class PositionBiasedSceneInteraction(AdaptivePersonSceneInteraction):
    def _init_selection(self, cfg):
        super()._init_selection(cfg)
        self.position_bucket_factors = nn.Parameter(torch.zeros(33, 8))
        self.position_text_projection = nn.Parameter(torch.randn(768, 8) / 8**0.5)
        self.position_bias = nn.Parameter(torch.zeros(33))
        with torch.no_grad():
            ring = (torch.arange(32) // 8).float()
            self.position_bias[1:] = -(ring + 1)

    def selection(self, ev, views, Zi, owner, rows):
        beta = (
            self.position_bias
            + (views @ self.position_text_projection) @ self.position_bucket_factors.T
        )

        def add_position(logit, local, frow, own, part):
            bk = ev.scene_tokens.position_buckets[frow].long()
            return logit + beta[own].gather(2, bk[:, None].expand(-1, 2, -1))

        return add_position


class WithPositionBias(SharedInitializationAblation):
    def make_scene_interaction(self, cfg):
        return PositionBiasedSceneInteraction(cfg["apsi"])
