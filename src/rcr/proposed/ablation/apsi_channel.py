"""Test an independent scene channel against the convex crop/scene mixture."""

import torch
from torch import nn

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.model import SceneContext


class ChannelScene(SceneContext):
    def mix(self, cos, ctx, lse, covered, ev, text, owner, sub):
        cos.append(torch.where(covered[:, None], ctx[:, sub.clamp(0, 1)], cos[0]))
        return cos


class APSIChannel(FairAblation):
    def make_phi(self, cfg):
        return nn.Sequential(
            nn.Linear(4, cfg["phi_hidden"]),
            nn.GELU(),
            nn.Linear(cfg["phi_hidden"], cfg["width"]),
            nn.GELU(),
        )

    def make_scene(self, cfg):
        return ChannelScene(cfg["apsi"])

    def make_moment_scene(self, cfg):
        return ChannelScene(cfg["apsi"])
