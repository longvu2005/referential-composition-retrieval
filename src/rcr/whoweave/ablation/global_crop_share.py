"""A single learned sigmoid(b), preserving the APSI selector and body-only mixture."""

import torch

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import AdaptivePersonSceneInteraction


class GlobalCropInteraction(AdaptivePersonSceneInteraction):
    def __init__(self, cfg):
        super().__init__(cfg)
        # Retain names and initial shared weights; these inputs leave the gate.
        self.crop_gate_weight.requires_grad_(False)
        self.partition_gate_weight.requires_grad_(False)

    def mix(self, cos, ctx, lse, covered, ev, text, owner, sub):
        share = torch.sigmoid(self.crop_gate_bias)
        k = sub.clamp(0, 1)
        if getattr(self, "collect_pair_diagnostics", False):
            self._gate_pairs = (
                share.detach().expand(len(covered), len(sub)),
                covered.detach(),
            )
        cos[0] = torch.where(
            covered[:, None], share * cos[0] + (1 - share) * ctx[:, k], cos[0]
        )
        self.mean_crop_share = float(share.detach()) if covered.any() else float("nan")
        return cos


class GlobalCropShare(SharedInitializationAblation):
    def make_scene_interaction(self, cfg):
        return GlobalCropInteraction(cfg["apsi"])
