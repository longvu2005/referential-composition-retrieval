"""Secondary gate control frozen at the main initialization."""

from rcr.whoweave.ablation.global_crop_share import GlobalCropInteraction
from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation


class FixedCropShare(SharedInitializationAblation):
    def make_scene_interaction(self, cfg):
        context = GlobalCropInteraction(cfg["apsi"])
        context.crop_gate_bias.requires_grad_(False)
        return context
