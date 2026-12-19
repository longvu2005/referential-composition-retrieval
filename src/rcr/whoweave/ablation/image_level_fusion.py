"""Learned image-only baseline over the same stable S_init prefix."""

import torch
from torch import nn

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.ablation.without_apsi import CropRerankerEvidence
from rcr.whoweave.rerank.model import CropConditionContext, FrozenCosinePairReader


class ImageLevelFusion(SharedInitializationAblation):
    role_fit_mode = "zero"
    reranker_evidence_class = CropRerankerEvidence

    def __init__(self, cfg):
        super().__init__(cfg)
        # The image-only replacement has no person or pair pathway.
        del (
            self.log_temperature,
            self.absent_similarity,
            self.pair_encoder,
            self.pair_output,
        )

    def make_person_encoder(self, cfg):
        return nn.Identity()

    def make_pair_reader(self, cfg):
        return FrozenCosinePairReader()

    def make_scene_interaction(self, cfg):
        return CropConditionContext()

    def make_fusion(self, cfg):
        h = cfg["fusion_hidden_dim"]
        net = nn.Module()
        net.hidden_layers = nn.Sequential(
            nn.Linear(3, h), nn.GELU(), nn.Linear(h, h), nn.GELU()
        )
        net.output_layer = nn.Linear(h, 1)
        nn.init.zeros_(net.output_layer.weight)
        nn.init.zeros_(net.output_layer.bias)
        return net

    def forward(self, ev, run, pick, stats, reassignment_seed=None, *, swap=False):
        if reassignment_seed is not None:
            raise ValueError("image-level fusion has no condition rows")
        identity = run["initial_z_id"][pick]
        image = run["image_features"][pick]
        z = (identity[..., None] - stats["initial_z_id"][0]) / stats["initial_z_id"][1]
        d = (image - stats["image_features"][0]) / stats["image_features"][1]
        net = self.fusion
        return net.output_layer(net.hidden_layers(torch.cat((z, d), -1)))[..., 0]
