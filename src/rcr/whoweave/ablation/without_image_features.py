"""Test the contribution of caption and count to direct fusion."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import Module

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import ResidualFusion


class ZeroImageFeatureFusion(ResidualFusion):
    def image_features(self, run: dict, pick: Tensor, stats: dict) -> Tensor:
        """Standardized image evidence [B, K, 2]."""
        return torch.zeros_like(super().image_features(run, pick, stats))


class WithoutImageFeatures(SharedInitializationAblation):
    def make_fusion(self, cfg: dict) -> Module:
        """Construct the direct fusion network rho."""
        return ZeroImageFeatureFusion(cfg)
