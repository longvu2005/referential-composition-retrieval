"""Test relative person position in APSI token selection."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from torch import Tensor
from torch.nn import Module

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import AdaptivePersonSceneInteraction

if TYPE_CHECKING:
    from rcr.whoweave.rerank.evidence import RerankerEvidence


class PositionFreeSceneInteraction(AdaptivePersonSceneInteraction):
    def __init__(self, cfg):
        super().__init__(cfg)
        for p in (
            self.position_bucket_factors,
            self.position_text_projection,
            self.position_bias,
        ):
            p.requires_grad_(False)

    def selection(
        self,
        ev: RerankerEvidence,
        views: Tensor,
        Zi: Tensor,
        owner: Tensor,
        rows: Tensor,
    ) -> Callable[..., Tensor]:
        """Construct the APSI token-position logit adjustment."""
        return lambda logit, local, frow, own, part: logit


class WithoutPositionLogits(SharedInitializationAblation):
    def make_scene_interaction(self, cfg: dict) -> Module:
        """Construct the APSI context component."""
        return PositionFreeSceneInteraction(cfg["apsi"])
