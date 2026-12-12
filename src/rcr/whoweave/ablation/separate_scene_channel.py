"""Test an independent scene channel against the convex crop/scene mixture."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import Module

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import AdaptivePersonSceneInteraction

if TYPE_CHECKING:
    from rcr.whoweave.rerank.evidence import RerankerEvidence


class SeparateSceneContext(AdaptivePersonSceneInteraction):
    def mix(
        self,
        cos: Tensor,
        ctx: Tensor,
        lse: Tensor,
        covered: Tensor,
        ev: RerankerEvidence,
        text: Tensor,
        owner: Tensor,
        sub: Tensor,
    ) -> list[Tensor]:
        """Mix crop/scene evidence for the same candidate person [N, R]."""
        cos.append(torch.where(covered[:, None], ctx[:, sub.clamp(0, 1)], cos[0]))
        return cos


class SeparateSceneChannel(SharedInitializationAblation):
    def make_person_encoder(self, cfg: dict) -> Module:
        """Construct the person evidence network phi."""
        return nn.Sequential(
            nn.Linear(4, cfg["person_hidden_dim"]),
            nn.GELU(),
            nn.Linear(cfg["person_hidden_dim"], cfg["person_evidence_dim"]),
            nn.GELU(),
        )

    def make_scene_interaction(self, cfg: dict) -> Module:
        """Construct the APSI context component."""
        return SeparateSceneContext(cfg["apsi"])

    def make_normalization_context(self, cfg: dict) -> Module:
        """Construct the frozen context for TRAIN moment estimation."""
        return SeparateSceneContext(cfg["apsi"])
