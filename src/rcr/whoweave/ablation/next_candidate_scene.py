"""Test scene specificity using the next Top-K candidate's scene tokens."""

from __future__ import annotations

from torch import Tensor
from torch.nn import Module

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import AdaptivePersonSceneInteraction


class NextCandidateSceneInteraction(AdaptivePersonSceneInteraction):
    def candidate_images(self, run: dict, pick: Tensor) -> Tensor:
        """Candidate gallery indices [B, K] for the selected queries."""
        return super().candidate_images(run, pick).roll(-1, 1)


class NextCandidateScene(SharedInitializationAblation):
    def make_scene_interaction(self, cfg: dict) -> Module:
        """Construct the APSI context component."""
        return NextCandidateSceneInteraction(cfg["apsi"])
