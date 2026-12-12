"""APSI ablation: replace person-anchored scene evidence with crop-only context."""

from __future__ import annotations

from torch import Tensor
from torch.nn import Module

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.evidence import RerankerEvidence
from rcr.whoweave.rerank.model import CropConditionContext


class CropRerankerEvidence(RerankerEvidence):
    def load_context(self, cfg: dict, det_image: Tensor) -> None:
        """Load the frozen context required by this model replacement."""
        pass

    @classmethod
    def context_files(cls, cfg: dict) -> dict[str, str]:
        """Frozen context files included in this ablation checkpoint fingerprint."""
        return {}


class WithoutApsi(SharedInitializationAblation):
    reranker_evidence_class = CropRerankerEvidence

    def make_scene_interaction(self, cfg: dict) -> Module:
        """Construct the APSI context component."""
        return CropConditionContext()
