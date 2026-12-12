"""Test Subject-specific views against a shared whole-sentence view."""

from __future__ import annotations

from torch import Tensor

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.evidence import RerankerEvidence


class SentenceConditionEvidence(RerankerEvidence):
    def load_views(self, ev: dict) -> Tensor:
        """Load frozen Subject and sentence views [plans, 3, 768]."""
        return super().load_views(ev)[:, 2:3].expand(-1, 3, -1).contiguous()


class SentenceCondition(SharedInitializationAblation):
    reranker_evidence_class = SentenceConditionEvidence
