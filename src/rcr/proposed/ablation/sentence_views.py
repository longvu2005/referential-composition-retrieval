"""Test Subject-specific views against a shared whole-sentence view."""

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.evidence import Evidence


class SentenceEvidence(Evidence):
    def load_views(self, ev):
        return super().load_views(ev)[:, 2:3].expand(-1, 3, -1).contiguous()


class SentenceViews(FairAblation):
    evidence_class = SentenceEvidence
