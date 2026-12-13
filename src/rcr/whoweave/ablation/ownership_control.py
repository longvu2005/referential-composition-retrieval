"""Shared evidence validation for no-learning ownership controls."""

from rcr.whoweave.evidence import load_evidence_artifact
from rcr.whoweave.evidence.condition_views import ownership_mode
from rcr.whoweave.rerank.evidence import RerankerEvidence


class OwnershipControlEvidence(RerankerEvidence):
    def load_views(self, ev):
        record = load_evidence_artifact(ev["condition_views_path"])
        if record.get("ownership_mode") != ownership_mode(self.cfg):
            raise ValueError(
                "ownership control needs its own views; "
                "run prepare-ablation before normalization/training"
            )
        return super().load_views(ev)
