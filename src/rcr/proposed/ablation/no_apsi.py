"""Test whether person-anchored scene evidence improves on crop-only G-core."""

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.evidence import Evidence
from rcr.proposed.rerank.model import CropContext


class CropEvidence(Evidence):
    def load_context(self, cfg, det_image):
        pass

    @classmethod
    def context_files(cls, cfg):
        return {}


class NoAPSI(FairAblation):
    evidence_class = CropEvidence

    def make_scene(self, cfg):
        return CropContext()
