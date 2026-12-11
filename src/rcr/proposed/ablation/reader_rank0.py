"""Test the learned bilinear condition reader against frozen cosine evidence."""

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.model import CosineEvidence


class ReaderRank0(FairAblation):
    def make_pair(self, cfg):
        return CosineEvidence()
