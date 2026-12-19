"""L5a: remove the pair branch; retain APSI bias and the role term."""

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.model import Eq8Reranker


class WithoutPositionReader(SharedInitializationAblation):
    def __init__(self, cfg):
        super().__init__(cfg)
        del (
            self.pair_encoder,
            self.pair_output,
            self.log_temperature,
            self.absent_similarity,
        )

    forward = Eq8Reranker.forward
