"""Test scene specificity using the next Top-K candidate's scene tokens."""

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.model import SceneContext


class ShuffledScene(SceneContext):
    def candidate_images(self, run, pick):
        return super().candidate_images(run, pick).roll(-1, 1)


class SceneShuffled(FairAblation):
    def make_scene(self, cfg):
        return ShuffledScene(cfg["apsi"])
