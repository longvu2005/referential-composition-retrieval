"""Test relative person position in APSI token selection."""

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.model import SceneContext


class NoPositionScene(SceneContext):
    def __init__(self, cfg):
        super().__init__(cfg)
        for p in (self.a_E, self.a_D, self.a_e0):
            p.requires_grad_(False)

    def selection(self, ev, views, Zi, owner, rows):
        return lambda logit, local, frow, own, part: logit


class NoPosition(FairAblation):
    def make_scene(self, cfg):
        return NoPositionScene(cfg["apsi"])
