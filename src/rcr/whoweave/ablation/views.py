"""Condition-only controls. The scorer consumes the ordinary ViewTable interface."""

import torch

from rcr.whoweave.evidence.fitted import load_phase
from rcr.whoweave.reader.stage import cached_vectors
from rcr.whoweave.reader.views import read_views
from rcr.whoweave.rerank.evidence import RerankerEvidence

RECONSTRUCTION_ATOL = 1e-5


def check_reconstruction(sentence, roles, stored):
    delta = (roles[:, 0] - roles[:, 1]) / 2
    rebuilt = torch.stack((sentence + delta, sentence - delta), 1)
    torch.testing.assert_close(rebuilt, stored, atol=RECONSTRUCTION_ATOL, rtol=0)


class SharedViews:
    def __init__(self, reader):
        self.reader = reader

    @property
    def resources(self):
        return self.reader.resources

    def __call__(self, samples, cached):
        return cached[:, None].expand(-1, 2, -1)


def role_views(cfg, ev, table):
    from rcr.whoweave.reader.views import fitted_reader

    record = load_phase(cfg, "role-reader")["values"]
    reader = fitted_reader(cfg, ev, record, anchored=False)
    vectors = read_views(reader, ev, table.samples)
    check_reconstruction(cached_vectors(ev, table.samples), vectors, table.vectors)
    return table.replace(reader, vectors)


@torch.no_grad()
def condition_table(cfg, ev):
    table = ev.condition_views
    if cfg["ablation"] == "unanchored-roles":
        return role_views(cfg, ev, table)
    shared = SharedViews(table.reader)
    return table.replace(
        shared, shared(table.samples, cached_vectors(ev, table.samples))
    )


class ConditionEvidence(RerankerEvidence):
    def __init__(self, cfg, splits, device):
        super().__init__(cfg, splits, device)
        self.condition_views = condition_table(cfg, self)
