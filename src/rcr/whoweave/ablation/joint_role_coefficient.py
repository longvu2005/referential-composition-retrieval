"""H15: learn one scalar role coefficient jointly with the reranker."""

import torch
from torch import nn

from rcr.whoweave.rerank.model import IdentityBoundReranker


class JointRoleCoefficient(IdentityBoundReranker):
    role_fit_mode = "joint"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.role_coefficient = nn.Parameter(torch.zeros(1))
        self.register_buffer("role_sigma", torch.ones(2))

    def coefficient(self, swap):
        return self.role_coefficient

    def forward(self, ev, run, pick, stats, reassignment_seed=None, *, swap=False):
        score = super().forward(ev, run, pick, stats, reassignment_seed)
        role = self.role_components(ev, run, pick, self.role_sigma, reassignment_seed)
        return score + role * self.coefficient(swap)
