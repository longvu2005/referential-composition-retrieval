"""Fit non-negative signal weights on TRAIN with the locked readout and pairwise loss."""

import torch

from scripts.experiments.context_optim.model import Pairs, pairs  # noqa: F401

SIGNALS = (
    "union_minus_scene",
    "witness_semantic@witness",
    "neg_dx@contact",
    "pose",
    "upper_minus_body",
    "wide_minus_body",
    "depth",
    "witness_wide",
)


class Prepared:
    def __init__(self, cohort, pool, cap=0.0):
        self.base = pool["appearance"] + pool["horizontal"].clamp_max(cap) + pool["position"]
        sig = []
        for name in SIGNALS:
            v = pool[name]
            sig.append(v if name == "pose" else cohort.sigma * v)
        self.x = torch.stack(sig, -1)  # [Q, M, 2, S]
        self.mask = cohort.context
        out = cohort.output
        self.off = cohort.rank(readout=torch.zeros_like(out["h_bound"]))["final_scores"]
        self.g = out["confidence"]
        self.a4 = cohort.a4
        self.sigma = cohort.sigma
        self.weight = out["score_config"]["recipe"]["context_weight"]


def readout(p, h):
    mean = h.mean(-1)
    values = torch.where(p.mask, mean, torch.full_like(mean, float("nan")))
    center = values.nanmedian(1).values.nan_to_num(0.0).detach()
    return torch.tanh((h[..., 0] - center[:, None]) / p.sigma) * p.mask


def scores(p, w):
    h = p.base + p.x @ w
    return p.off + p.weight * p.g * readout(p, h)


def loss(p, w, q, tau=0.25):
    s = scores(p, w)
    sp, sn = s.gather(1, q.pos), s.gather(1, q.hard)
    valid = q.pos_ok[:, :, None] & q.hard_ok[:, None, :] & q.use[:, None, None]
    term = torch.nn.functional.softplus((sn[:, None, :] - sp[:, :, None]) / tau)
    per = (term * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    return per[q.use].mean()


def fit(prepared, pair_sets, prior, l2=1.0, steps=150, lr=0.05):
    """w = softplus(theta); L2 pulls w toward the hand prior."""
    prior = torch.tensor(prior, dtype=torch.float32)
    theta = torch.log(torch.expm1(prior.clamp_min(1e-3))).clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    for _ in range(steps):
        w = torch.nn.functional.softplus(theta)
        value = sum(loss(p, w, q) for p, q in zip(prepared, pair_sets, strict=True)) / len(prepared)
        value = value + l2 * (w - prior).square().sum()
        opt.zero_grad()
        value.backward()
        opt.step()
    return torch.nn.functional.softplus(theta).detach()
