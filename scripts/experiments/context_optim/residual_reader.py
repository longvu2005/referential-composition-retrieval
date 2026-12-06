"""Residual relation reader: learn evidence complementary to the caption score.

TRAIN-large candidates get a fixed offset kappa * z(full-image caption cosine)
standing in for S_base; a linear reader over difference and clause features is
fit with a listwise loss on top. Selection uses the AP gain over the offset.
"""

import numpy as np
import torch

from rcr.evaluation.metrics import average_precision
from scripts.experiments.context_optim.reader768 import FEATURES, Reader

RESIDUAL = (
    "union_minus_full", "upper_minus_full", "wide_minus_full",
    "tight_clause", "pwide_clause", "pupper_clause",
    "pwide_minus_tight", "pupper_minus_tight",
)
COLUMNS = [FEATURES.index(f) for f in RESIDUAL]
OFFSET = FEATURES.index("full_cap")


def zscore(x):
    return (x - x.mean(0, keepdim=True)) / x.std(0, keepdim=True).clamp_min(1e-3) if len(x) > 2 else x * 0


@torch.no_grad()
def precompute(groups):
    zero = Reader(adapt=False)
    out = []
    for g in groups:
        f = zero.features(g["pair"], g["person"], g["full"], g["caption"], g["clauses"])[:, 0]
        out.append({"x": zscore(f[:, COLUMNS]), "offset": zscore(f[:, OFFSET]), "labels": g["labels"], "album": g["album"]})
    return out


def fit(items, kappa, l2=1e-2, steps=300, lr=0.05):
    w = torch.zeros(len(RESIDUAL), requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(steps):
        loss = 0.0
        for it in items:
            s = kappa * it["offset"] + it["x"] @ w
            loss = loss - s.log_softmax(0)[it["labels"]].mean()
        loss = loss / len(items) + l2 * w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach()


def gain(items, kappa, w):
    rows = []
    for it in items:
        pos = set(it["labels"].nonzero().flatten().tolist())
        base = kappa * it["offset"]
        a = average_precision(base.argsort(descending=True).tolist(), pos)
        b = average_precision((base + it["x"] @ w).argsort(descending=True).tolist(), pos)
        rows.append((a, b))
    rows = np.array(rows)
    return float(rows[:, 0].mean()), float(rows[:, 1].mean())
