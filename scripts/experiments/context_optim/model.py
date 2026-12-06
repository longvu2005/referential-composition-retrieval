"""Learned context correction: H_ctx = H_A4 + w . z(features), fit on TRAIN.

Features are standardized within each query's context support so that the
weights compare candidates of one query. Type gates come from public text
parsing only. The final score keeps the locked readout and weights:
S = S_base + 0.48 g + 1.44 g tanh((H_bound - median_q(H_unbound)) / sigma).
"""

from dataclasses import dataclass

import torch

TERMS = (
    # (feature, gate) ; gate None means every parsed query
    ("a4_body", None),
    ("a4_head", None),
    ("a4_delta", None),
    ("a4_margin", None),
    ("a4_horizontal", "horizontal"),
    ("a4_position", None),
    ("iou", "contact"),
    ("overlap_min", "contact"),
    ("neg_head_dist", "contact"),
    ("neg_dx", "contact"),
    ("log_height_ratio", "contact"),
    ("head_dy", "contact"),
    ("neg_head_dist", None),
    ("ref_scene", None),
    ("ref_body", None),
    ("witness_joint", "witness"),
    ("witness_location", "witness"),
    ("witness_semantic", "witness"),
    ("role_margin", "directed"),
    ("z_caption", None),
    ("z_identity", None),
    ("z_matched", None),
    ("coverage", None),
)


@dataclass
class Prepared:
    z: torch.Tensor  # [Q, M, 2, T] standardized gated terms
    mask: torch.Tensor  # [Q, M] context support
    off: torch.Tensor  # [Q, M] S_base + 0.48 g
    g: torch.Tensor
    a4: torch.Tensor  # [Q, M, 2]
    sigma: float
    weight: float


def standardize(x, mask, eps=1e-3):
    """Per query and feature, z-score over the support using bound-order stats."""
    m = mask[..., None].float()
    count = m.sum(1, keepdim=True).clamp_min(1)
    mean = (x[:, :, 0] * m).sum(1, keepdim=True) / count
    var = ((x[:, :, 0] - mean).square() * m).sum(1, keepdim=True) / count
    std = var.sqrt().clamp_min(eps)
    z = (x - mean[:, :, None]) / std[:, :, None]
    # Queries with fewer than three supported candidates carry no contrast.
    few = count.reshape(-1).lt(3)
    z[few] = 0
    return (z * mask[..., None, None]).clamp(-4, 4)


def prepare(cohort, features, terms=TERMS):
    index = {n: k for k, n in enumerate(features["names"])}
    tindex = {n: k for k, n in enumerate(features["type_names"])}
    mask = cohort.context & features["types"][:, tindex["parsed"], None]
    x = features["x"]
    columns = torch.stack([x[..., index[name]] for name, _ in terms], -1)
    z = standardize(columns, mask)
    for k, (_, gate) in enumerate(terms):
        if gate is not None:
            z[..., k] *= features["types"][:, tindex[gate], None, None].float()
    out = cohort.output
    zero = torch.zeros_like(out["h_bound"])
    off = cohort.rank(readout=zero)["final_scores"]
    recipe = out["score_config"]["recipe"]
    return Prepared(
        z, mask, off, out["confidence"], cohort.a4, cohort.sigma, recipe["context_weight"]
    )


def context_h(p, w):
    return p.a4 + p.z @ w


def readout(p, h):
    mean = h.mean(-1)
    values = torch.where(p.mask, mean, torch.full_like(mean, float("nan")))
    center = values.nanmedian(1).values.nan_to_num(0.0).detach()
    r = torch.tanh((h[..., 0] - center[:, None]) / p.sigma)
    return r * p.mask


def scores(p, w):
    return p.off + p.weight * p.g * readout(p, context_h(p, w))


@dataclass
class Pairs:
    pos: torch.Tensor  # [Q, P] positive indices
    pos_ok: torch.Tensor
    hard: torch.Tensor  # [Q, K] hardest baseline non-positives
    hard_ok: torch.Tensor
    use: torch.Tensor  # [Q] queries with a supported positive


def pairs(p, full, top_k=100):
    base = p.off + p.weight * p.g * readout(p, p.a4)
    use = (full & p.mask).any(1)
    pmax = max(int(full.sum(1).max()), 1)
    pos = torch.zeros(len(full), pmax, dtype=torch.long)
    pos_ok = torch.zeros(len(full), pmax, dtype=torch.bool)
    for i in range(len(full)):
        ids = full[i].nonzero().flatten()
        pos[i, : len(ids)], pos_ok[i, : len(ids)] = ids, True
    masked = torch.where(full, torch.full_like(base, -1e9), base)
    hard = masked.topk(top_k, dim=1).indices
    hard_ok = masked.gather(1, hard).gt(-1e8)
    return Pairs(pos, pos_ok, hard, hard_ok, use)


def pair_loss(p, w, q, tau=0.25):
    """Positives against the hardest non-positives of the baseline order."""
    s = scores(p, w)
    sp, sn = s.gather(1, q.pos), s.gather(1, q.hard)
    valid = q.pos_ok[:, :, None] & q.hard_ok[:, None, :] & q.use[:, None, None]
    loss = torch.nn.functional.softplus((sn[:, None, :] - sp[:, :, None]) / tau)
    per_query = (loss * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    return per_query[q.use].mean()


def fit(prepared, fulls, l2=0.1, steps=300, lr=0.05, init=None):
    t = prepared[0].z.shape[-1]
    w = torch.zeros(t) if init is None else init.clone()
    w.requires_grad_(True)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(steps):
        loss = sum(pair_loss(p, w, q) for p, q in zip(prepared, fulls, strict=True))
        loss = loss / len(prepared) + l2 * w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach()
