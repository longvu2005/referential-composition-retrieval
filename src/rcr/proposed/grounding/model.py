"""Score reference detections and decode exclusive Subject member sets.

Two token-attention heads read geometry. Latent context subtracts a detached
per-Subject maximum before gating. MAP sets are nonempty when detections suffice;
otherwise each detection goes to its best Subject and empty Subjects are allowed.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

BINS = 6  # count prior: 1, 2, 3, 4, 5, 6+
GEOMETRY = 9 + 2 * BINS  # selector geometry (9) and one-hot ordinal from each side


def geometry_features(boxes, heads, valid, size):
    """Geometry of every detection of one image, normalized by the image size."""
    from rcr.common.geometry import relative_positions

    wh = size.float().repeat(2)
    geometry, ranks = relative_positions(boxes.float() / wh, heads.float() / wh, valid)
    ordinal = F.one_hot((ranks - 1).clamp(0, BINS - 1), BINS).flatten(1).float()
    return torch.cat((geometry, ordinal), 1)


class SetMembership(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        rank = cfg["match_rank"]
        self.kappa = nn.Parameter(
            torch.tensor(float(cfg["match_temperature"])), requires_grad=False
        )
        self.a = nn.Parameter(torch.tensor(14.4))
        self.c = nn.Parameter(torch.tensor(3.6))
        self.beta = nn.Parameter(torch.tensor(1.8))
        self.drop = nn.Dropout(cfg["dropout"])
        self.match_drop = nn.Dropout(cfg["match_dropout"])
        self.A = nn.Linear(768, rank, bias=False)
        self.B = nn.Linear(1536, rank, bias=False)
        self.C = nn.Linear(769, BINS)
        self.V = nn.Linear(768, 2)  # two attention heads over the description tokens
        self.G = nn.Linear(2 * 768, GEOMETRY, bias=False)
        nn.init.zeros_(self.G.weight)
        self.ctx_scale = nn.Parameter(torch.tensor(18.0))
        self.kernel = nn.Linear(5, 1)
        nn.init.zeros_(self.kernel.weight)
        nn.init.zeros_(self.kernel.bias)
        self.gate = nn.Linear(769, 1)
        self.gain = nn.Parameter(torch.tensor(0.0))  # starts without the context term

    def forward(self, text, tokens, tmask, body, head, geom, det):
        """Read text [B,S,768], tokens [B,S,T,768] and tmask [B,S,T].

        Person inputs: body/head [B,K,768], geom [B,K,G], det [B,K].
        Returns evidence s [B,S,K] and count log-prior [B,S,BINS].
        """
        cos = 0.8 * text @ body.transpose(1, 2) + 0.2 * text @ head.transpose(1, 2)
        s = self.a * text @ body.transpose(1, 2) + self.c * text @ head.transpose(1, 2)
        lifted = torch.cat((text, torch.ones_like(text[..., :1])), -1)
        visual = torch.cat((body, head), -1)
        language = F.normalize(self.A(self.match_drop(text)), dim=-1)
        vision = F.normalize(self.B(self.match_drop(visual)), dim=-1)
        s = s + self.kappa * language @ vision.transpose(1, 2)
        tokens = F.normalize(tokens, dim=-1)
        weight = (
            self.V(tokens).masked_fill(~tmask[..., None], -1e4).softmax(2)
        )  # [B,S,T,2]
        pooled = torch.einsum("bsth,bstd->bshd", weight, tokens).flatten(2)
        s = s + self.G(self.drop(pooled)) @ geom.transpose(1, 2)
        centre, size = geom[..., 0:2], geom[..., 2:4].clamp_min(1e-3)
        delta = (
            (centre[:, None, :, :] - centre[:, :, None, :]) / size[:, :, None, :]
        ).clamp(-5, 5)
        ratio = (
            (size[:, None, :, :].prod(-1) / size[:, :, None, :].prod(-1))
            .log()
            .clamp(-4, 4)
        )
        feats = torch.cat((delta, delta.abs(), ratio[..., None]), -1)
        K = geom.shape[1]
        allowed = (
            det[:, None, :]
            & det[:, :, None]
            & ~torch.eye(K, dtype=torch.bool, device=geom.device)[None]
        )
        log_pi = (
            self.kernel(feats).squeeze(-1).masked_fill(~allowed, -1e4).log_softmax(-1)
        )  # [B,K(j),K(j')]
        ctx = torch.logsumexp(
            log_pi[:, None] + (self.ctx_scale * cos)[:, :, None, :], -1
        )  # [B,S,K]
        has = allowed.any(-1)[:, None, :]
        ctx = torch.where(
            has,
            ctx - ctx.detach().masked_fill(~has, 0).amax(-1, keepdim=True),
            torch.zeros_like(ctx),
        )
        s = s + self.gain * torch.sigmoid(self.gate(lifted)) * ctx
        return s, F.log_softmax(self.C(lifted), -1)

    def logits(self, s, subj):
        """Exclusive logits over {background, Subjects} per detection [B, 1+S, K]."""
        out = torch.cat((self.beta.expand(s.shape[0], 1, s.shape[2]), s), 1)
        return out.masked_fill(
            ~torch.cat((torch.ones_like(subj[:, :1]), subj), 1)[..., None], -1e4
        )


def membership_loss(model, batch):
    """Combine membership CE, count prior and within-set contrast.

    Returns (loss, membership term).
    """
    text, tokens, tmask, body, head, geom, subj, det, target, count, gold = batch
    s, prior = model(text, tokens, tmask, body, head, geom, det)
    ce = F.cross_entropy(model.logits(s, subj), target, reduction="none")
    member = ((ce * det).sum(1) / det.sum(1).clamp_min(1)).mean()
    loss = member + F.nll_loss(prior[subj], count[subj])
    negative = s.masked_fill(gold | ~det[:, None, :], -1e4).logsumexp(-1, keepdim=True)
    has_negative = (~gold & det[:, None, :]).any(-1, keepdim=True)
    term = torch.where(
        gold & has_negative, -(s - torch.logaddexp(s, negative)), torch.zeros_like(s)
    )
    per_subject = term.sum(-1) / gold.sum(-1).clamp_min(1)
    valid = subj & gold.any(-1)
    return loss + (per_subject * valid).sum() / valid.sum().clamp_min(1), member


def decode(w: np.ndarray, prior: np.ndarray) -> list[list[int]]:
    """Exact MAP sets from w [S,K] = s - beta and prior [S,BINS].

    Solve one assignment per choice of count bins. The 6+ bin has six mandatory
    slots plus optional ones taken when w > 0.
    """
    S, K = w.shape
    if K == 0:
        return [[] for _ in range(S)]
    best, best_sets, big = -np.inf, None, 1e6
    for bins in np.ndindex(*([BINS] * S)):
        mandatory = [b + 1 for b in bins]
        if sum(mandatory) > K:
            continue
        rows, optional = [], []
        for k, b in enumerate(bins):
            extra = int((w[k] > 0).sum()) if b == BINS - 1 else 0
            for r in range(mandatory[k] + extra):
                rows.append(k)
                optional.append(r >= mandatory[k])
        cost = np.full((len(rows), K + sum(optional)), big)
        dummy = K
        for r, (k, opt) in enumerate(zip(rows, optional, strict=True)):
            cost[r, :K] = -w[k]
            if opt:
                cost[r, dummy] = 0.0
                dummy += 1
        r_idx, c_idx = linear_sum_assignment(cost)
        if cost[r_idx, c_idx].max() >= big:
            continue
        sets = [[] for _ in range(S)]
        for r, c in zip(r_idx, c_idx, strict=True):
            if c < K:
                sets[rows[r]].append(int(c))
        value = -cost[r_idx, c_idx].sum() + sum(prior[k, bins[k]] for k in range(S))
        if value > best:
            best, best_sets = value, sets
    if (
        best_sets is None
    ):  # fewer detections than Subjects: each detection joins its best Subject
        best_sets = [[] for _ in range(S)]
        for j in range(K):
            best_sets[int(w[:, j].argmax())].append(j)
    return [sorted(s) for s in best_sets]
