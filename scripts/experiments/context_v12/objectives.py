"""Shared shortlist scoring and supervised TRAIN-only selection."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from rcr.proposed.ranking import normalize_fusion_scores

COVERAGE = 0.06
COARSE = 0.125
TEMPERATURE = 0.12
SCORE_MODES = ("linear", "tanh", "coverage_tanh", "log_conditional")


@dataclass(frozen=True)
class Recipe:
    mode: str
    gain: float
    center: float
    std: float

    def residual(self, h, coverage, reference_h=None):
        h = (h.float() - self.center) / self.std
        if self.mode == "linear":
            value = self.gain * h
        elif self.mode == "tanh":
            value = self.gain * h.tanh()
        elif self.mode == "coverage_tanh":
            value = self.gain * coverage.sqrt() * h.tanh()
        elif self.mode == "log_conditional":
            reliability = 0.8 * coverage
            value = (
                1.5
                * self.gain
                * (
                    torch.log1p(-reliability * (-2 * h).sigmoid())
                    - torch.log1p(-0.5 * reliability)
                )
            )
        elif self.mode == "anchored":
            if reference_h is None:
                raise ValueError("Anchored scoring requires the original context logit")
            frozen = (reference_h.float() - self.center) / self.std
            value = 0.16 * frozen.tanh() + self.gain * ((h - frozen) / 0.35).tanh()
        else:
            raise ValueError(f"Unknown score mode {self.mode}")
        return value.masked_fill(coverage <= 0, 0)

    def score(self, base, h, coverage, reference_h=None):
        """The same callable scores sampled training pairs and retrieval lists."""
        return base + self.residual(h, coverage, reference_h)

    @property
    def swing(self):
        """Largest possible change in a pair gap, used to focus the miner."""
        if self.mode == "linear":
            # Reference scale for comparing attainable margins across arms.
            return 4 * self.gain
        if self.mode == "log_conditional":
            return 2.414157 * self.gain
        if self.mode == "anchored":
            return 2 * (0.16 + self.gain)
        return 2 * self.gain


def base_score(
    binding,
    coverage,
    coarse,
    *,
    coverage_weight=COVERAGE,
    coarse_weight=COARSE,
    context=None,
    context_weight=0.0,
):
    """Use the complete finite coarse Top-M for both population statistics."""
    support = coarse.isfinite()
    raw = binding + coverage_weight * coverage
    if context_weight:
        raw = raw + context_weight * context
    return normalize_fusion_scores(raw, support) + coarse_weight * (
        normalize_fusion_scores(coarse, support)
    )


def install_base(rows):
    for row in rows:
        if "s0" not in row:
            row["s0"] = base_score(row["binding"], row["coverage"], row["coarse"])


def ap_gain(row, positives, negatives):
    """Exact AP swap weight at the frozen base ranks, including the full AP divisor."""
    rp = row["base_rank"][positives, None]
    rn = row["base_rank"][negatives][None]
    first, last = torch.minimum(rp, rn), torch.maximum(rp, rn)
    full = row["ranked_full"].float()
    rank = torch.arange(1, len(full) + 1)
    hits = full.cumsum(0)
    precision_terms = (full / rank).cumsum(0)
    between = precision_terms[last - 1] - precision_terms[first]
    gain = (
        (hits[first] + (rn < rp)) / (first + 1) - hits[last] / (last + 1) + between
    ) / row["positives"]
    return gain.clamp_min(0)


def _rand(pool, n, rng):
    return pool[torch.randperm(len(pool), generator=rng)[:n]]


def _rank(pool, priority, n):
    return pool[priority[pool].argsort(descending=True, stable=True)[:n]]


def select(row, running, recipe, mode, rng):
    """Preserve separate semantic and identity budgets with bounded exploration."""
    full, same = row["full"], row["same"]
    known = row["known"]
    eligible = known & row["s0"].isfinite() & (row["coverage"] > 0)
    positives = (eligible & full).nonzero().flatten()
    semantic = (eligible & same & ~full).nonzero().flatten()
    reject = (eligible & ~same).nonzero().flatten()
    p = _rand(positives, 3, rng)
    natural = row["natural"]
    if mode == "uniform":
        n = torch.cat((_rand(semantic, 9, rng), _rand(reject, 4, rng)))
        return p, n
    if mode == "static":
        return p, torch.cat((_rank(semantic, running, 9), _rank(reject, running, 4)))
    if mode != "targeted":
        raise ValueError(f"Unknown miner {mode}")

    negatives = torch.cat((semantic, reject))
    margin = running[negatives][None] - running[p, None]
    gap = row["s0"][negatives][None] - row["s0"][p, None]
    gain = ap_gain(row, p, negatives)
    # High-AP errors near enough to correct, plus close negatives that can overtake.
    attainable = torch.exp(-((gap.abs() - recipe.swing).clamp_min(0) / 0.35))
    value = gain.sqrt() * ((margin + TEMPERATURE) / TEMPERATURE).sigmoid()
    priority = torch.zeros_like(running)
    priority[negatives] = (value * attainable).amax(0)

    forced = _rank(semantic[natural[semantic]], priority, 3)
    other = semantic[~torch.isin(semantic, forced)]
    hard = _rank(other, priority, 7 - len(forced))
    diverse = _rand(other[~torch.isin(other, hard)], 2, rng)
    # Prioritize a missing-identity impostor with high predicted match coverage.
    partial = reject[row["partial_id"][reject] | (row["coverage"][reject] >= 0.8)]
    guard = _rank(partial, priority, 1)
    remaining = reject[~torch.isin(reject, guard)]
    hard_reject = _rank(remaining, priority, 3 - len(guard))
    diverse_reject = _rand(remaining[~torch.isin(remaining, hard_reject)], 1, rng)
    return p, torch.cat((forced, hard, diverse, guard, hard_reject, diverse_reject))


def loss_for_query(row, sampled, h, recipe, objective, running):
    """Backpropagate the exact deployed score at every selected candidate."""
    p, n = sampled
    choice = torch.cat((p, n))
    device = h.device
    coverage = row["coverage"][choice].to(device)
    anchor = row["anchor_h"][choice].to(device) if recipe.mode == "anchored" else None
    values = recipe.score(row["s0"][choice].to(device), h, coverage, anchor)
    positive, negative = values.split((len(p), len(n)))
    pair = F.softplus((negative[None] - positive[:, None]) / TEMPERATURE)
    if objective == "pair":
        return pair.mean()
    if objective == "lambda_ap":
        weight = ap_gain(row, p, n).to(device)
        weight = (weight / weight.max().clamp_min(1e-6) + 0.035).sqrt()
        return (pair * weight).sum() / weight.sum()
    if objective == "semantic_guard":
        same = row["same"][n].to(device)
        semantic = pair[:, same].sum() / (len(p) * same.sum()).clamp_min(1)
        base = row["s0"][choice].to(device)
        bp, bn = base.split((len(p), len(n)))
        prior = (bn[None] - bp[:, None]).clamp_min(0)
        deteriorated = (negative[None] - positive[:, None] - prior).clamp_min(0)
        guard = deteriorated[:, ~same].sum() / (len(p) * (~same).sum()).clamp_min(1)
        return semantic + 0.5 * guard / TEMPERATURE
    if objective != "smooth_ap":
        raise ValueError(f"Unknown objective {objective}")
    # Keep the rest of the scored train pool as detached rank anchors.
    full = row["full"].to(device)
    cached = running.to(device).index_copy(0, choice.to(device), values)
    admissible = (row["known"] & row["s0"].isfinite()).to(device)
    difference = (cached[None] - positive[:, None]) / TEMPERATURE
    eligible = admissible[None].expand(len(p), -1).clone()
    eligible.scatter_(1, p[:, None].to(device), False)
    soft_rank = difference.sigmoid().masked_fill(~eligible, 0)
    total = 1 + soft_rank.sum(-1)
    relevant = 1 + soft_rank[:, full].sum(-1)
    return (1 - (relevant / total).mean()) + 0.35 * pair.mean()
