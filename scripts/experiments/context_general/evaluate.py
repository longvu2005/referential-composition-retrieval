"""Evaluate a general reasoner H as a replacement for the A4 H in the locked readout.

Scores come per cohort run as vectors aligned with ``plan/cands-{cohort}-{seed}.pt``
for the bound and the swapped crop order. H is standardized within each query's
context support (bound-order statistics, the same affine map for both orders) and
scaled by ``weight * sigma``. Verified caption pairs are scored H-only.
"""

import numpy as np
import torch

from scripts.experiments.context_general.build_plan import PLAN
from scripts.experiments.context_optim.common import Cohort, per_query, short, summary
from scripts.experiments.context_optim.model import standardize

COHORTS = ("train", "dev", "confirm", "extra")


class Runs:
    """Cohort runs with baseline metrics and candidate plans (loaded once)."""

    def __init__(self, names=COHORTS):
        self.names = names
        self.cohorts = {n: [Cohort(n, s) for s in (0, 21)] for n in names}
        self.base = {n: [c.measure() for c in cs] for n, cs in self.cohorts.items()}
        self.cands = {
            c.key: torch.load(PLAN / f"cands-{c.key}.pt", weights_only=True)
            for cs in self.cohorts.values()
            for c in cs
        }
        self.pairs = {
            c.key: torch.load(PLAN / f"pairs-{c.key}.pt", weights_only=True)
            for cs in self.cohorts.values()
            for c in cs
        }

    def scatter(self, cohort, bound, swapped):
        """[Q,M,2] raw scores on the planned candidates, zero elsewhere."""
        ints = self.cands[cohort.key]["ints"]
        h = torch.zeros((*cohort.output["base_scores"].shape, 2))
        h[ints[:, 0], ints[:, 1], 0] = bound.float()
        h[ints[:, 0], ints[:, 1], 1] = swapped.float()
        return h

    def readout_h(self, cohort, raw, weight):
        z = standardize(raw[..., None].contiguous(), cohort.context)[..., 0]
        return weight * cohort.sigma * z

    def effects(self, provider, weight, combine_a4=0.0, raw=False):
        """provider(cohort) -> raw [Q,M,2]; returns compact effects per cohort.

        ``raw`` uses ``weight * H`` directly (one global scale); otherwise H is
        standardized within each query's support and scaled by ``weight * sigma``.
        """
        rows = {}
        for name, cohorts in self.cohorts.items():
            metrics = []
            for cohort in cohorts:
                scores = provider(cohort)
                if raw:
                    h = weight * scores
                else:
                    h = self.readout_h(cohort, scores, weight)
                if combine_a4:
                    h = h + combine_a4 * cohort.a4
                metrics.append(cohort.measure(cohort.rank(h)))
            rows[name] = short(summary(cohorts, metrics, self.base[name]))
        return rows

    def no_context(self):
        """D with the context term removed (H = 0), relative to D+A4."""
        rows = {}
        for name, cohorts in self.cohorts.items():
            metrics = [
                c.measure(c.rank(torch.zeros((*c.output["base_scores"].shape, 2))))
                for c in cohorts
            ]
            rows[name] = short(summary(cohorts, metrics, self.base[name]))
        return rows

    def hard_pairs(self, provider):
        """Per-query accuracy on pairs a negative outranks under D+A4 (bound H)."""
        out = {}
        for name, cohorts in self.cohorts.items():
            for case in ("RELATIONAL", "DUAL"):
                values = []
                for cohort in cohorts:
                    h = provider(cohort)[..., 0]
                    scores = cohort.output["final_scores"]
                    for i in np.where(cohort.cases == case)[0]:
                        pos = cohort.full[i] & cohort.context[i]
                        neg = ~cohort.full[i] & cohort.context[i]
                        if not pos.any() or not neg.any():
                            continue
                        hard = scores[i, neg][None, :] > scores[i, pos][:, None]
                        if not hard.any():
                            continue
                        d = h[i, pos][:, None] - h[i, neg][None, :]
                        acc = (d > 0).float() + 0.5 * (d == 0).float()
                        values.append(float(acc[hard].mean()))
                out[f"{name}/{case}"] = (
                    round(float(np.mean(values)), 3) if values else None,
                    len(values),
                )
        return out


def pair_counts(margin, pure):
    def count(z):
        return {
            "correct": int((z > 1e-6).sum()),
            "wrong": int((z < -1e-6).sum()),
            "ties": int((z.abs() <= 1e-6).sum()),
            "n": len(z),
        }

    return {
        "all": count(margin),
        "pure": count(margin[pure]),
        "rewrite": count(margin[~pure]),
    }


def line(label, rows):
    parts = [
        f"{n}:F{e['full']:+.2f}/R{e['rel']:+.2f}/D{e['dual']:+.2f}"
        for n, e in rows.items()
    ]
    return f"{label:34s} | " + " ".join(parts)


def baseline_ap(cohort):
    return float(per_query(cohort.measure()).mean())
