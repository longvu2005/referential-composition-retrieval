"""Calibrate the single-Subject readout on the TRAIN cohort and select on DEV.

For INDIVIDUAL and GROUP queries the reasoner adds two bounded terms to the
frozen score of every supported candidate:

    lambda * tanh((H_bound - median_q H_unbound) / (k * s))      query contrast
  + beta   * tanh((H_bound - mean H_others)      / (k * s_c))    image contrast

``s`` and ``s_c`` are the TRAIN standard deviations of the two arguments, so one
scale factor ``k`` sets the saturation of both. The image contrast is zero when
the image shows nobody but the bound members. The grid is scored on TRAIN, DEV
picks among the TRAIN leaders, CONFIRM and VAL are diagnostics.

Usage: python -m scripts.experiments.context_general.calibrate_single <head> <name>
"""

import itertools
import json
import sys

import numpy as np
import torch

from rcr.proposed.ranking import rerank_topm
from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_general.train_single import Evidence, Single, load_bank
from scripts.experiments.context_optim.common import Cohort, per_query

COHORTS = ("train", "dev", "confirm", "extra")
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
LAMBDAS = (0.0, 0.18, 0.36, 0.72, 1.44)
BETAS = (0.0, 0.18, 0.36, 0.72)
LEADERS = 8


class Run:
    """Bound, unbound and image-contrast evidence of one cohort run."""

    def __init__(self, cohort, plan, evidence, head):
        self.cohort = cohort
        ints = plan["ints"]
        b, o, ov, s = evidence.read(ints, 2, 3, 4)
        with torch.no_grad():
            hb = head(b, s, plan["geometry"])
            ho = head(o)
        count = ov.float().sum(-1)
        others = (ho * ov).sum(-1) / count.clamp_min(1)
        unbound = (hb + (ho * ov).sum(-1)) / (1 + count)
        self.q, self.m = ints[:, 0], ints[:, 1]
        shape = cohort.output["base_scores"].shape
        unbound_map = torch.full(shape, float("nan"))
        unbound_map[self.q, self.m] = unbound
        center = unbound_map.nanmedian(1).values.nan_to_num(0)
        self.query = hb - center[self.q]
        self.image = torch.where(count > 0, hb - others, torch.zeros_like(hb))
        self.base = per_query(cohort.measure())
        self.single = np.isin(cohort.cases, ("INDIVIDUAL", "GROUP"))

    def delta(self, scale, lam, beta, spread):
        out = self.cohort.output
        value = lam * (self.query / (scale * spread[0])).tanh()
        value = value + beta * (self.image / (scale * spread[1])).tanh()
        scores = out["final_scores"].clone()
        scores[self.q, self.m] += value
        ranks = rerank_topm(out["coarse_rankings"], out["coarse_topm"], scores)
        return per_query(self.cohort.measure({**out, "rankings": ranks})) - self.base


def effect(runs, config, spread):
    """Mean percent-point Full AP change: all queries, INDIVIDUAL, GROUP."""
    deltas = np.mean([r.delta(*config, spread) for r in runs], 0)
    cases = runs[0].cohort.cases
    return [
        round(100 * float(deltas.mean()), 3),
        round(100 * float(deltas[cases == "INDIVIDUAL"].mean()), 3),
        round(100 * float(deltas[cases == "GROUP"].mean()), 3),
    ]


def main():
    head_name, name = sys.argv[1], sys.argv[2]
    state = torch.load(RUN / f"heads/{head_name}.pt", weights_only=False)["head"]
    head = Single(geometry="box.weight" in state)
    head.load_state_dict(state)
    head.eval()
    texts = torch.load(PLAN / "single-text-vectors.pt", weights_only=False)["vectors"]
    evidence = Evidence(load_bank(), texts)
    runs = {
        n: [
            Run(
                c,
                torch.load(PLAN / f"single-{c.key}.pt", weights_only=False),
                evidence,
                head,
            )
            for c in (Cohort(n, s) for s in (0, 21))
        ]
        for n in COHORTS
    }
    spread = (
        float(torch.cat([r.query for r in runs["train"]]).std()),
        float(torch.cat([r.image for r in runs["train"]]).std()),
    )
    sigma = runs["train"][0].cohort.sigma
    print(f"TRAIN spread: query {spread[0]:.4f} image {spread[1]:.4f};", end=" ")
    print(f"locked sigma {sigma:.4f} = scale {sigma / spread[0]:.3f}", flush=True)
    grid = [c for c in itertools.product(SCALES, LAMBDAS, BETAS) if c[1] or c[2]]
    report = {"head": head_name, "spread": spread, "grid": {}}
    rows = []
    for config in grid:
        train = effect(runs["train"], config, spread)
        rows.append((train[0], config, train))
        report["grid"][str(config)] = {"train": train}
        print("train", config, train, flush=True)
    rows.sort(key=lambda r: -r[0])
    leaders = []
    for _, config, train in rows[:LEADERS]:
        dev = effect(runs["dev"], config, spread)
        report["grid"][str(config)]["dev"] = dev
        leaders.append((dev[0], config))
        print("leader", config, "train", train, "dev", dev, flush=True)
    best = max(leaders)[1]
    report["selected"] = {"config": list(best)}
    for cohort in COHORTS:
        report["selected"][cohort] = effect(runs[cohort], best, spread)
    print("selected (scale, lambda, beta)", best, json.dumps(report["selected"]))
    (RUN / f"{name}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
