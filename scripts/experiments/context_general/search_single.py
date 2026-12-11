"""Direct Full-AP search of the single-Subject readout on the TRAIN cohort.

For INDIVIDUAL and GROUP queries every supported candidate receives

    S = S_frozen + lambda * tanh((H_bound - median_q H_unbound) / (k * s))
                 + beta * tanh(gamma * (C - median_q C) / (k * s))
    H(person) = wide + tight * c_tight + upper * c_upper + scene * c_scene

``C = H_bound - mean H_others`` is the within-image contrast of the bound people
against the other people; it is centred on the query median over multi-person
candidates and is zero on images that show only the bound people. ``s`` is the
TRAIN spread of the first argument for the canonical-TRAIN head.

Stages add parameters: A (lambda, k), B (+ tight, upper, scene), C (+ beta,
gamma). Coordinate ascent maximizes the mean Full AP of the single-Subject TRAIN
queries; album-wise cross-fitting estimates each stage before DEV is read.
``--evidence`` runs the controls: ``scene`` (sentence against the whole image,
no person crop), ``any`` (the best-matching person instead of the bound one) and
``cache`` (bound people read from the frozen crop cache instead of 768-px views).

``--fallback best|mean`` adds stage F for candidates without a matched person.
Their binding is unknown, so H is imputed from the crop-cache cosine of the best
(or the average) person of the image through the TRAIN line that maps the cache
cosine of bound people onto H_bound, and enters the same readout scaled by rho.

Usage: python -m scripts.experiments.context_general.search_single <name>
       [--evidence bound|scene|any|cache] [--fallback best|mean] [--init HEAD]
"""

import argparse
import json

import numpy as np
import torch

from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_general.train_single import Evidence, load_bank
from scripts.experiments.context_optim.common import Cohort, paired_ci, per_query

COHORTS = ("train", "dev", "confirm", "extra")
FOLDS = 5
STAGES = {
    "A": ("lam", "k"),
    "B": ("lam", "k", "tight", "upper", "scene"),
    "C": ("lam", "k", "tight", "upper", "scene", "beta", "gamma"),
    "F": ("lam", "k", "rho"),
}
MULTIPLY = {"lam": (0.5, 0.7, 1.4, 2.0), "k": (0.5, 0.7, 1.4, 2.0), "gamma": (0.5, 2.0)}
ADD = {
    "tight": (-0.3, -0.1, 0.1, 0.3),
    "upper": (-0.3, -0.1, 0.1, 0.3),
    "scene": (-0.3, -0.1, 0.1, 0.3),
    "beta": (-0.4, -0.2, -0.1, 0.1, 0.2, 0.4),
    "rho": (-0.5, -0.25, 0.25, 0.5),
}


class FastAP:
    """Full AP of a top-M rerank; equals the benchmark evaluator on the baseline."""

    def __init__(self, cohort):
        out = cohort.output
        self.full = cohort.full
        top = out["coarse_topm"].shape[1]
        tail = out["coarse_rankings"][:, top:].tolist()
        positives = cohort.labels[0]
        self.total = torch.tensor([len(p) for p in positives]).double()
        self.const = torch.zeros(len(positives), dtype=torch.double)
        inside = self.full.sum(1).tolist()
        for i, wanted in enumerate(positives):
            if len(wanted) > inside[i]:
                found = [r for r, g in enumerate(tail[i]) if g in wanted]
                self.const[i] = sum(
                    (inside[i] + j + 1) / (top + r + 1) for j, r in enumerate(found)
                )
        self.ranks = torch.arange(1, top + 1).double()

    def __call__(self, scores):
        order = scores.argsort(dim=1, descending=True, stable=True)
        y = self.full.gather(1, order).double()
        hits = (y.cumsum(1) / self.ranks * y).sum(1)
        return ((hits + self.const) / self.total.clamp_min(1)).numpy()


class Data:
    def __init__(self, cohort, evidence, mode, fallback=None):
        plan = torch.load(PLAN / f"single-{cohort.key}.pt", weights_only=False)
        ints = plan["ints"]
        self.b, self.o, self.ov, _ = evidence.read(ints, 2, 3, 4)
        self.q, self.m = ints[:, 0], ints[:, 1]
        self.cohort, self.mode = cohort, mode
        self.scores = cohort.output["final_scores"].double()
        self.ap = FastAP(cohort)
        self.base = self.ap(self.scores)
        reference = per_query(cohort.measure())
        gap = float(np.abs(self.base - reference).max())
        assert gap < 1e-6, f"fast AP differs from the evaluator by {gap}"
        self.single = np.isin(cohort.cases, ("INDIVIDUAL", "GROUP"))
        self.count = self.ov.float().sum(-1)
        self.some = self.count > 0
        # Frozen crop-cache evidence: every person of every shortlist candidate.
        cache = torch.load(PLAN / f"cache-people-{cohort.key}.pt", weights_only=False)
        rows, cos = cache["ints"], cache["cosines"]
        grid = torch.zeros(*self.scores.shape, 3)
        grid[rows[:, 0], rows[:, 1], 0] = cos[:, 0]
        grid[rows[:, 0], rows[:, 1], 1] = cos[:, 3]
        grid[rows[:, 0], rows[:, 1], 2] = (rows[:, 3] - rows[:, 4]).float()
        self.cache_bound, self.cache_others, self.cache_rest = grid[self.q, self.m].T
        free = ~rows[:, 2].bool()
        self.fq, self.fm = rows[free, 0], rows[free, 1]
        self.fallback = fallback
        self.fstats = {"best": cos[free, 1], "mean": cos[free, 2]}

    def center(self, values, rows=None):
        """Per-query median of ``values`` over the supported candidates."""
        grid = torch.full(self.scores.shape, float("nan"))
        if rows is None:
            grid[self.q, self.m] = values
        else:
            grid[self.q[rows], self.m[rows]] = values[rows]
        return grid.nanmedian(1).values.nan_to_num(0)

    def bound(self, p, wide):
        """H_bound, H_unbound and the summed counterfactual H of supported rows."""
        if self.mode == "cache":
            hb, rest = wide * self.cache_bound, self.cache_rest
            total = wide * self.cache_others * rest
            return hb, (hb + total) / (1 + rest), total, rest
        w = wide * torch.tensor([p["tight"], 1.0, p["upper"], p["scene"]])
        if self.mode == "scene":
            w = wide * torch.tensor([0.0, 0.0, 0.0, 1.0])
        hb, ho = self.b @ w, self.o @ w
        total = (ho * self.ov).sum(-1)
        unbound = (hb + total) / (1 + self.count)
        if self.mode == "any":
            hb = torch.maximum(hb, ho.masked_fill(~self.ov, -1e4).amax(-1))
        return hb, unbound, total, self.count

    def values(self, p, wide, spread):
        """Readout of the supported rows and of the rows without a matched person."""
        hb, unbound, total, count = self.bound(p, wide)
        tau = p["k"] * spread
        center = self.center(unbound)
        value = p["lam"] * torch.tanh((hb - center[self.q]) / tau)
        if p["beta"]:
            some = count > 0
            contrast = hb - total / count.clamp_min(1)
            contrast = contrast - self.center(contrast, some)[self.q]
            term = torch.tanh(p["gamma"] * contrast / tau)
            value = value + p["beta"] * torch.where(some, term, 0.0)
        if not p.get("rho"):
            return value, None
        # Unknown binding: evidence imputed from the people of the image.
        imputed = p["a"] + p["b"] * self.fstats[self.fallback]
        free = p["rho"] * p["lam"] * torch.tanh((imputed - center[self.fq]) / tau)
        return value, free

    def value(self, p, wide, spread):
        return self.values(p, wide, spread)[0]

    def delta(self, p, wide, spread):
        scores = self.scores.clone()
        value, free = self.values(p, wide, spread)
        scores[self.q, self.m] += value.double()
        if free is not None:
            scores[self.fq, self.fm] += free.double()
        return self.ap(scores) - self.base


def objective(runs, p, wide, spread, mask):
    deltas = np.mean([d.delta(p, wide, spread) for d in runs], 0)
    return float(deltas[mask].mean())


def ascend(runs, start, names, wide, spread, mask, sweeps=6):
    p = dict(start)
    best = objective(runs, p, wide, spread, mask)
    for _ in range(sweeps):
        moved = False
        for name in names:
            options = [p[name] * f for f in MULTIPLY.get(name, ())]
            options += [p[name] + s for s in ADD.get(name, ())]
            for option in options:
                if name == "rho" and option < 0:
                    continue
                trial = {**p, name: option}
                score = objective(runs, trial, wide, spread, mask)
                if score > best + 1e-6:
                    best, p, moved = score, trial, True
        if not moved:
            break
    return {k: round(float(v), 4) for k, v in p.items()}


def effect(runs, deltas):
    cohort = runs[0].cohort
    mean = np.mean(deltas, 0)
    rows = {}
    groups = {
        "single": runs[0].single,
        "INDIVIDUAL": cohort.cases == "INDIVIDUAL",
        "GROUP": cohort.cases == "GROUP",
        "all": np.ones(len(mean), bool),
    }
    for tag, use in groups.items():
        if use.any():
            ci = paired_ci(mean[use], cohort.albums[use])
            rows[tag] = [round(100 * ci["mean"], 3)] + [
                round(100 * x, 3) for x in ci["ci95"]
            ]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument(
        "--evidence", default="bound", choices=("bound", "scene", "any", "cache")
    )
    parser.add_argument("--fallback", choices=("best", "mean"))
    parser.add_argument("--init", default="single-nogeo")
    args = parser.parse_args()
    state = torch.load(RUN / f"heads/{args.init}.pt", weights_only=False)["head"]
    texts = torch.load(PLAN / "single-text-vectors.pt", weights_only=False)["vectors"]
    evidence = Evidence(load_bank(), texts)
    runs = {
        n: [Data(Cohort(n, s), evidence, args.evidence, args.fallback) for s in (0, 21)]
        for n in COHORTS
    }
    print("fast AP matches the evaluator on all baselines", flush=True)
    train = runs["train"]
    raw = (state["weights"] * state["scale"]).detach()
    wide = float(raw[1])
    start = {
        "lam": 1.44,
        "k": 2.0,
        "tight": float(raw[0]) / wide,
        "upper": float(raw[2]) / wide,
        "scene": float(raw[3]) / wide,
        "beta": 0.0,
        "gamma": 1.0,
        "rho": 0.0,
        "a": 0.0,
        "b": 0.0,
    }
    if args.evidence == "scene":
        wide = float(raw[3])
    if args.evidence == "cache":
        wide = 100.0
    probe = {**start, "lam": 1.0, "k": 1e6}
    spread = 1e6 * float(torch.cat([d.value(probe, wide, 1.0) for d in train]).std())
    # Map the crop-cache cosine of the bound people onto H_bound (TRAIN, supported).
    x = torch.cat([d.cache_bound for d in train])
    y = torch.cat([d.bound(start, wide)[0] for d in train])
    slope = float(
        ((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum()
    )
    start["a"], start["b"] = float(y.mean()) - slope * float(x.mean()), slope
    corr = float(torch.corrcoef(torch.stack((x, y)))[0, 1])
    print(
        f"TRAIN spread {spread:.4f}; cache-to-H correlation {corr:.3f}; start {start}"
    )
    report = {"args": vars(args), "spread": spread, "wide": wide, "stages": {}}
    albums = sorted(set(train[0].cohort.albums.tolist()))
    fold_of = {a: k % FOLDS for k, a in enumerate(albums)}
    fold = np.array([fold_of[a] for a in train[0].cohort.albums])
    single = train[0].single
    stages = ("A",) if args.evidence in ("scene", "cache") else ("A", "B", "C")
    if args.fallback:
        stages = ("A", "F")
    for stage in stages:
        names = STAGES[stage]
        begin = dict(start)
        if stage == "C":
            begin["beta"] = 0.2
        if stage == "F":
            begin["rho"] = 0.5
        crossfit = [np.zeros(len(fold)) for _ in train]
        for k in range(FOLDS):
            p = ascend(train, begin, names, wide, spread, single & (fold != k))
            for j, d in enumerate(train):
                crossfit[j][fold == k] = d.delta(p, wide, spread)[fold == k]
        p = ascend(train, begin, names, wide, spread, single)
        row = {"params": p, "train_crossfit": effect(train, crossfit)}
        for name, pair in runs.items():
            row[name] = effect(pair, [d.delta(p, wide, spread) for d in pair])
        report["stages"][stage] = row
        print(f"stage {stage}: {p}")
        for key in ("train_crossfit", *COHORTS):
            print(f"   {key:15s}", json.dumps(row[key]), flush=True)
        (RUN / f"{args.name}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
