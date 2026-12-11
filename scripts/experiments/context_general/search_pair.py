"""Direct Full-AP calibration of the two-Subject readout on the TRAIN cohort.

For RELATIONAL and DUAL queries the context term of the locked score is replaced:

    S = S_D + 0.48 g + lambda * gate * tanh(c * (H_bound - median_q H_unbound) / sigma)

``source`` picks H: the locked A4 H (control: can recalibration alone improve the
baseline?) or the Subject-view head, either standardized per query ("z") or raw.
``gate`` is the frozen confidence g or 1. Coordinate ascent over (lambda, c)
maximizes the mean Full AP of the two-Subject TRAIN queries; album-wise
cross-fitting estimates it before DEV is read. With source a4, lambda 1.44, c 1
and the confidence gate the score is the locked baseline (change exactly 0).

Usage: python -m scripts.experiments.context_general.search_pair <name>
       [--views ARM] [--head HEAD]
"""

import argparse
import json

import numpy as np
import torch

from scripts.experiments.context_general.build_plan import RUN
from scripts.experiments.context_general.evaluate_all import pair_h
from scripts.experiments.context_general.heads import Evidence, load_head
from scripts.experiments.context_general.search_single import FOLDS, FastAP
from scripts.experiments.context_general.train_heads import load_bank
from scripts.experiments.context_optim.common import Cohort, paired_ci, per_query

COHORTS = ("train", "dev", "confirm", "extra")
STEPS = (0.5, 0.7, 1.4, 2.0)
VARIANTS = (
    ("a4", "raw", True),
    ("sgts", "z", True),
    ("sgts", "z", False),
    ("sgts", "raw", True),
    ("sgts", "raw", False),
)


class Data:
    def __init__(self, cohort, sources):
        out = cohort.output
        self.cohort, self.sources = cohort, sources
        recipe = out["score_config"]["recipe"]
        self.conf = out["confidence"].double()
        self.reference = out["base_scores"].double() + (
            recipe["identity_weight"] * self.conf
        )
        self.ap = FastAP(cohort)
        self.base = self.ap(out["final_scores"].double())
        gap = float(np.abs(self.base - per_query(cohort.measure())).max())
        assert gap < 1e-6, f"fast AP differs from the evaluator by {gap}"
        self.pair = np.isin(cohort.cases, ("RELATIONAL", "DUAL"))

    def delta(self, variant, lam, c):
        source, norm, gated = variant
        h = self.sources[(source, norm)]
        term = lam * self.cohort.readout(c * h).double()
        if gated:
            term = term * self.conf
        return self.ap(self.reference + term) - self.base


def objective(runs, variant, lam, c, mask):
    deltas = np.mean([d.delta(variant, lam, c) for d in runs], 0)
    return float(deltas[mask].mean())


def ascend(runs, variant, start, mask, sweeps=6):
    lam, c = start
    best = objective(runs, variant, lam, c, mask)
    for _ in range(sweeps):
        moved = False
        for axis in (0, 1):
            for step in STEPS:
                trial = (lam * step, c) if axis == 0 else (lam, c * step)
                score = objective(runs, variant, *trial, mask)
                if score > best + 1e-6:
                    best, (lam, c), moved = score, trial, True
        if not moved:
            break
    return round(lam, 4), round(c, 4)


def effect(runs, deltas):
    cohort = runs[0].cohort
    mean = np.mean(deltas, 0)
    rows = {}
    groups = {
        "pair": runs[0].pair,
        "RELATIONAL": cohort.cases == "RELATIONAL",
        "DUAL": cohort.cases == "DUAL",
        "all": np.ones(len(mean), bool),
    }
    for tag, use in groups.items():
        ci = paired_ci(mean[use], cohort.albums[use])
        rows[tag] = [round(100 * ci["mean"], 3)] + [
            round(100 * x, 3) for x in ci["ci95"]
        ]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--views", default="sgts-rel-bind")
    parser.add_argument("--head", default="rel-mixed")
    args = parser.parse_args()
    head = load_head(
        torch.load(RUN / f"heads/{args.head}.pt", weights_only=False)["head"]
    )
    views = torch.load(RUN / f"arms/{args.views}.pt", weights_only=False)
    evidence = Evidence(views["vectors"], load_bank())
    runs = {}
    for name in COHORTS:
        runs[name] = []
        for seed in (0, 21):
            cohort = Cohort(name, seed)
            sources = {
                ("a4", "raw"): cohort.a4,
                ("sgts", "z"): pair_h(cohort, evidence, head, "total"),
                ("sgts", "raw"): pair_h(cohort, evidence, head, "raw"),
            }
            runs[name].append(Data(cohort, sources))
    train = runs["train"]
    replay = max(float(np.abs(d.delta(VARIANTS[0], 1.44, 1.0)).max()) for d in train)
    print(f"A4 replay through this readout: max |change| {replay:.2e}", flush=True)
    albums = sorted(set(train[0].cohort.albums.tolist()))
    fold_of = {a: k % FOLDS for k, a in enumerate(albums)}
    fold = np.array([fold_of[a] for a in train[0].cohort.albums])
    pair = train[0].pair
    report = {"args": vars(args), "variants": {}}
    for variant in VARIANTS:
        start = (1.44, 1.0)
        if variant[1] == "raw" and variant[0] == "sgts":
            # Unit TRAIN spread of the raw head in sigma units.
            spread = torch.cat(
                [d.sources[("sgts", "raw")][d.cohort.context] for d in train]
            ).std()
            start = (1.44, round(train[0].cohort.sigma / float(spread), 4))
        crossfit = [np.zeros(len(fold)) for _ in train]
        for k in range(FOLDS):
            lam, c = ascend(train, variant, start, pair & (fold != k))
            for j, d in enumerate(train):
                crossfit[j][fold == k] = d.delta(variant, lam, c)[fold == k]
        lam, c = ascend(train, variant, start, pair)
        tag = f"{variant[0]}-{variant[1]}-{'gated' if variant[2] else 'ungated'}"
        row = {
            "start": start,
            "lambda": lam,
            "c": c,
            "train_crossfit": effect(train, crossfit),
            "locked_readout": {
                n: effect(pair_runs, [d.delta(variant, *start) for d in pair_runs])
                for n, pair_runs in runs.items()
            },
        }
        for n, pair_runs in runs.items():
            row[n] = effect(pair_runs, [d.delta(variant, lam, c) for d in pair_runs])
        report["variants"][tag] = row
        print(f"{tag}: start {start} -> lambda {lam} c {c}")
        for key in ("train_crossfit", *COHORTS):
            print(f"   {key:15s}", json.dumps(row[key]), flush=True)
        print(
            "   at start:",
            json.dumps({n: v["all"][0] for n, v in row["locked_readout"].items()}),
        )
        (RUN / f"{args.name}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
