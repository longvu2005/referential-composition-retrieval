"""Calibrate the head's three evidence groups on the TRAIN cohort (grid, 3 scalars).

    H = a * sigma * z_q(appearance) + d * directed + u * undirected

Appearance is standardized within each query's support, so it adds bounded
evidence, while the saturating directed geometry keeps its learned units and can
dominate when the sentence states a directed relation. The grid is scored with
the locked readout on TRAIN; the selected triple is then scored on every cohort.

Usage: python -m scripts.experiments.context_general.calibrate <views> <head> <name>
"""

import itertools
import json
import sys

import numpy as np
import torch

from scripts.experiments.context_general.build_plan import RUN
from scripts.experiments.context_general.evaluate import Runs, line, pair_counts
from scripts.experiments.context_general.heads import Evidence, load_head
from scripts.experiments.context_general.train_heads import inputs, load_bank
from scripts.experiments.context_optim.common import per_query
from scripts.experiments.context_optim.model import standardize

GRID = {"a": (0.5, 1.0, 1.5), "d": (0.0, 1.0, 2.0, 4.0), "u": (0.0, 1.0)}


def main():
    views, head_name, name = sys.argv[1:4]
    saved = torch.load(RUN / f"heads/{head_name}.pt", weights_only=False)["head"]
    head = load_head(saved)
    vectors = torch.load(RUN / f"arms/{views}.pt", weights_only=False)["vectors"]
    evidence = Evidence(vectors, load_bank())
    runs = Runs()

    def parts(cohort, ints, geometry, text=2, first=3):
        x = inputs(evidence, ints, geometry, text, first)
        out = []
        with torch.no_grad():
            for order, sign in (("bound", 1.0), ("swapped", -1.0)):
                out.append(
                    head.parts(
                        x[order], x["role"], x["sentence"], sign * x["anti"], x["sym"]
                    )
                )
        return out

    cache, spread = {}, {}
    for cohorts in runs.cohorts.values():
        for cohort in cohorts:
            cands = runs.cands[cohort.key]
            bound, swapped = parts(cohort, cands["ints"], cands["geometry"])
            maps = [
                runs.scatter(cohort, b, s) for b, s in zip(bound, swapped, strict=True)
            ]
            raw = maps[0][..., 0].masked_fill(~cohort.context, float("nan"))
            std = torch.from_numpy(np.nanstd(raw.numpy(), axis=1))
            spread[cohort.key] = std.nan_to_num(1.0).clamp_min(1e-3)
            maps[0] = standardize(maps[0][..., None].contiguous(), cohort.context)[
                ..., 0
            ]
            cache[cohort.key] = maps

    def h_of(cohort, a, d, u):
        app, directed, undirected = cache[cohort.key]
        return a * cohort.sigma * app + d * directed + u * undirected

    def train_score(a, d, u):
        gains = []
        for cohort, base in zip(runs.cohorts["train"], runs.base["train"], strict=True):
            new = per_query(cohort.measure(cohort.rank(h_of(cohort, a, d, u))))
            gains.append(float((new - per_query(base)).mean()))
        return sum(gains) / len(gains)

    table = {}
    for a, d, u in itertools.product(*GRID.values()):
        table[(a, d, u)] = train_score(a, d, u)
        print(f"TRAIN a={a} d={d} u={u}: {100 * table[(a, d, u)]:+.3f}", flush=True)
    best = max(table, key=table.get)
    result = {
        "selected": dict(zip(GRID, best, strict=True)),
        "train_grid": {str(k): round(100 * v, 3) for k, v in table.items()},
    }
    rows = runs.effects(lambda c: h_of(c, *best), 1.0, raw=True)
    result["retrieval"] = rows
    print("selected", result["selected"])
    print(line(f"{name} calibrated", rows), flush=True)
    result["hard_pairs"] = runs.hard_pairs(lambda c: h_of(c, *best))
    print("   hard pairs", result["hard_pairs"], flush=True)
    result["pairs"] = {}
    for key, pairs in runs.pairs.items():
        if not len(pairs["ints"]):
            continue
        cohort = next(c for cs in runs.cohorts.values() for c in cs if c.key == key)
        pure = pairs["ints"][:, 8].bool()
        pos = parts(cohort, pairs["ints"], pairs["geometry"], 2, 4)[0]
        neg = parts(cohort, pairs["ints"], pairs["geometry"], 3, 4)[0]
        # H-only margin on one image, with the query's support spread for appearance.
        scale = best[0] * cohort.sigma / spread[key][pairs["ints"][:, 0]]
        margin = (
            scale * (pos[0] - neg[0])
            + best[1] * (pos[1] - neg[1])
            + best[2] * (pos[2] - neg[2])
        )
        checks = pair_counts(margin, pure)
        result["pairs"][key] = checks
        print(
            f"   pairs {key}: all {checks['all']['correct']}/{checks['all']['n']}"
            f" pure {checks['pure']['correct']}/{checks['pure']['n']}"
            f" rewrite {checks['rewrite']['correct']}/{checks['rewrite']['n']}",
            flush=True,
        )
    (RUN / f"heads/{name}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
