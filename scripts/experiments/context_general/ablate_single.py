"""Ablation of the single-Subject reasoner with album-paired confidence intervals.

Every arm keeps its own TRAIN-calibrated readout scalars (search_single):
  final                 bound people on 768-px views; a candidate without a matched
                        person enters with the average evidence of its people
  no fallback           the same, candidates without a matched person get nothing
  fallback best person  unknown binding read on the best-matching person
  any person            supported candidates read on their best-matching person
  any person with fallback   the same plus the unknown-binding fallback, so it
                        differs from final only in which person is read
  scene only            the sentence against the whole image, no person crop
  crop cache evidence   bound people read from the frozen thumbnail crop cache
Reports the Full AP change against D+A4 and the paired difference final - arm,
per cohort and pooled over DEV, CONFIRM and VAL (disjoint queries, clusters from
the union of their albums). Also counts how often the bound people beat the other
people of the same image on Full Positives and on same-identity negatives.

Usage: python -m scripts.experiments.context_general.ablate_single
"""

import json

import numpy as np
import torch

from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_general.search_single import Data
from scripts.experiments.context_general.train_single import Evidence, load_bank
from scripts.experiments.context_optim.common import Cohort, paired_ci
from scripts.experiments.context_reasoner.diagnose import album_components

COHORTS = ("train", "dev", "confirm", "extra")
HELD = ("dev", "confirm", "extra")
ARMS = {
    "final": ("single-search-fallback-mean", "F", "bound", "mean"),
    "no fallback": ("single-search-bound", "A", "bound", None),
    "fallback best person": ("single-search-fallback-best", "F", "bound", "best"),
    "any person": ("single-search-any", "A", "any", None),
    "any person with fallback": ("single-search-any-fallback", "F", "any", "mean"),
    "scene only": ("single-search-scene", "A", "scene", None),
    "crop cache evidence": ("single-search-cache", "A", "cache", None),
}


def interval(values, clusters):
    ci = paired_ci(values, clusters)
    return [round(100 * ci["mean"], 3)] + [round(100 * x, 3) for x in ci["ci95"]]


def binding(run, params, wide):
    """Share of multi-person candidates whose bound people beat the others."""
    run.mode = "bound"
    hb, _, total, count = run.bound(params, wide)
    cohort = run.cohort
    full, same = cohort.full[run.q, run.m], cohort.same[run.q, run.m]
    wins = hb > total / count.clamp_min(1)
    rows = {}
    for case in ("INDIVIDUAL", "GROUP"):
        use = torch.tensor(cohort.cases == case)[run.q] & (count > 0)
        for tag, group in (("positive", full), ("same_id_negative", same & ~full)):
            pick = use & group
            rows[f"{case}/{tag}"] = [
                round(float(wins[pick].float().mean()), 4),
                int(pick.sum()),
            ]
    return rows


def main():
    texts = torch.load(PLAN / "single-text-vectors.pt", weights_only=False)["vectors"]
    evidence = Evidence(load_bank(), texts)
    runs = {
        n: [Data(Cohort(n, s), evidence, "bound") for s in (0, 21)] for n in COHORTS
    }
    deltas, report = {}, {"arms": {}, "binding": {}}
    for arm, (source, stage, mode, fallback) in ARMS.items():
        saved = json.loads((RUN / f"{source}.json").read_text())
        params = {"rho": 0.0, "a": 0.0, "b": 0.0, **saved["stages"][stage]["params"]}
        report["arms"][arm] = {"source": source, "stage": stage, "params": params}
        for name, pair in runs.items():
            for run in pair:
                run.mode, run.fallback = mode, fallback
            deltas[arm, name] = np.mean(
                [run.delta(params, saved["wide"], saved["spread"]) for run in pair], 0
            )
        if arm == "final":
            for name, pair in runs.items():
                report["binding"][name] = binding(pair[0], params, saved["wide"])
    samples = [s for n in HELD for s in runs[n][0].cohort.samples]
    pooled_clusters = album_components(samples)
    pooled_single = np.concatenate([runs[n][0].single for n in HELD])
    for arm in ARMS:
        row = report["arms"][arm]
        for name in COHORTS:
            cohort, single = runs[name][0].cohort, runs[name][0].single
            d, gap = deltas[arm, name], deltas["final", name] - deltas[arm, name]
            row[name] = {
                "all": interval(d, cohort.albums),
                "single": interval(d[single], cohort.albums[single]),
                "final_minus_arm_single": interval(gap[single], cohort.albums[single]),
            }
        d = np.concatenate([deltas[arm, n] for n in HELD])
        gap = np.concatenate([deltas["final", n] for n in HELD]) - d
        row["held_pooled"] = {
            "all": interval(d, pooled_clusters),
            "single": interval(d[pooled_single], pooled_clusters[pooled_single]),
            "final_minus_arm_single": interval(
                gap[pooled_single], pooled_clusters[pooled_single]
            ),
        }
        print(arm, json.dumps(row["params"]))
        for name in (*COHORTS, "held_pooled"):
            print(f"   {name:12s}", json.dumps(row[name]), flush=True)
    print("binding", json.dumps(report["binding"], indent=1))
    (RUN / "single-ablation.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
