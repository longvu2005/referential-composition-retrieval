"""Locked baseline (D+A4+Single cache) runs and a fast, verified evaluator.

A ``Run`` holds one D seed of the frozen integrated pipeline on one cohort:
Top-500, assignment, frozen scores, the Single readings and the label sets.
``Run.metrics(scores)`` re-ranks the Top-500 with new scores and returns
per-query Full AP, Same-ID AP, Full R@1 and ID-R@1; the constructor checks all
four against the repository evaluator on the locked baseline.

``val_runs`` is canonical VAL (1,799 queries, 5,684 images). ``pilot_runs``
rebuilds the same baseline on a pilot cohort from the local production crop
cache; TRAIN 480 is the calibration cohort and DEV 128 checks the rebuild
against the archived research-base readings.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import torch

from rcr.common.data import load_rcr_data, split_samples
from rcr.common.detection import DetectionCache
from rcr.proposed.ranking import rerank_topm
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    measure,
    paired_ci,
)
from scripts.experiments.research_base.single import (
    NativeReadings,
    read_shortlist,
    single_delta,
)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/rcr-sigir-20261208"
BASE = ROOT / "runs/rcr-research-base-20261208"
BASELINE = ROOT / "runs/rcr-acrr-20261207/continuation/baseline"
GENERAL = ROOT / "runs/rcr-context-general-20261207"
SEEDS = (0, 21)
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")
KEYS = ("full_ap", "same_id_ap", "full_r1", "id_r1")
TARGETS = {
    "full_map": (60.896, 65.0),
    "macro_full_map": (56.434, 63.0),
    "INDIVIDUAL": (63.322, 66.5),
    "GROUP": (54.235, 60.0),
    "DUAL": (51.530, 61.0),
    "RELATIONAL": (56.647, 65.0),
    "same_id_ap": (73.775, 78.0),
    "full_r1": (56.392, 60.0),
    "id_r1": (78.210, 79.794),
}


@cache
def val_data():
    return load_rcr_data(ROOT / "dataset/data/final")


@cache
def single_recipe():
    return json.loads((BASE / "recipe-lock.json").read_text())["single"]


@cache
def canonical_detections():
    return DetectionCache(ROOT / "cache/detections")


@cache
def scene_global():
    saved = torch.load(OUT / "crops/scene-global.pt", weights_only=True)
    return saved["global"], saved["available"]


def masked_ap(order_keep, order_hit, tail_keep, tail_hit, total):
    """AP over a ranking restricted to ``keep`` items, with ``hit`` relevant.

    ``order_*`` [Q,M] follow the re-ranked Top-M, ``tail_*`` [Q,T] the fixed
    coarse tail. ``total`` [Q] is the number of relevant gallery items.
    """
    keep = torch.cat((order_keep, tail_keep), 1).double()
    hit = torch.cat((order_hit, tail_hit), 1).double() * keep
    rank = keep.cumsum(1).clamp_min(1)
    precision = (hit.cumsum(1) / rank * hit).sum(1)
    return (precision / total.clamp_min(1)).numpy()


class Run:
    def __init__(self, name, seed, data, output, samples, readings, verify=True):
        self.name, self.seed, self.data = name, seed, data
        self.output = out = output
        self.samples = samples
        self.cases = np.array([s["case_type"] for s in samples])
        self.albums = album_components(samples)
        full, same = self.labels = label_sets(data, out, samples)
        top = out["coarse_topm"]
        size = len(out["gallery_ids"])
        self.full_all = torch.zeros(len(full), size, dtype=torch.bool)
        self.same_all = torch.zeros(len(full), size, dtype=torch.bool)
        for i, (f, s) in enumerate(zip(full, same, strict=True)):
            self.full_all[i, list(f)] = True
            self.same_all[i, list(s)] = True
        self.full = self.full_all.gather(1, top)
        self.same = self.same_all.gather(1, top)
        tail = out["coarse_rankings"][:, top.shape[1] :]
        self.tail_full = self.full_all.gather(1, tail)
        self.tail_same = self.same_all.gather(1, tail)
        self.total = torch.tensor([len(f) for f in full]).double()
        self.ones_top = torch.ones_like(self.full)
        self.ones_tail = torch.ones_like(self.tail_full)
        self.readings = readings
        self.d_a4 = out["final_scores"]
        self.single = single_delta(readings, single_recipe())
        self.research_base = self.d_a4 + self.single
        if verify:
            self._verify()

    def metrics(self, scores):
        """Per-query metric arrays for a re-rank of the Top-500 by ``scores``."""
        order = scores.argsort(dim=1, descending=True, stable=True)
        full, same = self.full.gather(1, order), self.same.gather(1, order)
        return {
            "full_ap": masked_ap(
                self.ones_top, full, self.ones_tail, self.tail_full, self.total
            ),
            "same_id_ap": masked_ap(
                same, full, self.tail_same, self.tail_full, self.total
            ),
            "full_r1": full[:, 0].double().numpy(),
            "id_r1": same[:, 0].double().numpy(),
        }

    def _verify(self):
        out = self.output
        order = rerank_topm(
            out["coarse_rankings"], out["coarse_topm"], self.research_base
        )
        reference = measure(
            self.data, self.samples, {**out, "rankings": order}, self.labels
        )
        fast = self.metrics(self.research_base)
        for key in KEYS:
            expected = np.array([row[key] for row in reference["per_query"]])
            gap = float(np.abs(fast[key] - expected.astype(float)).max())
            if gap > 1e-9:
                raise ValueError(f"fast {key} differs from the evaluator by {gap}")


def val_runs(verify=True):
    data = val_data()
    labels = {s["sample_id"]: s for s in split_samples(data, "val")}
    runs = []
    for seed in SEEDS:
        saved = torch.load(
            BASELINE / f"val-{seed}.pt", map_location="cpu", weights_only=True
        )
        out = saved["output"]
        payload = torch.load(BASE / f"gpu/val/val-{seed}.pt", weights_only=True)
        readings = NativeReadings(**payload["evidence"])
        samples = [labels[q] for q in out["sample_ids"]]
        runs.append(Run("val", seed, data, out, samples, readings, verify))
    return runs


def pilot_runs(name, verify=True):
    """D+A4+Single cache on a pilot cohort, read from the local production crops."""
    from scripts.experiments.context_optim.common import Cohort, crops, detections

    cache, det, canonical = crops(), detections(), canonical_detections()
    scene, available = scene_global()
    texts = json.loads((GENERAL / "plan/single-texts.json").read_text())
    vectors = torch.load(GENERAL / "plan/single-text-vectors.pt", weights_only=False)
    vectors = torch.nn.functional.normalize(vectors["vectors"].float(), dim=-1)
    lookup = dict(zip(texts, vectors, strict=True))
    runs = []
    for seed in SEEDS:
        cohort = Cohort(name, seed)
        out = cohort.output
        gallery = torch.tensor([det.by_id[g] for g in out["gallery_ids"]])
        rows = torch.tensor([canonical.by_id[g] for g in out["gallery_ids"]])
        if not bool(available[rows].all()):
            raise ValueError("global scene vector missing for a pilot gallery image")
        readings, _ = read_shortlist(
            out,
            cohort.public,
            gallery,
            cache.offsets,
            cache.body,
            scene[rows],
            lookup.__getitem__,
            torch.device("cpu"),
        )
        runs.append(Run(name, seed, cohort.data, out, cohort.samples, readings, verify))
    return runs


def summarize(per_query, cases):
    """Percent metrics: overall, macro over the four cases and per case."""
    row = {
        "full_map": 100 * float(per_query["full_ap"].mean()),
        "same_id_ap": 100 * float(per_query["same_id_ap"].mean()),
        "full_r1": 100 * float(per_query["full_r1"].mean()),
        "id_r1": 100 * float(per_query["id_r1"].mean()),
    }
    for case in CASES:
        row[case] = 100 * float(per_query["full_ap"][cases == case].mean())
    row["macro_full_map"] = float(np.mean([row[c] for c in CASES]))
    return row


def seed_mean(runs, scores_by_seed):
    """Per-query metrics averaged over D seeds (queries are identical)."""
    rows = [r.metrics(s) for r, s in zip(runs, scores_by_seed, strict=True)]
    return {k: np.mean([row[k] for row in rows], 0) for k in KEYS}


def deficit(summary):
    """Normalized distance to each target: 0 at target, 1 at the locked baseline."""
    return {
        k: max(0.0, (target - summary[k]) / (target - base))
        for k, (base, target) in TARGETS.items()
    }


def compare(runs, new, old, key="full_ap", mask=None):
    """Album-paired CI of new - old (per-query arrays already seed-averaged)."""
    use = np.ones(len(new[key]), bool) if mask is None else mask
    ci = paired_ci((new[key] - old[key])[use], runs[0].albums[use])
    return [round(100 * ci["mean"], 3)] + [round(100 * x, 3) for x in ci["ci95"]]


def load_runs(verify=True):
    return val_runs(verify)
