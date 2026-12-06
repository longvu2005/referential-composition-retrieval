"""Shared cohort loading, champion replay and evaluation for context optimisation.

Every arm keeps the integrated D+A4 baseline: checkpoint, gallery, Top-500,
assignment, S_base, confidence and evaluator. Only the context readout changes.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from rcr.common.data import inference_sample, load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.scores import context_readout
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    paired_ci,
    re_rank,
    shortlist_masks,
)
from scripts.experiments.context_reasoner.scorer import INDEX

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
PILOT = ROOT.parent / "runs/rcr-context-science-20261205/pilot-input"
PREV = RUNS / "rcr-context-reasoner-20261206"
REPAIR = RUNS / "rcr-context-repair-20261206"
OUT = RUNS / "rcr-context-optim-20261207"
CROPS = RUNS / "rcr-siglip2-identity-pilot-20261205/crop-cache"
SCENE = RUNS / "rcr-grounded-context-20261206/context-features.pt"
EXPORTS = {
    "dev": PILOT / "dev",
    "train": PILOT / "dev",
    "confirm": PILOT / "confirm",
    "extra": RUNS / "rcr-siglip2-identity-pilot-20261205/expanded-input/final",
}
SEEDS = (0, 21)
# Evidence banks used by the locked repair champion, per cohort.
CHAMPION_BANKS = {
    "dev": ("regions-plan.json", "regions-thumbnail.pt", "diagnostic-text.pt"),
    "confirm": (
        "diagnostic-regions-plan.json",
        "diagnostic-regions.pt",
        "diagnostic-text.pt",
    ),
    "extra": (
        "diagnostic-regions-plan.json",
        "diagnostic-regions.pt",
        "diagnostic-text.pt",
    ),
}


def load_torch(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


@lru_cache(maxsize=None)
def export(name):
    return load_rcr_data(EXPORTS[name])


@lru_cache(maxsize=None)
def detections():
    return DetectionCache(PILOT / "cache/detections")


@lru_cache(maxsize=None)
def crops():
    cache = CropCache(CROPS)
    cache.validate_detections(detections())
    return cache


class Cohort:
    """One integrated baseline run with labels and masks on its Top-500."""

    def __init__(self, name, seed):
        self.name, self.seed = name, seed
        self.key = f"{name}-{seed}"
        self.path = PREV / f"baseline/{self.key}.pt"
        self.data = export(name)
        self.output, _, self.samples = load_artifact(self.path, self.data)
        self.labels = label_sets(self.data, self.output, self.samples)
        self.full, self.same = shortlist_masks(self.output, *self.labels)
        out = self.output
        self.support = out["complete_support"] & out["confidence"].gt(0)
        self.context = out["context_support"] & out["confidence"].gt(0)
        self.albums = album_components(self.samples)
        self.cases = np.array([s["case_type"] for s in self.samples])
        self.public = [inference_sample(s) for s in self.samples]
        self.sigma = out["score_config"]["calibration"]["context_scale"]
        self.a4 = torch.stack((out["h_bound"], 2 * out["h_unbound"] - out["h_bound"]), -1)
        self.det = detections()

    def images(self, i, ids):
        gallery = self.output["coarse_topm"][i, ids].tolist()
        return torch.tensor(
            [self.det.by_id[self.output["gallery_ids"][j]] for j in gallery]
        )

    def readout(self, h, mask=None):
        """A4 readout: tanh((H_bound - median_q(H_unbound)) / sigma) on support."""
        mask = self.context if mask is None else mask
        return context_readout(h[..., 0], h.mean(-1), mask, self.sigma)[0]

    def rank(self, h=None, readout=None, weight=None):
        if readout is None:
            readout = self.readout(h)
        return re_rank(self.output, readout, weight=weight)

    def measure(self, result=None):
        result = self.output if result is None else result
        return measure(self.data, self.samples, result, self.labels)


def per_query(metrics, key="full_ap"):
    return np.array([row[key] for row in metrics["per_query"]], dtype=np.float64)


def summary(cohorts, metrics_by_seed, reference_by_seed):
    """Seed-paired effects for all queries and by case, album bootstrap CI."""
    first = cohorts[0]
    result = {}
    for key in ("full_ap", "same_id_ap", "id_r1", "full_r1"):
        diffs = np.mean(
            [
                per_query(m, key) - per_query(r, key)
                for m, r in zip(metrics_by_seed, reference_by_seed, strict=True)
            ],
            0,
        )
        seeds = [
            float((per_query(m, key) - per_query(r, key)).mean())
            for m, r in zip(metrics_by_seed, reference_by_seed, strict=True)
        ]
        row = {"all": {**paired_ci(diffs, first.albums), "seed_means": seeds}}
        for case in ("RELATIONAL", "DUAL", "GROUP", "INDIVIDUAL"):
            use = first.cases == case
            if use.any():
                row[case] = {
                    **paired_ci(diffs[use], first.albums[use]),
                    "seed_means": [
                        float((per_query(m, key) - per_query(r, key))[use].mean())
                        for m, r in zip(metrics_by_seed, reference_by_seed, strict=True)
                    ],
                }
        result[key] = row
    macro = []
    for m, r in zip(metrics_by_seed, reference_by_seed, strict=True):
        d = per_query(m) - per_query(r)
        macro.append(
            float(np.mean([d[first.cases == c].mean() for c in np.unique(first.cases)]))
        )
    result["macro_full_ap_seed_means"] = macro
    return result


def short(effects):
    """Compact percent-point printout of an effects dict."""
    row = effects["full_ap"]
    rel = row.get("RELATIONAL", {})
    dual = row.get("DUAL", {})
    return {
        "full": round(100 * row["all"]["mean"], 3),
        "full_ci": [round(100 * x, 3) for x in row["all"]["ci95"]],
        "full_seeds": [round(100 * x, 3) for x in row["all"]["seed_means"]],
        "rel": round(100 * rel.get("mean", float("nan")), 3),
        "rel_ci": [round(100 * x, 3) for x in rel.get("ci95", [])],
        "rel_seeds": [round(100 * x, 3) for x in rel.get("seed_means", [])],
        "dual": round(100 * dual.get("mean", float("nan")), 3),
        "same_id": round(100 * effects["same_id_ap"]["all"]["mean"], 3),
        "id_r1": round(100 * effects["id_r1"]["all"]["mean"], 3),
        "macro": [round(100 * x, 3) for x in effects["macro_full_ap_seed_means"]],
    }


def champion_arms(cohort):
    """Replay the locked repair champion H for a cohort with archived banks."""
    from scripts.experiments.context_repair.binding import (
        directed_role_bonus,
        ordered_predicate,
        score_arms,
    )
    from scripts.experiments.context_repair.conjunction import (
        arms_for,
        compress_spatial,
    )
    from scripts.experiments.context_repair.diagnostic import assemble
    from scripts.experiments.context_repair.pose_reader import native_scores
    from scripts.experiments.context_repair.region_readout import (
        Evidence,
        corrections,
        pack_cohort,
    )
    from scripts.experiments.context_repair.witnesses import Gallery

    lock = json.loads((REPAIR / "selection-lock.json").read_text())
    plan_file, region_file, text_file = (REPAIR / f for f in CHAMPION_BANKS[cohort.name])
    plan = json.loads(plan_file.read_text())
    det, crop = detections(), crops()
    pose = load_torch(REPAIR / "pose-reader-gpu.pt")
    regions = load_torch(region_file)
    text = load_torch(text_file)
    vectors = dict(zip(text["texts"], text["vectors"], strict=True))
    scene = load_torch(SCENE)["scene"]
    if regions["plan_sha256"] != sha256_file(plan_file):
        raise ValueError("region bank and plan differ")
    if sha256_file(cohort.path) != plan["baseline_runs"][cohort.key]["baseline_sha256"]:
        raise ValueError("baseline differs from the region plan")
    bank = Evidence(det, crop, scene, plan, regions, text, scene_text=text)
    gallery = Gallery(det, crop)
    native = native_scores(gallery.body, gallery.head, crop.head_valid, pose["vectors"])
    features = torch.cat((gallery.body, gallery.head), -1)
    seed = cohort.output["provenance"]["checkpoint_seed"]
    learned = native + features @ pose["weights"][seed]["reviewed_pose"].T
    output, samples = cohort.output, cohort.samples
    fixed, posture, witness = assemble(
        output, samples, det, gallery, vectors, learned, lock["attribute_contrast"]
    )
    values, use, _ = pack_cohort(
        cohort.data, output, samples, bank, plan["baseline_runs"][cohort.key]
    )
    pixel = {"additions": corrections(values), "use": use}
    arms, mask, cap = arms_for(
        output, samples, fixed, pixel, posture, witness, witness_mode=lock["witness_veto"]
    )
    geometry = fixed["features"][..., INDEX["geometry"]]
    geometry = geometry + compress_spatial(geometry, cap)
    order = torch.tensor([ordered_predicate(inference_sample(s)) for s in samples])[
        :, None
    ]
    zero = torch.zeros((*arms["conjunction"].shape, 5))
    typed = score_arms(arms["conjunction"], geometry, zero, order, torch.zeros(5))
    selected = typed["selective_bound"] + directed_role_bonus(
        samples, mask, fixed["features"]
    )
    return {
        "A4": arms["A4"],
        "champion": selected,
        "geometry": geometry,
        "conjunction": arms["conjunction"],
        "mask": mask,
        "features": fixed["features"],
    }
