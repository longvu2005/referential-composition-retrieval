"""Preconfirmation selection and paired album estimates for the factorial."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np
import torch

from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.evaluation.evaluate import selection_metrics

from inputs import Paths, load, read
from train_eval import Cohort, PROTOCOL, final_scores


ARMS = ("E0", "E1", "E2", "E3", "E4")
SEEDS = PROTOCOL["seeds"]
EFFECTS = {
    "E2-E1": {"E2": 1, "E1": -1},
    "E3-E1": {"E3": 1, "E1": -1},
    "E4-E2": {"E4": 1, "E2": -1},
    "E4-E3": {"E4": 1, "E3": -1},
    "E4-E0": {"E4": 1, "E0": -1},
    "(E4-E3)-(E2-E1)": {"E4": 1, "E3": -1, "E2": -1, "E1": 1},
}


def linked_albums(rows):
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for sample in rows:
        ref = root(sample["query_image_id"].split("_", 1)[0])
        for image in (sample["target_image_id"], *sample["positive_image_ids"]):
            parent[root(image.split("_", 1)[0])] = ref
    return np.array([root(row["query_image_id"].split("_", 1)[0]) for row in rows])


class AlbumBootstrap:
    def __init__(self, samples):
        self.albums = linked_albums(samples)
        _, self.clusters = np.unique(self.albums, return_inverse=True)
        self.n = len(np.unique(self.albums))
        self.cases = np.array([row["case_type"] for row in samples])
        draw = np.random.default_rng(PROTOCOL["bootstrap"]["seed"]).integers(
            self.n, size=(PROTOCOL["bootstrap"]["samples"], self.n)
        )
        self.weights = np.zeros(draw.shape)
        np.add.at(self.weights, (np.arange(len(draw))[:, None], draw), 1)

    def estimate(self, values, *, cases=None):
        if cases is None:
            cases = [np.ones_like(self.clusters, dtype=bool)]
        point, interval = [], []
        counts = []
        for row in np.atleast_2d(values):
            estimate, boot = [], []
            for case in cases:
                keep = np.isfinite(row) & case
                weights = np.bincount(self.clusters[keep], weights=row[keep], minlength=self.n)
                counts_by_album = np.bincount(self.clusters[keep], minlength=self.n)
                num, den = self.weights @ weights, self.weights @ counts_by_album
                boot.append(np.divide(num, den, out=np.full_like(den, np.nan), where=den > 0))
                estimate.append(row[keep].mean() if keep.any() else np.nan)
                counts.append(int(keep.sum()))
            point.append(np.mean(estimate))
            interval.append(np.mean(boot, axis=0))
        draws = np.mean(interval, axis=0)
        usable = np.isfinite(draws)
        return {
            "mean": float(np.mean(point)) if all(np.isfinite(point)) else None,
            "ci95": np.quantile(draws[usable], [.025, .975]).tolist() if usable.any() else None,
            "by_seed": [float(x) if np.isfinite(x) else None for x in point],
            "queries_by_seed_case": counts, "bootstrap_draws": int(usable.sum()),
        }


def load_metrics(paths, cohort, arms, family):
    scores = {}
    for arm in arms:
        scores[arm] = [
            read(paths.output / f"{family}-{arm}-{seed}" / f"{cohort}-metrics.json")
            for seed in SEEDS
        ]
    if "E0" not in scores and scores:
        source = next(iter(scores.values()))
        scores["E0"] = [
            {"metrics": value["context_off"],
             "semantic": {"final": value["semantic"]["base"]}, "binding": {"per_pair": []}}
            for value in source
        ]
    return scores


def per_query(result, metric, rows):
    if metric == "same_id_ap":
        return np.array([row.get("ap", np.nan) for row in result["semantic"]["final"]["per_query"]])
    if metric in {"pure_swap", "rewrite_swap"}:
        kind = metric.split("_")[0]
        values = {row["sample_id"]: row["margin"] > 0 for row in result["binding"]["per_pair"] if row["kind"] == kind}
        return np.array([values.get(row["sample_id"], np.nan) for row in rows])
    return np.array([row[metric] for row in result["metrics"]["per_query"]])


def effects(combinations, reports, rows):
    bootstrap = AlbumBootstrap(rows)
    data = {}
    for key, arm_weights in combinations.items():
        metrics = {}
        for metric in ("full_ap", "full_r1", "id_r1", "candidate_recall_500", "same_id_ap", "pure_swap", "rewrite_swap"):
            values = sum(
                scale * np.stack([per_query(seed, metric, rows) for seed in reports[arm]])
                for arm, scale in arm_weights.items()
            )
            if not np.isfinite(values).any():
                continue
            estimate = bootstrap.estimate(values)
            if metric == "full_ap":
                cases = {case: bootstrap.cases == case for case in sorted(set(bootstrap.cases))}
                macro = bootstrap.estimate(values, cases=list(cases.values()))
                combined = []
                for row in values:
                    overall = row.mean()
                    by_case = [row[mask].mean() for mask in cases.values()]
                    combined.append([overall, np.mean(by_case)])
                draws = bootstrap.weights
                totals = np.stack([
                    np.bincount(bootstrap.clusters, weights=row, minlength=bootstrap.n)
                    for row in values
                ], axis=-1)
                den = draws @ np.bincount(bootstrap.clusters, minlength=bootstrap.n)
                global_boot = (draws @ totals / den[:, None]).mean(-1)
                case_boot = []
                for mask in cases.values():
                    weights = draws @ np.bincount(bootstrap.clusters[mask], minlength=bootstrap.n)
                    nums = np.stack([
                        np.bincount(bootstrap.clusters[mask], weights=row[mask], minlength=bootstrap.n)
                        for row in values
                    ], axis=-1)
                    case_boot.append(np.divide((draws @ nums).mean(-1), weights,
                                               out=np.full_like(weights, np.nan), where=weights > 0))
                draws = (global_boot + np.mean(case_boot, axis=0)) / 2
                usable = np.isfinite(draws)
                metrics["checkpoint_score"] = {
                    "mean": float(np.mean(combined)), "by_seed": np.mean(combined, axis=1).tolist(),
                    "ci95": np.quantile(draws[usable], [.025, .975]).tolist() if usable.any() else None,
                    "bootstrap_draws": int(usable.sum()),
                }
                metrics["macro_full_map"] = macro
                estimate["cases"] = {case: bootstrap.estimate(values, cases=[mask]) for case, mask in cases.items()}
            metrics[metric] = estimate
        data[key] = metrics
    return {"effects": data, "queries": len(rows), "clusters": bootstrap.n,
            "cases": dict(Counter(row["case_type"] for row in rows))}


def verify_fairness(paths, family, arms, cohort):
    for seed in SEEDS:
        expected = {
            key: load(paths.output / f"{family}-{arms[0]}-{seed}" / f"{cohort}-rankings.pt")[key]
            for key in ("sample_ids", "gallery_ids", "base", "coverage", "coarse_topm", "frozen_sha256")
        }
        history = read(paths.output / f"{family}-{arms[0]}-{seed}" / "history.json")
        for arm in arms[1:]:
            path = paths.output / f"{family}-{arm}-{seed}"
            scores = load(path / f"{cohort}-rankings.pt")
            for key, value in expected.items():
                if isinstance(value, torch.Tensor):
                    assert torch.equal(value, scores[key]), (path, key)
                else:
                    assert value == scores[key], (path, key)
            for a, b in zip(history, read(path / "history.json"), strict=True):
                for key in ("updates", "draws_sha256", "pairs"):
                    assert a[key] == b[key], (path, key)


def select(paths, cache):
    dev_reports = load_metrics(paths, "dev", ARMS[1:], "D")
    verify_fairness(paths, "D", ARMS[1:], "dev")
    trials = []
    dev = {seed: Cohort(paths, cache, "dev", seed) for seed in SEEDS}
    baseline = dev_reports["E0"]
    baseline_id = fmean(row["metrics"]["overall"]["id_r1"] for row in baseline)
    off = [selection_metrics(row["metrics"]) for row in baseline]
    trials.append({"arm": "E0", "lambda": 0., "metrics": off, "mean_id_r1": baseline_id,
                   "mean_checkpoint_score": fmean(row["checkpoint_score"] for row in off), "parameters": 0})
    for arm in ARMS[1:]:
        scores = {seed: load(paths.output / f"D-{arm}-{seed}" / "dev-rankings.pt") for seed in SEEDS}
        for lam in PROTOCOL["calibration"]["deployment_lambda_grid"][1:]:
            values = []
            for seed, report in zip(SEEDS, dev_reports[arm], strict=True):
                dataset = dev[seed]
                output = scores[seed]
                score = final_scores(output["base"], output["coverage"], output["H"], report["calibration"], lam)
                _, result = dataset.evaluate(score)
                values.append({**selection_metrics(result),
                               "id_r1": result["overall"]["id_r1"],
                               "dual_full_map": result["by_case"]["DUAL"]["full_map"],
                               "relational_full_map": result["by_case"]["RELATIONAL"]["full_map"],
                               "same_id_ap": dataset.semantic(score)["same_id_ap"]})
            trials.append({
                "arm": arm, "lambda": lam, "metrics": values,
                "mean_id_r1": fmean(row["id_r1"] for row in values),
                "mean_checkpoint_score": fmean(row["checkpoint_score"] for row in values),
                "parameters": dev_reports[arm][0]["parameters"],
            })
    by_criteria = lambda trial: (trial["mean_checkpoint_score"], -trial["lambda"], -trial["parameters"])
    winner = max([trial for trial in trials if trial["mean_id_r1"] >= baseline_id - .01], key=by_criteria)
    best_pointer_crop = max([trial for trial in trials if trial["arm"] == "E4" or trial["arm"] == "E0"], key=by_criteria)
    rows = dev[SEEDS[0]].rows
    factorial = effects(EFFECTS, dev_reports, rows)
    gain = factorial["effects"]["E4-E0"]
    binding_delta = factorial["effects"]["E4-E2"].get("pure_swap", {}).get("mean")
    pointer_arms = [trial for trial in trials if trial["arm"] in {"E3", "E4"}
                    and trial["lambda"] == PROTOCOL["calibration"]["factorial_shared_lambda"]]
    diagnostic_pointer = max(pointer_arms, key=by_criteria)["arm"]
    factorial["budget_verified"] = True
    write_json(paths.output / "dev-factorial.json", factorial)
    gate = (min(gain["checkpoint_score"]["by_seed"]) >= 0.
            and gain["checkpoint_score"]["mean"] > 0.
            and gain["same_id_ap"]["mean"] > 0.
            and binding_delta is not None and binding_delta > 0.)
    checkpoints = {}
    for arm in (*ARMS[1:], "history-roi2x3"):
        for seed in SEEDS:
            folder = paths.output / f"D-{arm}-{seed}"
            if (folder / "dev-metrics.json").is_file():
                report = read(folder / "dev-metrics.json")
                checkpoint = folder / "checkpoint.pt"
                assert sha256_file(checkpoint) == report["checkpoint_sha256"]
                checkpoints[folder.name] = {"sha256": report["checkpoint_sha256"],
                                             "train_calibration": report["calibration"]}
    write_json(paths.output / "selection-lock.json", {
        "selection": winner, "crop_pointer_for_transfer": best_pointer_crop,
        "diagnostic_pointer": diagnostic_pointer,
        "loss_gate": bool(gate), "checkpoints": checkpoints, "trials": trials,
        "dev_fingerprint": dev[0].fixed["fingerprint"],
        "fixed_factorial_lambda": PROTOCOL["calibration"]["factorial_shared_lambda"],
        "protocol_sha256": sha256_file(Path(__file__).with_name("protocol.json")),
        "confirmation_use": "opened VAL diagnostics only",
    })
    print("Locked", winner, "loss gate", gate, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["lock", "paired"])
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--cohort", default="dev")
    args = cli.parse_args()
    torch.set_num_threads(3)
    paths = Paths(Path("/workspace/runs"), Path("/dev/shm"), args.output.resolve())
    cache = SimpleNamespace(by_id=DetectionCache(paths.detections).by_id)
    if args.stage == "lock":
        select(paths, cache)
        return
    cohort = Cohort(paths, cache, args.cohort, SEEDS[0])
    report = effects(EFFECTS, load_metrics(paths, args.cohort, ARMS[1:], "D"), cohort.rows)
    write_json(paths.output / f"{args.cohort}-factorial.json", report)


if __name__ == "__main__":
    main()
