"""Lock FAFA Stage B replay and evaluate marginal context gain on both bases."""
import argparse
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import selection_metrics

from inputs import Paths, load, read
from models import ContextOnly, Evidence
from report import AlbumBootstrap, SEEDS, per_query
from train_eval import Cohort, DEVICE, PROTOCOL, evaluate_arm, final_scores


def fafa_lock(paths, arms):
    path = paths.output / "fafa-lock.json"
    if path.is_file():
        raise ValueError("FAFA checkpoint selection was already locked")
    lock = read(paths.output / "selection-lock.json")
    detection = DetectionCache(paths.detections)
    fixed = {seed: Cohort(paths, detection, "dev", seed, "FAFA") for seed in SEEDS}
    cap = PROTOCOL["calibration"]["factorial_shared_lambda"]
    cohorts = {}
    for arm in arms:
        calibrated = {}
        for seed in SEEDS:
            folder = paths.output / f"FAFA-{arm}-{seed}"
            metrics = read(folder / "dev-metrics.json")
            assert metrics["checkpoint_sha256"] == sha256_file(folder / "checkpoint.pt")
            assert metrics["fixed_sha256"] == sha256_file(fixed[seed].fixed_path)
            calibrated[str(seed)] = {
                "checkpoint_sha256": metrics["checkpoint_sha256"], "calibration": metrics["calibration"],
                "train_frozen_sha256": sha256_file(paths.output / f"FAFA-{seed}-train/frozen_candidates.pt"),
                "dev_frozen_sha256": metrics["fixed_sha256"],
                "metrics": selection_metrics(metrics["metrics"]),
            }
        cohorts[arm] = calibrated
    write_json(path, {"siglip_selection_lock_sha256": sha256_file(paths.output / "selection-lock.json"),
                      "deployment_reference": lock["selection"], "shared_lambda": cap,
                      "eval_arms": list(arms), "seeds_and_recipes": cohorts})


def held(paths, arms, names):
    lock = read(paths.output / "fafa-lock.json")
    modes = {PROTOCOL["arms"][arm][0] for arm in arms}
    cache = Evidence(paths, modes)
    archive = Path(__file__).resolve().parents[3] / "legacy-cls"
    for arm in arms:
        cache.mode, architecture = PROTOCOL["arms"][arm]
        for seed in SEEDS:
            folder = paths.output / f"FAFA-{arm}-{seed}"
            checkpoint = folder / "checkpoint.pt"
            settings = lock["seeds_and_recipes"][arm][str(seed)]
            state = load(checkpoint)
            if (
                settings["checkpoint_sha256"] != sha256_file(checkpoint)
                or settings["calibration"] != state["calibration"]
                or settings["train_frozen_sha256"] != state["signature"]["frozen_candidates"]
            ):
                raise ValueError("FAFA checkpoint or TRAIN calibration differs after locking")
            model = ContextOnly(architecture, archive, **PROTOCOL["model"]).to(DEVICE).eval()
            model.load_state_dict(state["model"])
            parameters = sum(parameter.numel() for parameter in model.parameters())
            for name in names:
                if (folder / f"{name}-metrics.json").is_file():
                    continue
                cohort = Cohort(paths, cache, name, seed, "FAFA")
                evaluate_arm(model, folder, state["calibration"], parameters, cache, cohort,
                             deployment_weight=lock["shared_lambda"])


def summarize(paths, arms, names):
    cache = DetectionCache(paths.detections)
    for name in names:
        cohort = Cohort(paths, cache, name, 0)
        bootstrap = AlbumBootstrap(cohort.rows)
        result = {"cohort": name, "queries": len(cohort.rows), "clusters": bootstrap.n, "arms": {}}
        for arm in arms:
            comparable = {}
            for family in ("D", "FAFA"):
                trials = [read(paths.output / f"{family}-{arm}-{seed}/{name}-metrics.json") for seed in SEEDS]
                summaries = []
                for trial in trials:
                    summaries.append({
                        "off": {**selection_metrics(trial["context_off"]), **trial["context_off"]["overall"]},
                        "on": {**selection_metrics(trial["metrics"]), **trial["metrics"]["overall"]},
                        "by_case_off": trial["context_off"]["by_case"],
                        "by_case_on": trial["metrics"]["by_case"], "changes": trial["changes"],
                    })
                vals = np.stack([
                    per_query(trial, "full_ap", cohort.rows)
                    - per_query({"metrics": trial["context_off"]}, "full_ap", cohort.rows)
                    for trial in trials
                ])
                same = np.stack([
                    per_query(trial, "same_id_ap", cohort.rows)
                    - per_query({"semantic": {"final": trial["semantic"]["base"]}}, "same_id_ap", cohort.rows)
                    for trial in trials
                ])
                comparable[family] = {"paired_full_map": bootstrap.estimate(vals),
                                      "paired_same_id_ap": bootstrap.estimate(same),
                                      "per_seed": dict(zip(SEEDS, summaries, strict=True))}
            result["arms"][arm] = comparable
        write_json(paths.output / f"{name}-backbone-transfer.json", result)


def selected_replay(paths, names):
    """Evaluate the DEV-selected deployment lambda without changing the factorial."""
    lock_path = paths.output / "selection-lock.json"
    lock = read(lock_path)
    choice = lock["selection"]
    arm, weight = choice["arm"], choice["lambda"]
    if arm == "E0":
        return
    cache = DetectionCache(paths.detections)
    for name in names:
        for seed in SEEDS:
            cohort = Cohort(paths, cache, name, seed, "D")
            folder = paths.output / f"D-{arm}-{seed}"
            saved = load(folder / f"{name}-rankings.pt")
            report = read(folder / f"{name}-metrics.json")
            assert saved["checkpoint_sha256"] == lock["checkpoints"][folder.name]["sha256"]
            assert report["fixed_sha256"] == sha256_file(cohort.fixed_path)
            scores = final_scores(saved["base"], saved["coverage"], saved["H"], report["calibration"], weight)
            ranking, metrics = cohort.evaluate(scores)
            changes = {"fixed": sum(not a["full_r1"] and b["full_r1"] for a, b in zip(report["context_off"]["per_query"], metrics["per_query"])),
                       "harmed": sum(a["full_r1"] and not b["full_r1"] for a, b in zip(report["context_off"]["per_query"], metrics["per_query"]))}
            write_json(folder / f"{name}-deployment-metrics.json", {
                "selection_lock_sha256": sha256_file(lock_path), "lambda": weight, "metrics": metrics,
                "semantic": cohort.semantic(scores), "top1": changes,
                "checkpoint_sha256": saved["checkpoint_sha256"], "frozen_sha256": report["fixed_sha256"],
            })
            save_torch({**saved, "rankings": ranking.to(torch.int16), "final": scores},
                       folder / f"{name}-deployment-rankings.pt")
        trials = [read(paths.output / f"D-{arm}-{seed}/{name}-deployment-metrics.json") for seed in SEEDS]
        baseline = [read(paths.output / f"D-{arm}-{seed}/{name}-metrics.json")["context_off"] for seed in SEEDS]
        bootstrap = AlbumBootstrap(cohort.rows)
        keys = ("full_ap", "full_r1", "id_r1")
        write_json(paths.output / f"{name}-deployment-paired.json", {
            "arm": arm, "lambda": weight, "selection_lock_sha256": sha256_file(lock_path),
            "clusters": bootstrap.n, "queries": len(cohort.rows),
            "metrics": {key: bootstrap.estimate(np.asarray([
                [b[key] - a[key] for a, b in zip(ref["per_query"], test["metrics"]["per_query"], strict=True)]
                for ref, test in zip(baseline, trials, strict=True)
            ])) for key in keys},
        })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["lock", "held", "report", "deployment"])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--arms", nargs="+", default=["E2", "E4"])
    cli.add_argument("--cohorts", nargs="+", default=["confirm", "extra"])
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    paths = Paths(Path("/workspace/runs"), Path("/dev/shm"), args.output.resolve())
    if args.stage == "lock":
        fafa_lock(paths, args.arms)
    elif args.stage == "held":
        held(paths, args.arms, args.cohorts)
    elif args.stage == "report":
        summarize(paths, args.arms, args.cohorts)
    else:
        selected_replay(paths, args.cohorts)


if __name__ == "__main__":
    main()
