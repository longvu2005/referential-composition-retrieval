"""Replay the original A4 + Single with its archived visual evidence."""

import argparse
import json
from pathlib import Path

import torch

from rcr.common.io import sha256_file, write_json
from rcr.proposed.ranking import rerank_topm
from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_general.evaluate_all import single_readout
from scripts.experiments.context_general.train_single import Evidence, Single, load_bank
from scripts.experiments.context_optim.common import ROOT, Cohort, summary
from scripts.experiments.context_reasoner.diagnose import summarize

COHORTS = ("train", "dev", "confirm", "extra")
SEEDS = (0, 21)


def historical_recipe():
    path = RUN / "unified-configs-final.json"
    lock = json.loads((RUN / "unified-lock.json").read_text())
    recipe = json.loads(path.read_text())["A4 + single final"]
    for key in ("single", "lambda", "tau", "fallback"):
        if any(
            item["config"][key] != recipe[key] for item in lock["selected"].values()
        ):
            raise ValueError(f"historic Single recipe differs from the lock at {key}")
    return recipe


@torch.inference_mode()
def replay():
    lock_path = RUN / "unified-lock.json"
    lock = json.loads(lock_path.read_text())
    recipe = historical_recipe()
    head_path = RUN / "heads" / f"{recipe['single']}.pt"
    text_path = PLAN / "single-text-vectors.pt"
    relevant = [
        head_path,
        text_path,
        RUN / "people-views.pt",
        ROOT / "runs/rcr-context-optim-20261207/regions/views-768.pt",
    ]
    relevant += [
        PLAN / f"{name}-{cohort}-{seed}.pt"
        for cohort in COHORTS
        for seed in SEEDS
        for name in ("single", "cache-people")
    ]
    asset_hashes = {}
    for path in relevant:
        key = str(path.relative_to(ROOT))
        asset_hashes[key] = sha256_file(path)
        if asset_hashes[key] != lock["evidence_sha256"][key]:
            raise ValueError(f"historical feature bank changed at {key}")
    evidence = Evidence(
        load_bank(), torch.load(text_path, weights_only=True)["vectors"]
    )
    model = Single(geometry=False)
    model.load_state_dict(torch.load(head_path, weights_only=True)["head"])
    archive = ROOT / "runs/rcr-context-binding-20261207/phase1"
    report = {}
    for name in COHORTS:
        old_path = archive / name / "a4_single.pt"
        baseline_path = archive / name / "a4.pt"
        expected = torch.load(old_path, weights_only=True, map_location="cpu")
        baseline = torch.load(baseline_path, weights_only=True, map_location="cpu")
        cohorts, candidates, baselines = [], [], []
        runs = {}
        for seed in SEEDS:
            cohort = Cohort(name, seed)
            out = cohort.output
            source_hash = sha256_file(cohort.path)
            if (
                source_hash
                != lock["baseline_sha256"][str(cohort.path.relative_to(ROOT))]
            ):
                raise ValueError(f"D+A4 baseline changed for {cohort.key}")
            plan = torch.load(PLAN / f"single-{cohort.key}.pt", weights_only=True)
            readout = single_readout(
                cohort,
                plan,
                evidence,
                model,
                None,
                tau=recipe["tau"],
                fallback=recipe["fallback"],
            )
            scores = out["final_scores"] + recipe["lambda"] * readout
            ranks = rerank_topm(out["coarse_rankings"], out["coarse_topm"], scores)
            frozen = expected[cohort.key]
            for key in ("sample_ids", "gallery_ids"):
                if frozen[key] != out[key] or baseline[cohort.key][key] != out[key]:
                    raise ValueError(
                        f"archive uses another ordered input for {cohort.key}"
                    )
            base_mismatch = int(
                (out["rankings"] != baseline[cohort.key]["rankings"]).sum()
            )
            changed = ranks != frozen["rankings"]
            score_error = float((scores - frozen["scores"]).abs().max())
            print(
                f"{cohort.key}: D+A4 mismatches {base_mismatch}, "
                f"Single mismatches {int(changed.sum())}, "
                f"max score error {score_error:.3g}",
                flush=True,
            )
            if base_mismatch or changed.any():
                raise ValueError(f"historical ranking parity failed for {cohort.key}")
            metrics = cohort.measure({**out, "rankings": ranks})
            candidates.append(metrics)
            baselines.append(cohort.measure())
            cohorts.append(cohort)
            runs[str(seed)] = {
                "baseline_sha256": source_hash,
                "base_rank_mismatches": base_mismatch,
                "single_rank_mismatches": int(changed.sum()),
                "score_max_abs": score_error,
                "D+A4": summarize(baselines[-1]),
                "D+A4+Single": summarize(metrics),
            }
        report[name] = {
            "runs": runs,
            "paired": summary(cohorts, candidates, baselines),
            "archived_rankings_sha256": sha256_file(old_path),
            "archived_D+A4_sha256": sha256_file(baseline_path),
        }
    return {
        "recipe": recipe,
        "original_lock_sha256": sha256_file(lock_path),
        "evidence_sha256": asset_hashes,
        "cohorts": report,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    write_json(args.output, replay())


if __name__ == "__main__":
    main()
