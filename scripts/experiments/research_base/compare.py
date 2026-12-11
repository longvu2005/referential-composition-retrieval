"""Summarize frozen VAL runs and compare the two Single readers on paired DEV."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np
import torch

from rcr.common.data import load_rcr_data, split_samples
from rcr.common.io import sha256_file, write_json
from scripts.experiments.context_optim.common import summary
from scripts.experiments.context_reasoner.diagnose import album_components, summarize
from scripts.experiments.research_base.replay_single import SEEDS
from scripts.experiments.research_base.run import MAIN

FIELDS = ("full_ap", "full_r1", "id_r1", "same_id_ap")


def averages(runs):
    rows = []
    for group in zip(*(run["per_query"] for run in runs), strict=True):
        rows.append(
            {
                "case_type": group[0]["case_type"],
                **{key: fmean(row[key] for row in group) for key in FIELDS},
            }
        )
    return summarize({"per_query": rows})


def compare(cohort, data_path, args):
    data = load_rcr_data(data_path)
    labels = {sample["sample_id"]: sample for sample in split_samples(data, "val")}
    metrics, input_ids, receipts = [], None, {}
    for seed in SEEDS:
        root = args.evaluations / f"{cohort}-{seed}"
        receipt = json.loads((root / "run.json").read_text())
        if receipt["metrics_sha256"] != sha256_file(root / "metrics.json"):
            raise ValueError(f"metrics changed for {cohort}-{seed}")
        if receipt["lock_sha256"] != sha256_file(args.lock):
            raise ValueError(f"lock changed for {cohort}-{seed}")
        runs = json.loads((root / "metrics.json").read_text())
        for run in runs.values():
            ids = [row["sample_id"] for row in run["per_query"]]
            if input_ids is None:
                input_ids = ids
            if ids != input_ids or ids != receipt["sample_ids"]:
                raise ValueError(f"query IDs differ for {cohort}-{seed}")
        metrics.append(runs)
        receipts[str(seed)] = {
            "sha256": sha256_file(root / "run.json"),
            "read_seconds": receipt["read_seconds"],
            "counts": receipt["counts"],
        }
    samples = [labels[qid] for qid in input_ids]
    groups = SimpleNamespace(
        cases=np.asarray([row["case_type"] for row in samples]),
        albums=album_components(samples),
    )
    methods = {name: [run[name] for run in metrics] for name in metrics[0]}
    contrasts = [
        ("D+A4", "D+confidence"),
        (MAIN, "D+A4"),
        (MAIN, "Cache without fallback"),
        (MAIN, "Cache body-only proxy"),
    ]
    extra = {}
    if cohort == "dev":
        archive = torch.load(args.legacy_dev, weights_only=True, map_location="cpu")
        historical = "D+A4+Single (768 px archive)"
        methods[historical] = []
        for seed in SEEDS:
            run = archive[f"dev-{seed}"]
            path = args.evaluations / f"dev-{seed}" / "rankings.pt"
            ids = torch.load(
                str(path), weights_only=True, mmap=True, map_location="cpu"
            )
            if (
                run["sample_ids"] != input_ids
                or run["gallery_ids"] != ids["gallery_ids"]
            ):
                raise ValueError("the DEV archive uses other queries or gallery order")
            methods[historical].append({"per_query": run["per_query"]})
        contrasts.extend([(historical, "D+A4"), (MAIN, historical)])
        extra["historical_sha256"] = sha256_file(args.legacy_dev)
    return {
        "album_components": len(np.unique(groups.albums)),
        "seeds": list(SEEDS),
        "receipts": receipts,
        "arms": {
            name: {
                "mean": averages(runs),
                "by_seed": {
                    str(seed): summarize(run)
                    for seed, run in zip(SEEDS, runs, strict=True)
                },
            }
            for name, runs in methods.items()
        },
        "contrasts": {
            f"{a} vs {b}": summary([groups], methods[a], methods[b])
            for a, b in contrasts
        },
        **extra,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("dev-data", "val-data", "evaluations", "legacy-dev", "lock", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    write_json(
        args.output,
        {
            "source_sha256": sha256_file(Path(__file__)),
            "lock_sha256": sha256_file(args.lock),
            "dev": compare("dev", args.dev_data, args),
            "val": compare("val", args.val_data, args),
        },
    )


if __name__ == "__main__":
    main()
