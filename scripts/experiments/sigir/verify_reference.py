"""Replay the frozen D+A4+Single reference with the official evaluator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rcr.common.io import sha256_file
from rcr.evaluation.provenance import benchmark_metadata
from rcr.proposed.ranking import rerank_topm
from scripts.experiments.context_reasoner.diagnose import measure
from scripts.experiments.sigir import base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = []
    audit = []
    for run in base.val_runs(verify=False):
        out = run.output
        provenance = benchmark_metadata(run.data, "val", out)
        if any(out["provenance"].get(k) != v for k, v in provenance.items()):
            raise ValueError("The current export differs from the archived benchmark")
        ranking = rerank_topm(
            out["coarse_rankings"], out["coarse_topm"], run.research_base
        )
        result = measure(
            run.data, run.samples, {**out, "rankings": ranking}, run.labels
        )
        fast = run.metrics(run.research_base)
        for key in base.KEYS:
            actual = np.array([row[key] for row in result["per_query"]])
            if np.max(np.abs(actual - fast[key])) > 1e-9:
                raise ValueError(
                    f"Official evaluator and cached metric disagree for {key}"
                )
        metrics = {
            k: 100.0 * v
            for k, v in result["overall"].items()
            if k.startswith(("id_", "full_"))
        }
        metrics.update(base.summarize(fast, run.cases))
        rows.append(metrics)
        audit.append(
            {
                "D_seed": run.seed,
                "input": provenance,
                "archive_sha256": sha256_file(base.BASELINE / f"val-{run.seed}.pt"),
                "single_cache_sha256": sha256_file(
                    base.BASE / f"gpu/val/val-{run.seed}.pt"
                ),
                "metrics": metrics,
            }
        )
    mean = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}
    for key, (expected, _) in base.TARGETS.items():
        if abs(mean[key] - expected) > 0.002:
            raise ValueError(f"Frozen benchmark parity failed for {key}")
    report = {
        "mean": mean,
        "per_D_seed": audit,
        "baseline": "D+A4+Single cache",
        "evaluator_sha256": sha256_file(base.ROOT / "src/rcr/evaluation/evaluate.py"),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(mean, indent=2))


if __name__ == "__main__":
    main()
