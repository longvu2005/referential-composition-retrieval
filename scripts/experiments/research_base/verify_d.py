"""Rerun D+A4 from the original VAL caches and verify the frozen artifact."""

import argparse
from pathlib import Path

import torch

from rcr.common.io import sha256_file, write_json
from scripts.experiments.context_reasoner.baseline import capture

DISCRETE = (
    "query_image_indices",
    "coarse_rankings",
    "coarse_topm",
    "rankings",
    "membership",
    "matched_indices",
    "complete_support",
    "context_support",
    "selector_eligible",
)
SCORES = (
    "components",
    "coverage",
    "matched_identity",
    "confidence",
    "base_scores",
    "h_bound",
    "h_unbound",
    "context_center",
    "context_readout",
    "final_scores",
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "final-dir",
        "detection-cache",
        "crop-cache",
        "scene-cache",
        "text-cache",
        "native-text-cache",
        "checkpoint",
        "config",
        "archive",
        "output",
    ):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--archive-sha256", required=True)
    cli.add_argument("--source-sha256", required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    args.split, args.query_ids, args.reuse_native = "val", None, None
    if sha256_file(args.archive) != args.archive_sha256:
        raise ValueError("D+A4 archive changed")
    archive = torch.load(
        str(args.archive), weights_only=True, map_location="cpu", mmap=True
    )
    frozen = archive["output"]
    prov = frozen["provenance"]
    if (
        args.source_sha256 != prov["source_sha256"]
        or sha256_file(args.checkpoint) != prov["checkpoint_sha256"]
    ):
        raise ValueError("D+A4 source or checkpoint differs from the archive")
    actual = capture(args)
    output = actual["output"]
    for key in ("score_config", "sample_ids", "gallery_ids", "routes"):
        if output[key] != frozen[key]:
            raise ValueError(f"D+A4 changed {key}")
    if output["provenance"]["caches"]["index_sha256"] != prov["caches"]["index_sha256"]:
        raise ValueError("D+A4 feature indexes differ from the archive")
    discrete = {k: int((output[k] != frozen[k]).sum()) for k in DISCRETE}
    discrete["target_slots"] = sum(
        int((a != b).sum())
        for a, b in zip(output["target_slots"], frozen["target_slots"], strict=True)
    )
    largest_errors = {k: float((output[k] - frozen[k]).abs().max()) for k in SCORES}
    equal_metrics = actual["metrics"] == archive["metrics"]
    write_json(
        args.output,
        {
            "archive_sha256": args.archive_sha256,
            "discrete_mismatches": discrete,
            "max_absolute_score_errors": largest_errors,
            "same_benchmark_metrics": equal_metrics,
            "metrics": actual["metrics"]["overall"],
            "provenance": output["provenance"],
        },
    )
    if any(discrete.values()) or not equal_metrics:
        raise ValueError(f"D+A4 ranking did not replay exactly: {discrete}")


if __name__ == "__main__":
    main()
