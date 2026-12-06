"""Bind an already scored pilot to standard evaluation and provenance artifacts."""

import argparse
from itertools import product

import torch
from audit_ladder import Archive, arguments
from cohorts import load_cohort
from inputs import load, read

from rcr.common.io import output_directory, save_results, sha256_file
from rcr.evaluation.provenance import benchmark_metadata, runtime_metadata
from rcr.evaluation.runner import evaluate_run


def main():
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("--round-folder", required=True)
    cli.add_argument("--cohorts", nargs="+", default=["dev", "confirm", "extra"])
    cli.add_argument("--families", nargs="+", default=["FAFA"])
    cli.add_argument("--modes", nargs="+", default=["base", "bound"])
    args = cli.parse_args()
    torch.set_num_threads(3)
    archive = Archive(args)
    chosen_folder = args.output / args.round_folder
    lock_path = chosen_folder / "selection-lock.json"
    lock = read(lock_path)
    runtime = runtime_metadata(torch.device("cpu"))
    model_name = (
        "mixed-models.pt" if args.round_folder == "round4" else "reasoner-models.pt"
    )
    for name in args.cohorts:
        data, rows, split = load_cohort(archive.pilot, archive.extra, name)
        for family, seed in product(args.families, (0, 21)):
            tag = f"{family}-{name}-{seed}"
            saved_path = chosen_folder / f"rankings-{tag}.pt"
            saved = load(saved_path)
            results = read(chosen_folder / f"metrics-{tag}.json")["scores"]
            fixed, provenance = archive.fixed(family, name, seed)
            for key in ("sample_ids", "gallery_ids", "fingerprint"):
                assert saved[key] == fixed[key]
            assert torch.equal(saved["coarse_topm"], fixed["coarse_topm"])
            benchmark = benchmark_metadata(data, split, saved)
            for arm in args.modes:
                output_root = args.output / "benchmark" / args.round_folder / tag / arm
                cfg = {
                    "method": "proposed",
                    "split": split,
                    "output": {"dir": str(output_root)},
                    "data": {
                        "final_dir": str(data.final_dir),
                        "image_root": str(data.image_root),
                    },
                    "candidate_ks": [500],
                    "context": lock["choice"]["recipe"],
                }
                metadata = {
                    **runtime,
                    **benchmark,
                    "method": "proposed",
                    "config": cfg,
                    "query_subset": True,
                    "pilot": args.round_folder,
                    "cohort": name,
                    "backbone": family,
                    "checkpoint_seed": seed,
                    "variant": arm,
                    "checkpoint_sha256": sha256_file(args.output / model_name),
                    "selector_checkpoint_sha256": sha256_file(
                        args.output / "selectors.pt"
                    ),
                    "identity_checkpoint_sha256": sha256_file(archive.checkpoint(seed)),
                    "lock_sha256": sha256_file(lock_path),
                    "source_rankings_sha256": sha256_file(saved_path),
                    "archive": provenance["frozen_candidates_sha256"],
                }
                output = {
                    **{
                        key: saved[key]
                        for key in (
                            "sample_ids",
                            "gallery_ids",
                            "coarse_topm",
                            "coarse_rankings",
                        )
                    },
                    "rankings": saved["rankings"][arm],
                }
                save_results(output_directory(cfg), output, metadata)
                result = evaluate_run(cfg, data=data, samples=rows)
                assert result["overall"] == results[arm]["overall"]
                assert result["by_case"] == results[arm]["by_case"]
                assert result["per_query"] == results[arm]["per_query"]
                print("Verified saved pilot", tag, arm, flush=True)


if __name__ == "__main__":
    main()
