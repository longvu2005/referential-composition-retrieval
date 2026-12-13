"""Offline reproduction utilities; never access real TEST or start real training."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    miniature = commands.add_parser(
        "miniature", help="Full synthetic CPU chain, three seeds"
    )
    miniature.add_argument("--output", type=Path, required=True)
    tables = commands.add_parser(
        "tables", help="Rebuild VAL tables from saved immutable results"
    )
    tables.add_argument("--root", type=Path, required=True)
    tables.add_argument("--output", type=Path, required=True)
    reevaluate = commands.add_parser(
        "reevaluate", help="Re-evaluate saved coarse VAL predictions without inference"
    )
    reevaluate.add_argument("--config", required=True)
    reevaluate.add_argument("--runtime")
    reevaluate.add_argument("--seed", type=int, choices=(0, 7, 21), required=True)
    reevaluate.add_argument(
        "--predictions-dir",
        type=Path,
        help="Existing VAL rankings/run directory (default: selected/val)",
    )
    reevaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("use a fresh reproduction output directory")
    if args.command == "miniature":
        args.output.mkdir(parents=True)
        # Keep executable fixtures off exFAT (AppleDouble files can corrupt a
        # package build or directory inventory). Preserve them through a link.
        scratch = Path(tempfile.mkdtemp(prefix="whoweave-miniature-")) / "fixture"
        (args.output / "fixture").symlink_to(scratch, target_is_directory=True)
        env = dict(
            os.environ,
            WANDB_MODE="disabled",
            WANDB_DISABLED="true",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            RCR_CLEAN_TEST_TMP="0",
        )
        env.pop("WANDB_API_KEY", None)
        env.pop("ALLOW_TEST", None)
        env.pop("WHOWEAVE_TEST_GATE", None)
        # Test-only shortened schedules and frozen tensors are explicit doubles.
        # The simulated TEST lock uses synthetic JSON/tensors only.
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_whoweave_protocol.py::test_three_seed_cpu_flow",
            "tests/test_whoweave_protocol.py::test_reranker_validation_and_resume_are_bit_exact",
            "--basetemp",
            str(scratch),
        ]
        with (args.output / "smoke.log").open("w") as log:
            result = subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        print((args.output / "smoke.log").read_text())
        return result.returncode
    if args.command == "tables":
        from rcr.whoweave.rerank.results import aggregate_results

        aggregate_results(args.root, output_root=args.output, splits=("val",))
    else:
        import torch

        from rcr.common.config import load_config
        from rcr.common.data import load_rcr_data, split_fingerprint, split_samples
        from rcr.common.io import sha256_file, write_json
        from rcr.common.protocol import seed_config
        from rcr.evaluation.evaluate import evaluate_retrieval_output

        cfg = seed_config(load_config(args.config, args.runtime), args.seed)
        if cfg["split"] != "val" or cfg["rerank"]["evaluate"]["split"] != "val":
            parser.error("prediction re-evaluation is VAL-only")
        directory = args.predictions_dir or (
            Path(cfg["coarse"]["output_dir"]) / "selected" / "val"
        )
        metadata = json.loads((directory / "run.json").read_text())
        if metadata.get("split") != "val":
            raise ValueError("saved prediction metadata must declare VAL")
        data = load_rcr_data(
            cfg["data"]["final_dir"], cfg["data"]["image_root"], splits=("val",)
        )
        if metadata.get("split_sha256") != split_fingerprint(data, "val"):
            raise ValueError("saved predictions do not match the permitted VAL labels")
        predictions = torch.load(
            directory / "rankings.pt", map_location="cpu", weights_only=True
        )
        from rcr.whoweave.coarse.schema import SCORE_SCHEMA_VERSION

        if predictions.get("score_schema_version") != SCORE_SCHEMA_VERSION:
            raise ValueError("unsupported score schema; rebuild with the current code")
        report = evaluate_retrieval_output(
            data,
            split_samples(data, "val"),
            predictions,
            (cfg["coarse"]["scoring"]["shortlist_size"],),
            split="val",
        )
        report["reproduction"] = {
            "run_sha256": sha256_file(directory / "run.json"),
            "predictions_sha256": sha256_file(directory / "rankings.pt"),
            "namespace": "reproduction; not an official evaluation",
        }
        args.output.mkdir(parents=True)
        write_json(args.output / "metrics.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
