"""Run one stage of the RCR method; settings live in YAML."""

import argparse
from pathlib import Path

from rcr.common.config import (
    load_config,
    override_config,
    parse_overrides,
    validate_training_schedule,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", required=True)
    shared.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    commands = parser.add_subparsers(dest="command", required=True)

    for name in (
        "prepare",
        "build-cache",
        "prepare-supervision",
        "train",
        "retrieve",
        "evaluate",
        "run",
        "calibrate",
        "train-grounding",
        "build-evidence",
        "export-patch-images",
        "train-rerank",
        "evaluate-rerank",
    ):
        command = commands.add_parser(name, parents=[shared])
        if name == "build-evidence":
            command.add_argument("--split", choices=("train", "val", "test"))
            command.add_argument(
                "--part", choices=("bank", "views", "patches", "all"), default="all"
            )
            command.add_argument(
                "--list-missing",
                type=Path,
                metavar="DIR",
                help="Only print absent patch image ids and write DIR/missing.txt",
            )
            command.add_argument(
                "--check",
                type=Path,
                help="Compare freshly built evidence with this artifact directory",
            )
        if name == "export-patch-images":
            command.add_argument(
                "--split", required=True, choices=("train", "val", "test", "all")
            )
            command.add_argument("--missing-in", type=Path, metavar="DIR")
            command.add_argument("--out", type=Path, required=True, metavar="DIR")
        if name == "train":
            command.add_argument(
                "--resume",
                nargs="?",
                const="auto",
                metavar="CHECKPOINT",
                help="Resume from output.dir/last.pt or specify that checkpoint",
            )
        if name == "build-cache":
            command.add_argument(
                "--cache-stage",
                default="all",
                choices=("all", "detections", "crops", "scene", "text"),
            )
        if name == "evaluate-rerank":
            command.add_argument(
                "--split",
                choices=("train", "val", "test"),
                help="Override rerank.evaluate.split",
            )
        if name in ("retrieve", "evaluate", "run"):
            command.add_argument(
                "--split",
                choices=("val", "test") if name == "run" else ("train", "val", "test"),
                help="Override YAML split (default: val)",
            )

    args = parser.parse_args(argv)
    try:
        cfg = override_config(load_config(args.config), parse_overrides(args.set))
    except (ValueError, OSError) as error:
        parser.error(str(error))

    command = args.command
    if cfg.get("method") != "proposed":
        parser.error("method must be proposed")
    if command == "build-evidence":
        from rcr.proposed.evidence import build

        return build(
            cfg,
            split=args.split,
            part=args.part,
            check=args.check,
            list_missing=args.list_missing,
        )
    if command == "export-patch-images":
        from rcr.proposed.evidence.patch_images import export

        return export(cfg, split=args.split, out=args.out, missing_in=args.missing_in)
    if command == "train-grounding":
        from rcr.proposed.grounding.run import train_grounding

        return train_grounding(cfg)
    if command == "train-rerank":
        from rcr.proposed.rerank.train import train as train_reranker

        return train_reranker(cfg)
    if command == "evaluate-rerank":
        from rcr.proposed.rerank.evaluate import evaluate as evaluate_reranker

        return evaluate_reranker(cfg, args.split)
    if command in ("retrieve", "evaluate", "run"):
        cfg["split"] = args.split or cfg.get("split", "val")
        if cfg["split"] not in ("train", "val", "test") or (
            command == "run" and cfg["split"] == "train"
        ):
            parser.error(f"invalid split for {command}: {cfg['split']}")

    if command == "train":
        try:
            validate_training_schedule(cfg)
        except (KeyError, ValueError) as error:
            parser.error(str(error))
    if command == "calibrate":
        from rcr.proposed.coarse.train import recalibrate

        return recalibrate(cfg)
    if command == "prepare":
        from rcr.common import bpjdet
        from rcr.proposed.features.build import prepare_encoders

        bpjdet.prepare()
        return prepare_encoders(cfg)
    if command == "build-cache":
        from rcr.proposed.features.build import prepare_cache

        return prepare_cache(cfg, stage=args.cache_stage)
    if command == "prepare-supervision":
        from rcr.proposed.coarse.supervision import prepare_train_supervision

        return prepare_train_supervision(cfg)
    if command == "train":
        from rcr.proposed.coarse.train import train

        return train(cfg, resume=args.resume)
    if command == "run":
        from rcr.proposed.coarse.retrieve import run_experiment

        return run_experiment(cfg, Path(__file__).resolve())
    if command == "retrieve":
        from rcr.proposed.coarse.retrieve import retrieve

        return retrieve(cfg)
    if command == "evaluate":
        from rcr.evaluation.runner import evaluate_run

        return evaluate_run(cfg)


if __name__ == "__main__":
    main()
