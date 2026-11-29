"""Run one RCR research stage; experiment settings live in YAML."""

import argparse
from pathlib import Path

from rcr.common.config import (
    load_config,
    override_config,
    parse_overrides,
    validate_training_schedule,
)
from rcr.proposed.contracts import OWNER_MODES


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
        "replay-mining",
        "train",
        "retrieve",
        "evaluate",
        "run",
        "calibrate",
    ):
        command = commands.add_parser(name, parents=[shared])
        if name == "train":
            command.add_argument(
                "--resume",
                nargs="?",
                const="auto",
                metavar="CHECKPOINT",
                help="Resume from output.dir/last.pt or the specified checkpoint",
            )
        if name == "build-cache":
            command.add_argument(
                "--cache-stage",
                default="all",
                choices=(
                    "all",
                    "detections",
                    "scene",
                    "fafa",
                    "fafa-image",
                    "fafa-query",
                ),
            )
        if name in ("retrieve", "evaluate", "run"):
            command.add_argument(
                "--split",
                choices=("val", "test") if name == "run" else ("train", "val", "test"),
                help="Override YAML split (default: val)",
            )
        if name == "retrieve":
            command.add_argument(
                "--diagnostic-owner-mode",
                choices=OWNER_MODES,
                help="Compare owner rules with fixed weights on validation",
            )

    args = parser.parse_args(argv)
    try:
        cfg = override_config(load_config(args.config), parse_overrides(args.set))
    except (ValueError, OSError) as error:
        parser.error(str(error))

    command = args.command
    if command == "calibrate":
        from rcr.proposed.calibration import calibrate

        return calibrate(cfg)
    if cfg.get("method") != "proposed":
        parser.error("method must be proposed")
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
    if command == "replay-mining":
        from rcr.proposed.mining import replay_mining

        return replay_mining(cfg)
    if command == "prepare":
        from rcr.proposed.cache.build import run_person_worker

        return run_person_worker(cfg, prepare=True)
    if command == "build-cache":
        from rcr.proposed.cache.build import prepare_cache

        return prepare_cache(cfg, stage=args.cache_stage)
    if command == "prepare-supervision":
        from rcr.proposed.supervision import prepare_train_supervision

        return prepare_train_supervision(cfg)
    if command == "train":
        from rcr.proposed.train import train

        return train(cfg, resume=args.resume)
    if command == "run":
        from rcr.proposed.runner import run_experiment

        return run_experiment(cfg, Path(__file__).resolve())
    if command == "retrieve":
        from rcr.proposed.retrieve import retrieve

        return retrieve(cfg, diagnostic_owner_mode=args.diagnostic_owner_mode)
    if command == "evaluate":
        from rcr.evaluation.runner import evaluate_run

        return evaluate_run(cfg)


if __name__ == "__main__":
    main()
