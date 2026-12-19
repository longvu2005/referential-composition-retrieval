"""Run a WhoWeave stage.

Full flow: bash scripts/whoweave.bash train|val|test|ablation <name|all>.
"""

import argparse
import sys
from pathlib import Path

# Direct repository-root commands use this checkout even before editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rcr.common.config import (
    load_config,
    override_config,
    parse_overrides,
    validate_config,
    validate_training_schedule,
)
from rcr.common.protocol import test_access_scope


@test_access_scope
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use configs/whoweave.yaml. The driver requires ALLOW_TEST=1 for TEST.",
    )
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", required=True)
    shared.add_argument(
        "--runtime", help="Runtime YAML patch over configs/runtime/local.yaml"
    )
    shared.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    shared.add_argument(
        "--seed", type=int, help="Independent pipeline seed from pipeline.seeds"
    )
    shared.add_argument(
        "--grounding-arm",
        help="Separate grounding registry arm; dedicated TRAIN/VAL pipeline",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    for name in (
        "extend-test-features",
        "lock-official",
        "verify-official",
        "prepare-assets",
        "build-features",
        "build-identity-supervision",
        "train-coarse",
        "retrieve-coarse",
        "evaluate-coarse",
        "run-coarse-evaluation",
        "train-grounding",
        "predict-grounding",
        "fit-evidence",
        "build-evidence",
        "export-scene-inputs",
        "train-reranker",
        "train-role-reader",
        "train-position-reader",
        "train-role-term",
        "register-seed",
        "lock-seed",
        "seeds-report",
        "evaluate-reranker",
        "evaluate-grounders",
        "study-probes",
    ):
        command = commands.add_parser(name, parents=[shared])
        if name == "build-evidence":
            command.add_argument("--split", choices=("train", "val", "test"))
            command.add_argument(
                "--part",
                choices=(
                    "candidate-bank",
                    "condition-sentences",
                    "scene-tokens",
                    "all",
                ),
                default="all",
            )
            command.add_argument(
                "--list-missing-images",
                type=Path,
                metavar="DIR",
                help=(
                    "Only print absent scene input image IDs "
                    "and write DIR/image-inventory.txt"
                ),
            )
            command.add_argument(
                "--compare-with",
                type=Path,
                help="Compare freshly built evidence with this artifact directory",
            )
        if name == "export-scene-inputs":
            command.add_argument(
                "--split", required=True, choices=("train", "val", "test", "all")
            )
            command.add_argument("--exclude-present-in", type=Path, metavar="DIR")
            command.add_argument(
                "--output-dir", type=Path, required=True, metavar="DIR"
            )
        if name == "train-coarse":
            command.add_argument(
                "--resume",
                nargs="?",
                const="auto",
                metavar="CHECKPOINT",
                help="Resume from coarse.output_dir/last.pt or specify that checkpoint",
            )
        if name == "build-features":
            command.add_argument(
                "--part",
                default="all",
                choices=("all", "detections", "crops", "image-features", "text"),
            )
        if name in ("evaluate-grounders", "study-probes"):
            command.add_argument("--split", required=True, choices=("val", "test"))
        if name == "evaluate-reranker":
            command.add_argument(
                "--paper", action="store_true", help="Run only registered diagnostics"
            )
            command.add_argument(
                "--split",
                choices=("train", "val", "test"),
                help="Override rerank.evaluate.split",
            )
        if name in ("retrieve-coarse", "evaluate-coarse", "run-coarse-evaluation"):
            command.add_argument(
                "--split",
                choices=("val", "test")
                if name == "run-coarse-evaluation"
                else ("train", "val", "test"),
                help="Override YAML split (default: val)",
            )

    args = parser.parse_args(argv)
    try:
        cfg = override_config(
            load_config(args.config, args.runtime), parse_overrides(args.set)
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))

    command = args.command
    if cfg.get("method") != "whoweave":
        parser.error("method must be whoweave")
    from rcr.common.protocol import seed_config

    if args.seed is not None:
        cfg = seed_config(cfg, args.seed)
    if args.grounding_arm:
        from rcr.whoweave.grounding.ablation import grounding_variant_config

        if (
            command
            in (
                "predict-grounding",
                "lock-official",
                "verify-official",
                "extend-test-features",
            )
            or getattr(args, "split", None) == "test"
        ):
            parser.error(
                "grounding arms are TRAIN/VAL experiments; TEST is not authorized"
            )
        main_seed = cfg
        cfg = grounding_variant_config(cfg, args.grounding_arm)
    # Resolve the effective split before runtime checks or stage imports.
    if getattr(args, "split", None) in ("train", "val", "test"):
        if command == "evaluate-reranker":
            cfg["rerank"]["evaluate"]["split"] = args.split
        elif command in ("retrieve-coarse", "evaluate-coarse", "run-coarse-evaluation"):
            cfg["split"] = args.split
    from rcr.common.protocol import require_test_access, require_training

    if command in (
        "prepare-assets",
        "train-grounding",
        "train-coarse",
        "train-reranker",
        "train-role-reader",
        "train-position-reader",
        "train-role-term",
        "register-seed",
        "lock-seed",
        "fit-evidence",
        "build-identity-supervision",
        "lock-official",
    ):
        require_training(cfg)
    if command in ("predict-grounding", "verify-official", "extend-test-features") or (
        getattr(args, "split", None) == "test"
        or cfg["split"] == "test"
        or (
            command == "evaluate-reranker"
            and cfg["rerank"]["evaluate"]["split"] == "test"
        )
    ):
        require_test_access(cfg)
    validate_config(cfg, execution=True)
    if command in ("register-seed", "lock-seed", "seeds-report"):
        from rcr.common.campaign import lock_seed, register_seed, seeds_report

        return {
            "register-seed": register_seed,
            "lock-seed": lock_seed,
            "seeds-report": seeds_report,
        }[command](cfg)
    if command == "extend-test-features":
        from rcr.whoweave.features.test_inputs import extend_test_features

        return extend_test_features(cfg)
    if command == "lock-official":
        from rcr.common.official import lock_official_manifest

        return lock_official_manifest(cfg)
    if command == "verify-official":
        return require_test_access(cfg)
    hf_home = cfg["runtime"]["hf_home"]
    if hf_home is not None:
        import os

        os.environ["HF_HOME"] = hf_home
    if command in (
        "prepare-assets",
        "build-features",
        "train-grounding",
        "train-coarse",
        "train-reranker",
        "train-role-reader",
        "train-position-reader",
        "train-role-term",
        "fit-evidence",
        "build-evidence",
        "predict-grounding",
        "evaluate-reranker",
        "evaluate-grounders",
        "study-probes",
    ):
        from rcr.common.runtime import check_environment

        check_environment(cfg)
    if command in ("train-grounding", "train-reranker"):
        validate_training_schedule(cfg)
        if args.grounding_arm or cfg["ablation"]:
            # The frozen tracker passes an explicit mode to the SDK, which
            # takes precedence over WANDB_MODE. Arm fits use local logs only.
            cfg["wandb"]["enabled"] = False
    if command == "fit-evidence":
        validate_training_schedule(cfg)
        from rcr.whoweave.evidence import fit_evidence

        return fit_evidence(cfg)
    if command == "study-probes":
        from rcr.whoweave.diagnostics import run_study

        return run_study(cfg, args.split)
    if command == "evaluate-grounders":
        if cfg["ablation"] or args.grounding_arm or args.seed is None:
            parser.error("evaluate-grounders requires one main seed")
        from rcr.whoweave.grounding.paper import evaluate_grounders

        return evaluate_grounders(cfg, args.split)
    if command == "predict-grounding":
        from rcr.whoweave.grounding.train import predict_test_grounding

        return predict_test_grounding(cfg)
    if command == "build-evidence":
        from rcr.whoweave.evidence import build_frozen_evidence

        return build_frozen_evidence(
            cfg,
            split=args.split,
            part=args.part,
            compare_with=args.compare_with,
            list_missing_images=args.list_missing_images,
        )
    if command == "export-scene-inputs":
        from rcr.whoweave.evidence.scene_inputs import export_scene_inputs

        return export_scene_inputs(
            cfg,
            split=args.split,
            output_dir=args.output_dir,
            exclude_present_in=args.exclude_present_in,
        )
    if command == "train-grounding":
        from rcr.whoweave.grounding.train import train_grounding

        if args.grounding_arm:
            from rcr.whoweave.grounding.paper import prepare_grounding_arm

            prepare_grounding_arm(main_seed, cfg)
            return train_grounding(cfg, arm=args.grounding_arm)
        return train_grounding(cfg)
    if command == "train-reranker":
        from rcr.whoweave.rerank.train import train_reranker

        return train_reranker(cfg)
    if command in ("train-position-reader", "train-role-term"):
        validate_training_schedule(cfg)
        if command == "train-position-reader":
            from rcr.whoweave.rerank.fit_position import train_position_reader

            return train_position_reader(cfg)
        from rcr.whoweave.rerank.role_term import train_role_term

        return train_role_term(cfg)
    if command == "train-role-reader":
        validate_training_schedule(cfg)
        from rcr.whoweave.reader.fit import train_role_reader

        return train_role_reader(cfg)
    if command == "evaluate-reranker":
        from rcr.whoweave.rerank.evaluate import evaluate_reranker

        return (
            evaluate_reranker(cfg, args.split, paper=True)
            if args.paper
            else evaluate_reranker(cfg, args.split)
        )
    if command in ("retrieve-coarse", "evaluate-coarse", "run-coarse-evaluation"):
        cfg["split"] = args.split or cfg.get("split", "val")
        if cfg["split"] not in ("train", "val", "test") or (
            command == "run-coarse-evaluation" and cfg["split"] == "train"
        ):
            parser.error(f"invalid split for {command}: {cfg['split']}")

    if command == "train-coarse":
        try:
            validate_training_schedule(cfg)
        except (KeyError, ValueError) as error:
            parser.error(str(error))
    if command == "prepare-assets":
        from rcr.common import bpjdet
        from rcr.whoweave.features.build import prepare_encoders

        bpjdet.prepare()
        return prepare_encoders(cfg)
    if command == "build-features":
        from rcr.whoweave.features.build import build_feature_caches

        return build_feature_caches(cfg, part=args.part)
    if command == "build-identity-supervision":
        from rcr.whoweave.coarse.supervision import prepare_train_supervision

        return prepare_train_supervision(cfg)
    if command == "train-coarse":
        from rcr.whoweave.coarse.train import train

        return train(cfg, resume=args.resume)
    if command == "run-coarse-evaluation":
        from rcr.whoweave.coarse.retrieve import run_coarse_evaluation

        return run_coarse_evaluation(cfg, Path(__file__).resolve())
    if command == "retrieve-coarse":
        from rcr.whoweave.coarse.retrieve import retrieve

        return retrieve(cfg)
    if command == "evaluate-coarse":
        from rcr.evaluation.runner import evaluate_run

        return evaluate_run(cfg)


if __name__ == "__main__":
    main()
