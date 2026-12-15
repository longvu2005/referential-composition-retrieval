"""Fixed checkpoints. Only the registered public study may use locked TEST."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rcr.common.config import load_config, override_config, parse_overrides
from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import pipeline_seeds, seed_config
from rcr.common.provenance import extension_digest, source_digest
from rcr.common.runtime import resolve_device
from rcr.whoweave.ablation import load_reranker_evidence
from rcr.whoweave.evidence.fitted import phase_path
from rcr.whoweave.grounding.oracle import oracle_membership_probe
from rcr.whoweave.rerank.evaluate import _load_model
from rcr.whoweave.rerank.probes import (
    COMPONENT_PROBES,
    collision_proxy,
    gate_probe,
    main_component_probes,
    membership_swap_probe,
    paired_probe_summary,
    reassignment_probe,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--runtime")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--set", nargs="+", default=[])
    parser.add_argument(
        "--kind",
        choices=(
            "study",
            "membership-swap",
            "condition-swaps",
            "reassign-condition-rows",
            "gate",
            "collision",
            "oracle-membership",
            "main-components",
            "all",
        ),
        default="all",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.split == "train" and args.kind != "condition-swaps":
        parser.error("TRAIN is available only for fixed-checkpoint condition swaps")
    cfg = override_config(
        load_config(args.config, args.runtime), parse_overrides(args.set)
    )
    if cfg["runtime"]["hf_home"]:
        os.environ["HF_HOME"] = cfg["runtime"]["hf_home"]
    if args.kind == "study":
        from rcr.common.runtime import check_environment
        from rcr.whoweave.diagnostics import run_study

        if args.output is not None:
            parser.error("study uses the configured diagnostics directory")
        check_environment(cfg)
        return run_study(cfg, args.split)
    if args.split == "test" or args.output is None:
        parser.error("TRAIN/VAL diagnostics require --output and refuse TEST")
    if (
        cfg["split"] == "test"
        or cfg["rerank"]["evaluate"]["split"] == "test"
        or cfg["evidence"]["allow_test"]
        or cfg["rerank"]["evaluate"]["allow_test"]
    ):
        parser.error("probes require VAL with TEST access disabled")
    if args.output.exists():
        parser.error("use a fresh diagnostic output directory")
    cohorts, identities = {}, None
    reports = {}
    for seed in pipeline_seeds(cfg):
        bound = seed_config(cfg, seed)
        device = str(resolve_device(bound))
        ev = load_reranker_evidence(bound, (args.split,), device)
        checkpoint = Path(bound["rerank"]["output_dir"]) / f"seed-{seed}.pt"
        model, stats = _load_model(checkpoint, bound, ev)
        run = ev.banks[args.split][0]
        identity = {
            k: np.asarray(run[k])
            for k in ("sample_ids", "case_types", "album_components")
        }
        if identities is not None and any(
            not np.array_equal(identity[k], identities[k]) for k in identity
        ):
            raise ValueError(
                "probe seeds must align queries, cases and album components"
            )
        identities = identity
        report = {
            "checkpoint_sha256": sha256_file(checkpoint),
            "normalization_sha256": sha256_file(phase_path(bound, "normalization")),
            "fit_seed": seed,
        }
        arrays = {}
        if args.kind == "condition-swaps":
            from rcr.whoweave.reader.pairs import pair_records, summarize_records

            records, excluded = pair_records(bound, ev, model, stats, run)
            report["condition-swaps"] = {
                "records": records,
                "excluded": excluded,
                "groups": summarize_records(records),
            }
        if args.kind in ("main-components", "all"):
            report["main-components"], arrays["main-components"] = (
                main_component_probes(
                    ev,
                    model,
                    stats,
                    run,
                    bound["rerank"]["evaluate"]["batch_size"],
                )
            )
        if args.kind in ("membership-swap", "all"):
            report["membership-swap"], arrays["membership-swap"] = (
                membership_swap_probe(
                    ev,
                    model,
                    stats,
                    run,
                    bound["rerank"]["evaluate"]["batch_size"],
                )
            )
        if args.kind in ("gate", "all"):
            report["gate"] = gate_probe(
                ev, model, stats, run, bound["rerank"]["evaluate"]["batch_size"]
            )
        if args.kind in ("reassign-condition-rows", "all"):
            report["reassign-condition-rows"], arrays["reassign-condition-rows"] = (
                reassignment_probe(
                    ev, model, stats, run, bound["rerank"]["evaluate"]["batch_size"]
                )
            )
        if args.kind in ("collision", "all"):
            report["collision"] = collision_proxy(
                ev, model, stats, run, bound["rerank"]["evaluate"]["batch_size"]
            )
        if args.kind in ("oracle-membership", "all"):
            report["oracle-membership"], arrays["oracle-membership"] = (
                oracle_membership_probe(bound, ev, model, stats)
            )
        reports[str(seed)], cohorts[seed] = report, arrays
    summary = {
        "split": args.split,
        "source_digest": source_digest(),
        "extension_digest": extension_digest(),
        "ablation": cfg["ablation"],
        "seeds": reports,
    }
    if args.kind in ("main-components", "all"):
        summary["paired_main_components"] = {
            kind: paired_probe_summary(
                np.mean(
                    [
                        v["main-components"]["full_ap"] - v["main-components"][kind]
                        for v in cohorts.values()
                    ],
                    axis=0,
                ),
                identities["case_types"],
                identities["album_components"],
            )
            for kind in COMPONENT_PROBES
        }
    if args.kind in ("membership-swap", "all"):
        delta = np.mean(
            [v["membership-swap"]["delta_ap"] for v in cohorts.values()], axis=0
        )
        eligible = np.logical_and.reduce(
            [v["membership-swap"]["swap_eligible"] for v in cohorts.values()]
        )
        masks = {"all": np.ones(len(delta), bool), "eligible-all-seeds": eligible}
        for case in np.unique(identities["case_types"]):
            masks[f"{case}/all"] = identities["case_types"] == case
            masks[f"{case}/eligible-all-seeds"] = (
                identities["case_types"] == case
            ) & eligible
        summary["paired_membership_swap"] = {
            name: paired_probe_summary(
                delta, identities["case_types"], identities["album_components"], use
            )
            for name, use in masks.items()
        }
    for kind, other, eligibility in (
        ("reassign-condition-rows", "perturbed_full_ap", None),
        ("oracle-membership", "oracle_full_ap", "full_id_eligible"),
    ):
        if args.kind in (kind, "all"):
            delta = np.mean(
                [v[kind]["full_ap"] - v[kind][other] for v in cohorts.values()], axis=0
            )
            mask = (
                None
                if eligibility is None
                else np.logical_and.reduce(
                    [v[kind][eligibility] for v in cohorts.values()]
                )
            )
            if kind == "oracle-membership":
                summary["paired_oracle_fixed"] = paired_probe_summary(
                    np.mean(
                        [
                            v[kind]["full_ap"] - v[kind]["fixed_shortlist_full_ap"]
                            for v in cohorts.values()
                        ],
                        axis=0,
                    ),
                    identities["case_types"],
                    identities["album_components"],
                    mask,
                )
            summary[f"paired_{kind}"] = paired_probe_summary(
                delta, identities["case_types"], identities["album_components"], mask
            )
    args.output.mkdir(parents=True)
    write_json(args.output / "report.json", summary)
    for seed, arrays in cohorts.items():
        for name, values in arrays.items():
            np.savez(
                args.output / f"{name}-seed-{seed}.npz", **{**identities, **values}
            )
    write_json(
        args.output / "manifest.json",
        {
            "format": "whoweave-val-probes-1",
            "source_digest": source_digest(),
            "extension_digest": extension_digest(),
            "artifacts": {
                p.name: sha256_file(p) for p in args.output.iterdir() if p.is_file()
            },
        },
    )
    print(json.dumps({"output": str(args.output), "seeds": len(reports)}))


if __name__ == "__main__":
    main()
