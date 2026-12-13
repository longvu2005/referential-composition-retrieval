"""Compare paired VAL result bundles on full and affected public populations."""

import argparse
import json
from pathlib import Path

import numpy as np

from rcr.common.io import sha256_file, write_json
from rcr.whoweave.rerank.probes import paired_probe_summary
from rcr.whoweave.rerank.results import _aligned, _load_group, _same_pipeline


def compare(main_results, variant_results, population_probes):
    main_meta, main = _load_group(main_results)
    other_meta, other = _load_group(variant_results)
    if any(m["split"] != "val" for m in [*main_meta, *other_meta]):
        raise PermissionError("control comparison is VAL-only")
    if {m["fit_seed"] for m in main_meta} != {0, 7, 21} or {
        m["fit_seed"] for m in other_meta
    } != {0, 7, 21}:
        raise ValueError("paired controls require all three fit seeds 0,7,21")
    other_by_seed = {
        m["fit_seed"]: (m, q) for m, q in zip(other_meta, other, strict=True)
    }
    probe_manifest = json.loads((population_probes / "manifest.json").read_text())
    for name, digest in probe_manifest["artifacts"].items():
        if sha256_file(population_probes / name) != digest:
            raise ValueError("population probe content changed")
    probe_report = json.loads((population_probes / "report.json").read_text())
    aligned_main, aligned_other, masks = [], [], []
    reference = main[0]
    for manifest, query in zip(main_meta, main, strict=True):
        seed = manifest["fit_seed"]
        alt_meta, alt = other_by_seed[seed]
        _same_pipeline(manifest, alt_meta, same_split=True)
        if (
            probe_report["seeds"][str(seed)]["checkpoint_sha256"]
            != manifest["reranker_checkpoint_sha256"]
        ):
            raise ValueError("population probe uses another selected checkpoint")
        with np.load(
            population_probes / f"membership-swap-seed-{seed}.npz", allow_pickle=False
        ) as stored:
            probe = dict(stored)
        probe["split"] = np.array("val")
        probe = _aligned(reference, probe)
        main_query = _aligned(reference, query)
        if not np.array_equal(probe["full_ap"], main_query["full_ap"]):
            raise ValueError("probe and official Full AP differ")
        masks.append(
            {
                key: probe[key]
                for key in ("unequal_members", "empty_subject", "missing_sentence")
            }
        )
        aligned_main.append(main_query["full_ap"])
        aligned_other.append(_aligned(reference, alt)["full_ap"])
    differences = np.asarray(aligned_other) - np.asarray(aligned_main)
    delta = differences.mean(0)
    # Public membership varies with training seed. Retain any query affected in
    # at least one seed; always average its three paired deltas before bootstrap.
    populations = {"all": np.ones(len(delta), bool)}
    populations.update(
        {key: np.logical_or.reduce([m[key] for m in masks]) for key in masks[0]}
    )
    cases = reference["case_types"]
    for case in ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL"):
        populations[f"{case}/all"] = cases == case
        for key in masks[0]:
            populations[f"{case}/{key}"] = (cases == case) & populations[key]
    reports = {}
    for name, use in populations.items():
        report = paired_probe_summary(delta, cases, reference["album_components"], use)
        per_seed = 100 * differences[:, use].mean(1) if use.any() else None
        report["seed_delta_points"] = (
            per_seed.tolist() if per_seed is not None else None
        )
        report["training_seed_sample_sd"] = (
            float(per_seed.std(ddof=1)) if per_seed is not None else None
        )
        reports[name] = report
    return {
        "split": "val",
        "direction": "variant - main",
        "fit_seeds": [m["fit_seed"] for m in main_meta],
        "affected_population": "any of the three paired seeds",
        "ablation": other_meta[0]["ablation"],
        "populations": reports,
        "per_seed_coverage": [
            {
                "fit_seed": manifest["fit_seed"],
                "queries": len(reference["sample_ids"]),
                "counts": {k: int(v.sum()) for k, v in row.items()},
                "rates": {k: float(v.mean()) for k, v in row.items()},
            }
            for manifest, row in zip(main_meta, masks, strict=True)
        ],
        "equivalence_margin": None,
        "decision": "owner decision; no automatic main change",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-results", type=Path, required=True)
    parser.add_argument("--variant-results", type=Path, required=True)
    parser.add_argument("--population-probes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("use a fresh comparison output")
    report = compare(args.main_results, args.variant_results, args.population_probes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
