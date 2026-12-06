"""Build the leaderboard and paired scientific summaries from immutable runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from rcr.common.data import load_rcr_data, split_samples
from rcr.common.io import sha256_file, write_json
from scripts.experiments.context_reasoner.diagnose import album_components, paired_ci


def read(path):
    return json.loads(path.read_text())


def sample_order(data, per_query):
    projected = {row["sample_id"]: row for row in split_samples(data, "val")}
    return [projected[row["sample_id"]] for row in per_query]


def paired_macro(differences, cases, groups):
    """Resample albums and retain draws covering every evaluated case."""
    _, cluster = np.unique(groups, return_inverse=True)
    n = max(cluster) + 1
    draws = np.random.default_rng(94).integers(0, n, size=(8000, n))
    estimates = []
    points = []
    for case in sorted(set(cases)):
        use = cases == case
        spread = np.bincount(cluster[use], weights=differences[use], minlength=n)
        count = np.bincount(cluster[use], minlength=n)
        denominator = count[draws].sum(1)
        estimates.append(
            np.divide(
                spread[draws].sum(1),
                denominator,
                out=np.full(8000, np.nan),
                where=denominator > 0,
            )
        )
        points.append(float(differences[use].mean()))
    mean = np.mean(estimates, axis=0)
    valid = mean[np.isfinite(mean)]
    return {
        "mean": fmean(points),
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist(),
        "valid_draws": len(valid),
        "album_components": int(n),
    }


def role_effect(arms, champion, samples, reviews):
    ids = [
        i
        for i, row in enumerate(samples)
        if reviews.get(row["sample_id"], {}).get("pure_swap")
    ]
    if not ids:
        return {}
    keys = [samples[i]["sample_id"] for i in ids]
    results = []
    for seed, records in arms.items():
        scores = [records[name]["visual"]["margins"] for name in (champion, "A4")]
        new, base = [np.array([m.get(key, 0) > 1e-6 for key in keys]) for m in scores]
        results.append(
            {
                "seed": int(seed),
                "candidate_correct": int(new.sum()),
                "A4_correct": int(base.sum()),
                "difference": new.astype(float) - base,
            }
        )
    ci = paired_ci(
        np.mean([row["difference"] for row in results], axis=0),
        album_components(samples)[ids],
    )
    return {
        "pairs": len(ids),
        "paired": ci,
        "by_seed": [
            {k: v for k, v in row.items() if k != "difference"} for row in results
        ],
    }


def cohort_summary(dataset, metrics, summaries, effects, reviews, mechanisms, champion):
    seed_rows = list(metrics.values())
    samples = sample_order(dataset, seed_rows[0]["A4"]["per_query"])
    groups = album_components(samples)
    cases = np.array([r["case_type"] for r in samples])
    deltas = np.mean(
        [
            [
                a["full_ap"] - b["full_ap"]
                for a, b in zip(
                    arms[champion]["per_query"], arms["A4"]["per_query"], strict=True
                )
            ]
            for arms in seed_rows
        ],
        axis=0,
    )
    return {
        "query_count": len(samples),
        "macro_full_map": paired_macro(deltas, cases, groups),
        "role_swap": role_effect(mechanisms, champion, samples, reviews),
        "paired": {name: value for name, value in effects[champion].items()},
        "seed_metrics": {
            seed: {
                arm: per_arm["all"]
                for arm, per_arm in arms.items()
                if arm in (champion, "A4", "native_roles", "context_off")
            }
            for seed, arms in summaries.items()
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "dev", "confirm", "extra"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    args = cli.parse_args()
    root = args.run
    lock = read(root / "selection-lock.json")
    champion = lock["selected"]["arm"]
    dev = read(root / "atomic-pilot/report.json")
    diag = read(root / "held-diagnostic/report.json")
    return_rows = []
    out = {}
    for cohort, data_dir in (
        ("dev", args.dev),
        ("confirm", args.confirm),
        ("extra", args.extra),
    ):
        if cohort == "dev":
            metrics = read(root / "atomic-pilot/metrics.json")
            summaries = {
                seed: {arm: values["fixed_calibration"] for arm, values in arms.items()}
                for seed, arms in dev["arms"].items()
            }
            effects = dev["paired_vs_A4"]
            reviews = {
                r["sample_id"]: r
                for r in read(root / "supervision.json")["dev_examples"]
            }
            mechanisms = {
                k: {a: v["verified"] for a, v in arms.items() if "verified" in v}
                for k, arms in dev["arms"].items()
            }
        else:
            held = diag["cohorts"][cohort]
            metrics, summaries, effects = (
                held["metrics"],
                held["summaries"],
                held["paired_vs_A4"],
            )
            reviews = read(root / "held-request.json")["reviews"]
            mechanisms = {seed: v["verified"] for seed, v in held["mechanism"].items()}
        out[cohort] = cohort_summary(
            load_rcr_data(data_dir),
            metrics,
            summaries,
            effects,
            reviews,
            mechanisms,
            champion,
        )
        for seed, arms in summaries.items():
            for arm, values in arms.items():
                v = values["all"]
                return_rows.append(
                    {
                        "cohort": cohort,
                        "seed": int(seed),
                        "arm": arm,
                        "queries": v["queries"],
                        **{
                            k: v[k]
                            for k in (
                                "full_map",
                                "macro_full_map",
                                "full_r1",
                                "id_r1",
                                "same_id_ap",
                            )
                        },
                        **{
                            k: v["by_case"][k]["full_map"]
                            for k in ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")
                        },
                        "spatial_full_map": values["RELATIONAL_spatial_detected"][
                            "full_map"
                        ],
                        "non_spatial_full_map": values[
                            "RELATIONAL_non_spatial_detected"
                        ]["full_map"],
                    }
                )
    with (root / "leaderboard.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(return_rows[0]))
        writer.writeheader()
        writer.writerows(return_rows)
    write_json(
        root / "scientific-summary.json",
        {
            "status": "BLOCKED_DATA",
            "champion": champion,
            "comparisons": out,
            "dev_lock_sha256": sha256_file(root / "selection-lock.json"),
            "official_test_runs": 0,
        },
    )


if __name__ == "__main__":
    main()
