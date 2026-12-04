"""Verify full-gallery rankings and estimate paired album-bootstrap effects."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from summarize import paired_intervals, verify_val, write_csv
from train_pilot import summary

from rcr.common.data import load_rcr_data, split_samples
from rcr.dataset.cases import CASE_TYPES


def load_records(path):
    systems = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            for key in ("full_ap", "full_r1", "id_r1", "same_id_error"):
                row[key] = float(row[key])
            systems[row["system"]].append(row)

    def keys(r):
        return r["sample"], r["album"], r["case"]

    expected = [keys(r) for r in systems["v11_bounded"]]
    if any([keys(r) for r in rows] != expected for rows in systems.values()):
        raise ValueError("Systems have different query or album order")
    return systems


def combine(systems, lock):
    groups = defaultdict(list)
    for entry in lock["selected"]:
        groups[entry["arm"]["name"]].append(entry["system"])
    combined = {}
    for key, names in groups.items():
        combined[key] = [
            {
                **rows[0],
                **{
                    field: float(np.mean([r[field] for r in rows]))
                    for field in ("full_ap", "full_r1", "id_r1", "same_id_error")
                },
            }
            for rows in zip(*(systems[name] for name in names), strict=True)
        ]
    return combined


def run(folder, repo, v12_run):
    torch.set_num_threads(2)
    lock = json.loads((folder / "selection.json").read_text())
    val = json.loads((folder / "val.json").read_text())
    weights = val["val_case_weights"]
    verify_val(folder, repo, v12_run)
    all_val = load_records(folder / "val_per_query.csv")
    exclude = set(lock["dev_albums"])
    cohorts = {
        "dev": load_records(folder / "dev_per_query.csv"),
        "confirm": load_records(folder / "confirm_per_query.csv"),
        "val_excluding_dev_albums": {
            name: [r for r in rows if r["album"] not in exclude]
            for name, rows in all_val.items()
        },
        "val": all_val,
    }
    primary = lock["primary"]
    gated = {}
    if primary == "subjects_reciprocal":
        samples = split_samples(load_rcr_data(repo / "dataset/data/final"), "val")
        two = {r["sample_id"] for r in samples if len(r["subjects"]) == 2}
        gated = {
            f"two_subject_readout_seed{r['seed']}": r["system"]
            for r in lock["selected"]
            if r["arm"]["name"] == primary
        }
        for systems in cohorts.values():
            base = systems["v11_bounded"]
            for name, source in gated.items():
                systems[name] = [
                    candidate if old["sample"] in two else old
                    for candidate, old in zip(systems[source], base, strict=True)
                ]
    estimates, metrics, flips = [], [], []
    for cohort, systems in cohorts.items():
        base = systems["v11_bounded"]
        cases = np.array([r["case"] for r in base])
        albums = np.array([r["album"] for r in base])
        means = combine(systems, lock)
        if gated:
            gate_trials = [
                dict(system=name, arm={"name": "two_subject_readout"}) for name in gated
            ]
            means.update(combine(systems, dict(selected=gate_trials)))
        for name, rows in {**means, **systems}.items():
            report = summary(rows, weights)
            metrics.append(
                dict(
                    cohort=cohort,
                    system=name,
                    queries=len(rows),
                    albums=len(set(albums)),
                    full_map=report["full_map"],
                    macro=report["macro"],
                    checkpoint=report["checkpoint"],
                    full_r1=report["full_r1"],
                    **report["by_case"],
                )
            )
        pairs = [(key, "v11_bounded") for key in means] + [
            ("v12_single_model", "v12_bounded"),
            ("subjects", "cls"),
            ("subjects_reciprocal", "subjects"),
            ("cls_reciprocal", "cls"),
            ("early_subjects", "subjects"),
            ("relation_geometry", "two_subject_scores"),
            ("relation_union", "relation_geometry"),
        ]
        if cohort == "dev":
            continue
        lookup = {**means, **systems}
        for name, control in pairs:
            if name not in lookup or control not in lookup:
                continue
            for metric, field in (("ap", "full_ap"), ("r1", "full_r1")):
                delta = np.array(
                    [
                        r[field] - s[field]
                        for r, s in zip(lookup[name], lookup[control], strict=True)
                    ]
                )
                point, bounds = paired_intervals(delta, cases, albums, weights)
                names = ("full_map", "macro", "checkpoint", *CASE_TYPES)
                if metric == "r1":
                    names = ("full_r1",)
                for i, label in enumerate(names):
                    estimates.append(
                        dict(
                            cohort=cohort,
                            system=name,
                            control=control,
                            metric=label,
                            delta=point[i],
                            ci_low=bounds[0, i],
                            ci_high=bounds[1, i],
                        )
                    )
        for name in [*(entry["system"] for entry in lock["selected"]), *gated]:
            corrected = Counter(
                int(r["full_r1"] - s["full_r1"])
                for r, s in zip(systems[name], base, strict=True)
            )
            flips.append(
                dict(
                    cohort=cohort,
                    system=name,
                    corrected=corrected[1],
                    damaged=corrected[-1],
                    equal=corrected[0],
                )
            )
    write_csv(folder / "summary.csv", metrics)
    write_csv(folder / "paired.csv", estimates)
    write_csv(folder / "top1_flips.csv", flips)
    print(
        f"DEV selected {primary}. Verified {len(all_val['v11_bounded'])} VAL queries."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--v12-run", type=Path, required=True)
    args = parser.parse_args()
    run(args.folder, args.repo, args.v12_run)
