"""Verify AP with the official evaluator and compare paired album-level effects."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from prepare_mining import read

from rcr.common.data import load_rcr_data, split_fingerprint, split_samples
from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.evaluate import TopMSelectionEvaluator, selection_metrics


def paired_intervals(values, case, album, weights):
    index = np.unique(album, return_inverse=True)[1]
    masks = np.column_stack([case == name for name in CASE_TYPES])
    counts = np.zeros((index.max() + 1, len(CASE_TYPES)), dtype=np.int64)
    sums = np.zeros_like(counts, dtype=np.float64)
    np.add.at(counts, index, masks)
    np.add.at(sums, index, masks * values[:, None])
    weight = np.array([weights[name] for name in CASE_TYPES], dtype=float)
    weight /= weight.sum()

    def aggregate(totals, n):
        means = totals / n
        full_map = means @ weight
        macro = means.mean(1)
        return np.column_stack((full_map, macro, 0.5 * (full_map + macro), means))

    rng = np.random.default_rng(3081943)
    draws = []
    for _ in range(20):
        boot = rng.integers(len(counts), size=(1000, len(counts)))
        n = counts[boot].sum(1)
        usable = (n > 0).all(1)
        draws.append(aggregate(sums[boot[usable]].sum(1), n[usable]))
    point = aggregate(sums.sum(0, keepdims=True), counts.sum(0, keepdims=True))[0]
    bounds = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return point, bounds


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def analyze(folder, split):
    report = json.loads((folder / f"{split}.json").read_text())
    weights = report["val_case_weights"]
    systems = defaultdict(list)
    with (folder / f"{split}_per_query.csv").open() as stream:
        for record in csv.DictReader(stream):
            systems[record["system"]].append(record)
    for rows in systems.values():
        rows.sort(key=lambda r: r["sample"])
    canonical = systems["v11_archived"]
    if not all(
        [(r["sample"], r["case"], r["album"]) for r in rows]
        == [(r["sample"], r["case"], r["album"]) for r in canonical]
        for rows in systems.values()
    ):
        raise ValueError("Systems differ in evaluated queries or album grouping")
    case = np.array([r["case"] for r in canonical])
    album = np.array([r["album"] for r in canonical])
    finalists = [k for k in systems if k.startswith("v12_trained_seed")]

    def column(name, value):
        return np.array([float(item[value]) for item in systems[name]])

    averages = np.stack([column(k, "full_ap") for k in finalists]).mean(0)
    average_r1 = np.stack([column(k, "full_r1") for k in finalists]).mean(0)
    estimates, flips = [], []
    for name in [*finalists, "v12_mean_across_seeds"]:
        ap = column(name, "full_ap") if name in systems else averages
        for control in (
            "base_context_off",
            "v11_archived",
            "v11_bounded",
            "v12_archived",
            "v12_same_recipe_untrained",
            "v11_matched_seed0",
        ):
            if control not in systems:
                continue
            point, bounds = paired_intervals(
                ap - column(control, "full_ap"), case, album, weights
            )
            for k, value, low, high in zip(
                ("full_map", "macro", "checkpoint", *CASE_TYPES),
                point,
                bounds[0],
                bounds[1],
                strict=True,
            ):
                estimates.append(
                    dict(
                        system=name,
                        control=control,
                        metric=k,
                        delta=value,
                        ci_low=low,
                        ci_high=high,
                    )
                )
            if name not in systems and control in (
                "v11_bounded",
                "v12_archived",
                "v12_same_recipe_untrained",
            ):
                r1_point, r1_bounds = paired_intervals(
                    average_r1 - column(control, "full_r1"), case, album, weights
                )
                estimates.append(
                    dict(
                        system=name,
                        control=control,
                        metric="full_r1",
                        delta=r1_point[0],
                        ci_low=r1_bounds[0, 0],
                        ci_high=r1_bounds[1, 0],
                    )
                )
            if name in systems:
                hit = column(name, "full_r1") - column(control, "full_r1")
                for k in ("overall", *CASE_TYPES):
                    counts = Counter(hit if k == "overall" else hit[case == k])
                    flips.append(
                        dict(
                            system=name,
                            control=control,
                            case=k,
                            corrected=counts[1],
                            damaged=counts[-1],
                            equal=counts[0],
                        )
                    )
    write_csv(folder / f"{split}_paired_intervals.csv", estimates)
    write_csv(folder / f"{split}_top1_flips.csv", flips)


def verify_val(folder, repo, archive):
    data = load_rcr_data(repo / "dataset/data/final")
    samples = split_samples(data, "val")
    packed = read(folder / "val_shortlist_orders.pt")
    report = json.loads((folder / "val.json").read_text())
    source = read(archive / "selected/val/rankings.pt")
    if (
        packed["sample_ids"] != source["sample_ids"]
        or packed["sample_ids"] != [r["sample_id"] for r in samples]
        or report["protocol"]["val_sha256"] != split_fingerprint(data, "val")
    ):
        raise ValueError("The full VAL result belongs to a different query set")
    evaluator = TopMSelectionEvaluator(samples, source)
    recorded = []
    for name, order in packed["orders"].items():
        order = order.long()
        selected = selection_metrics(evaluator.evaluate(order))
        expected = report["metrics"][name]
        r1 = float(evaluator.positives.gather(1, order[:, :1]).double().mean())
        for a, b in (
            (selected["full_map"], expected["full_map"]),
            (selected["macro_full_map"], expected["macro"]),
            (selected["checkpoint_score"], expected["checkpoint"]),
            (r1, expected["full_r1"]),
        ):
            if abs(a - b) > 2e-7:
                raise ValueError(f"Official evaluator differs for {name}: {a} vs {b}")
        recorded.append(
            dict(system=name, **selected, full_r1=r1, **expected["by_case"])
        )
    write_csv(folder / "val_official.csv", recorded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--v12-run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    analyze(args.folder, "confirm")
    if (args.folder / "val.json").exists():
        if args.v12_run is None:
            raise ValueError("Pass the v12 archive to verify the full VAL ranking")
        verify_val(args.folder, args.repo, args.v12_run)
        analyze(args.folder, "val")
