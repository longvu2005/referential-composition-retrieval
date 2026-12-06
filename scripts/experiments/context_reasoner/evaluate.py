"""Evaluate semantic arms using the official evaluator and the frozen D+A4 base."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from rcr.common.data import load_rcr_data
from rcr.common.io import sha256_file, write_json
from rcr.evaluation.evaluate import TopMSelectionEvaluator, selection_metrics
from rcr.proposed.calibration import album_bucket, context_scale
from rcr.proposed.scores import context_readout, final_scores
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    paired_ci,
    re_rank,
    shortlist_masks,
    subsets,
    summarize,
)
from scripts.experiments.context_reasoner.scorer import ARMS, FEATURES, raw_scores

LAMBDA_GRID = (0.0, 0.36, 0.72, 1.08, 1.44)


def choice_scores(output, selector, same, raw, use, sigma, base_identity):
    recipe = output["score_config"]["recipe"]
    readout = context_readout(raw[..., 0], raw.mean(-1), use, sigma)[0]
    values = []
    for weight in LAMBDA_GRID:
        final = final_scores(
            output["base_scores"],
            output["confidence"],
            readout,
            recipe["identity_weight"],
            weight,
        )
        order = final.argsort(dim=1, descending=True, stable=True)
        id_r1 = same.gather(1, order[:, :1]).float().mean().item()
        values.append(
            {
                "weight": weight,
                "id_r1": id_r1,
                "id_guard": id_r1 + 1e-8 >= base_identity - 0.01,
                **selection_metrics(selector.evaluate(order)),
            }
        )
    return values


def common_scale(output):
    return output["score_config"]["calibration"]["context_scale"]


def calibration(train, train_rows, arm, learned):
    values = raw_scores(train["features"], arm, learned)
    components = album_components(train_rows)
    reserved = torch.tensor([album_bucket(str(album), 5) == 0 for album in components])
    support = (
        train["base_support"]
        if arm in ("A4", "geometry_only", "patch_unary")
        else train["expanded"]
    )
    sigma, queries = context_scale(values[reserved, :, 0], support[reserved], 4, 0.20)
    return {"sigma": sigma, "train_calibration_queries": queries}


def readout_scores(output, raw, support, scale, weight, *, unbound=False):
    mean = raw.mean(-1)
    ordered = mean if unbound else raw[..., 0]
    readout = context_readout(ordered, mean, support, scale)[0]
    return re_rank(output, readout, weight=weight)


def verified_scores(rows, arm, learned, all_reviews):
    results = {}
    qids = {row["sample_id"] for row in rows}
    for control in ("visual", "unbound", "visual_null", "text_only", "oracle"):
        margins = {}
        for row in rows:
            qid = row["sample_id"]
            if control == "oracle":
                if row["oracle"] is None:
                    continue
                feature = row["oracle"]["visual"]
            elif control == "unbound":
                feature = row["visual"]
            else:
                feature = row[control]
            raw = raw_scores(feature, arm, learned)
            scores = raw.mean(-1) if control == "unbound" else raw[:, 0]
            margins[qid] = float(scores[0] - scores[1])
        summary = {}
        for key, ids in (
            ("all", set(all_reviews)),
            ("common", {r["sample_id"] for r in rows if r["a4_pair_support"]}),
            ("pure_swap", {key for key, r in all_reviews.items() if r["pure_swap"]}),
            (
                "pure_swap_common",
                {
                    r["sample_id"]
                    for r in rows
                    if r["pure_swap"] and r["a4_pair_support"]
                },
            ),
            (
                "correct_source_and_target",
                {
                    r["sample_id"]
                    for r in rows
                    if r["correct_target"] and r["correct_source"]
                },
            ),
            (
                "predicate_supported",
                {r["sample_id"] for r in rows if r["predicate_pair_support"]},
            ),
        ):
            values = [margins.get(qid, 0.0) for qid in sorted(ids)]
            summary[key] = {
                "pairs": len(values),
                "observed": len(ids & margins.keys()),
                "correct": sum(x > 1e-6 for x in values),
                "wrong": sum(x < -1e-6 for x in values),
                "ties_or_missing": sum(abs(x) <= 1e-6 for x in values),
                "strict_accuracy": sum(x > 1e-6 for x in values) / max(len(values), 1),
            }
        results[control] = {"summary": summary, "margins": margins}
    results["predictable_targets"] = len(qids)
    return results


def catalog_accuracy(matrix, support, full, same):
    # Catalog complements are used only as an evaluator diagnostic.
    result = []
    for h, mask, pos, identities in zip(matrix, support, full, same, strict=True):
        yes = h[mask & pos]
        no = h[mask & identities & ~pos]
        if len(yes) and len(no):
            gap = yes[:, None] - no[None]
            result.append(
                {
                    "strict_accuracy": float(gap.gt(1e-6).float().mean()),
                    "tie_rate": float(gap.abs().le(1e-6).float().mean()),
                    "pairs": int(gap.numel()),
                }
            )
        else:
            result.append(None)
    return result


def score_seed(data, seed, path, train_path, packed, learned):
    output, old, samples = load_artifact(path, data)
    dev, train = packed["runs"][f"dev-{seed}"], packed["runs"][f"train-{seed}"]
    if dev["baseline_sha256"] != sha256_file(path) or train[
        "baseline_sha256"
    ] != sha256_file(train_path):
        raise ValueError("the scored candidates differ from the feature capture")
    _, _, train_rows = load_artifact(train_path, data)
    labels = label_sets(data, output, samples)
    full, same = shortlist_masks(output, *labels)
    selector = TopMSelectionEvaluator(samples, output)
    sigma = common_scale(output)
    weight = output["score_config"]["recipe"]["context_weight"]
    base_support, expanded = dev["base_support"], dev["expanded"]
    common_queries = base_support.any(1).nonzero().flatten().tolist()
    groups = subsets(samples)
    groups["common_support"] = common_queries
    outputs, metrics, report = {}, {}, {}
    features = dev["features"]
    arms = {
        name: spec
        for name, spec in ARMS.items()
        if (not name.startswith("atomic_") or packed.get("atomic_sha256"))
    }
    for arm in [*arms, *learned]:
        support = (
            base_support if arm in ("A4", "geometry_only", "patch_unary") else expanded
        )
        raw = raw_scores(features, arm, learned)
        if arm == "A4":
            raw = torch.stack(
                (output["h_bound"], 2 * output["h_unbound"] - output["h_bound"]), -1
            )
        common = readout_scores(output, raw, base_support, sigma, weight)
        candidate = (
            output
            if arm == "A4"
            else readout_scores(output, raw, support, sigma, weight)
        )
        metric = measure(data, samples, candidate, labels)
        common_metric = (
            metric
            if support.equal(base_support)
            else measure(data, samples, common, labels)
        )
        scale = calibration(train, train_rows, arm, learned)
        grid = choice_scores(
            output,
            selector,
            same,
            raw,
            support,
            scale["sigma"],
            old["overall"]["id_r1"],
        )
        metrics[arm] = metric
        outputs[arm] = candidate["rankings"]
        report[arm] = {
            "fixed_calibration": {
                group: summarize(metric, ids) for group, ids in groups.items()
            },
            "same_candidate_support": {
                group: summarize(common_metric, ids) for group, ids in groups.items()
            },
            "expanded_candidate_count": int((support & ~base_support).sum()),
            "train_scale": scale,
            "dev_weight_grid": grid,
            "verified": verified_scores(
                dev["verified_predicted"], arm, learned, packed["dev_reviews"]
            ),
            "catalog_pairwise_common": catalog_accuracy(
                raw[..., 0], base_support, full, same
            ),
        }
    controls = {
        "context_off": re_rank(output, torch.zeros_like(output["context_readout"])),
        "A4_unbound": readout_scores(
            output,
            raw_scores(features, "A4"),
            base_support,
            sigma,
            weight,
            unbound=True,
        ),
    }
    observable = dev["oracle_support"] & base_support
    gold = torch.where(observable[..., None, None], dev["oracle"], features)
    controls["A4_oracle_assignment"] = readout_scores(
        output, raw_scores(gold, "A4"), base_support, sigma, weight
    )
    for name, candidate in controls.items():
        metrics[name] = measure(data, samples, candidate, labels)
        outputs[name] = candidate["rankings"]
        report[name] = {
            "fixed_calibration": {
                group: summarize(metrics[name], ids) for group, ids in groups.items()
            },
        }
    return (
        report,
        metrics,
        outputs,
        {
            "oracle_observable": int(observable.sum()),
            "oracle_observable_positives": int((observable & full).sum()),
            "correctly_bound": int((observable & dev["correct_target"]).sum()),
            "correctly_bound_positives": int(
                (observable & dev["correct_target"] & full).sum()
            ),
            "oracle_observable_source_correct": int(
                (observable & dev["true_source"][:, None]).sum()
            ),
            "source_correct_queries": int(dev["true_source"].sum()),
        },
    )


def paired(metrics_by_seed, groups, clusters):
    names = set.intersection(*(set(m) for m in metrics_by_seed.values()))
    effects = {}
    for arm in sorted(names - {"A4"}):
        row = {}
        for key in ("full_ap", "same_id_ap", "id_r1", "full_r1"):
            by_seed = np.array(
                [
                    [
                        a[key] - b[key]
                        for a, b in zip(
                            results[arm]["per_query"],
                            results["A4"]["per_query"],
                            strict=True,
                        )
                    ]
                    for results in metrics_by_seed.values()
                ]
            )
            row[key] = {
                name: {
                    **paired_ci(by_seed[:, ids].mean(0), clusters[ids]),
                    "seed_means": by_seed[:, ids].mean(1).tolist(),
                }
                for name, ids in groups.items()
                if ids
            }
        effects[arm] = row
    return effects


def select(report):
    names = set.intersection(*(set(r) for r in report.values()))
    grid = []
    fixed = []
    for arm in sorted(names):
        rows = [r[arm] for r in report.values()]
        if "dev_weight_grid" not in rows[0]:
            continue
        full = [row["fixed_calibration"]["all"] for row in rows]
        floor = [
            r["A4"]["fixed_calibration"]["all"]["id_r1"] - 0.01 for r in report.values()
        ]
        fixed.append(
            {
                "arm": arm,
                "checkpoint_score": fmean(
                    (x["full_map"] + x["macro_full_map"]) * 0.5 for x in full
                ),
                "id_guard": all(
                    x["id_r1"] + 1e-8 >= y for x, y in zip(full, floor, strict=True)
                ),
            }
        )
        for i, weight in enumerate(LAMBDA_GRID):
            cells = [row["dev_weight_grid"][i] for row in rows]
            grid.append(
                {
                    "arm": arm,
                    "weight": weight,
                    "sigma": [row["train_scale"]["sigma"] for row in rows],
                    "checkpoint_score": fmean(c["checkpoint_score"] for c in cells),
                    "id_guard": all(c["id_guard"] for c in cells),
                }
            )
    return {
        "equal_calibration": sorted(
            fixed, key=lambda r: (r["id_guard"], r["checkpoint_score"]), reverse=True
        ),
        "train_scale_dev_weight": sorted(
            grid,
            key=lambda r: (r["id_guard"], r["checkpoint_score"], -r["weight"]),
            reverse=True,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("final-dir", "baseline-dir", "features", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--seed", type=int, nargs="+", default=[0, 21])
    parser.add_argument("--learned", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    torch.set_num_threads(3)
    data = load_rcr_data(args.final_dir)
    packed = torch.load(args.features, map_location="cpu", weights_only=True)
    if packed["features"] != FEATURES[: len(packed["features"])]:
        raise ValueError("feature layout differs")
    if len(packed["features"]) < len(FEATURES):
        for run in packed["runs"].values():
            for field in ("features", "oracle"):
                if run[field] is not None:
                    run[field] = torch.nn.functional.pad(
                        run[field], (0, len(FEATURES) - len(packed["features"]))
                    )
            for row in run["verified_predicted"]:
                for field in ("visual", "visual_null", "text_only"):
                    row[field] = torch.nn.functional.pad(
                        row[field], (0, len(FEATURES) - len(packed["features"]))
                    )
                if row["oracle"] is not None:
                    row["oracle"]["visual"] = torch.nn.functional.pad(
                        row["oracle"]["visual"],
                        (0, len(FEATURES) - len(packed["features"])),
                    )
    weights = {}
    for path in args.learned:
        value = torch.load(path, map_location="cpu", weights_only=True)
        if value["features"] != FEATURES[: len(value["features"])]:
            raise ValueError("learned weights use another feature layout")
        for seed, arms in value["weights"].items():
            weights[seed] = {
                arm: torch.nn.functional.pad(coef, (0, len(FEATURES) - len(coef)))
                for arm, coef in arms.items()
            }
    report, metrics, rankings, binding = {}, {}, {}, {}
    for seed in args.seed:
        path = args.baseline_dir / f"dev-{seed}.pt"
        train_path = args.baseline_dir / f"train-{seed}.pt"
        result = score_seed(data, seed, path, train_path, packed, weights.get(seed, {}))
        report[seed], metrics[seed], rankings[seed], binding[seed] = result
    _, _, samples = load_artifact(path, data)
    masks = [packed["runs"][f"dev-{seed}"]["base_support"] for seed in args.seed]
    groups = subsets(samples)
    groups["common_support"] = (
        torch.stack(masks).all(0).any(1).nonzero().flatten().tolist()
    )
    comparisons = paired(metrics, groups, album_components(samples))
    selection = select(report)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(
        args.out / "report.json",
        {
            "seeds": args.seed,
            "arms": report,
            "paired_vs_A4": comparisons,
            "selection": selection,
            "oracle_assignment": binding,
            "grid": list(LAMBDA_GRID),
            "arms_weights": ARMS,
            "features_sha256": sha256_file(args.features),
            "learned_sha256": {str(path): sha256_file(path) for path in args.learned},
            "baselines_sha256": {
                str(seed): packed["runs"][f"dev-{seed}"]["baseline_sha256"]
                for seed in args.seed
            },
        },
    )
    write_json(args.out / "metrics.json", metrics)
    torch.save(rankings, args.out / "rankings.pt")
    print(json.dumps(selection["equal_calibration"][:6]), flush=True)


if __name__ == "__main__":
    main()
