"""Audit the attainable ranking gain on an integrated, frozen D+A4 shortlist."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from rcr.common.data import load_rcr_data, required_identity_ids, split_samples
from rcr.common.io import sha256_file, write_json
from rcr.evaluation.evaluate import evaluate_retrieval_output, selection_metrics
from rcr.evaluation.metrics import average_precision
from rcr.evaluation.provenance import benchmark_metadata
from rcr.proposed.conditions import condition
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.scores import final_scores


def load_artifact(path, data):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    output = saved["output"]
    provenance = output["provenance"]
    split = provenance["split"]
    expected = benchmark_metadata(data, split, output)
    if any(provenance[k] != v for k, v in expected.items()):
        raise ValueError("baseline annotations, IDs or ordered gallery differ")
    labels = {s["sample_id"]: s for s in split_samples(data, split)}
    return output, saved["metrics"], [labels[q] for q in output["sample_ids"]]


def album_components(samples):
    parents = {}

    def root(album):
        while parents[album] != album:
            parents[album] = parents[parents[album]]
            album = parents[album]
        return album

    for sample in samples:
        albums = sorted(
            {
                image.split("_", 1)[0]
                for image in (
                    sample["query_image_id"],
                    sample["target_image_id"],
                    *sample["positive_image_ids"],
                )
            }
        )
        for album in albums:
            parents.setdefault(album, album)
        for album in albums[1:]:
            parents[root(album)] = root(albums[0])
    return np.array([root(s["query_image_id"].split("_", 1)[0]) for s in samples])


def paired_ci(differences, groups, *, draws=8000):
    """Bootstrap connected album components with each query's seeds paired."""
    differences = np.asarray(differences, dtype=np.float64)
    groups = np.asarray(groups)
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=differences)
    samples = np.random.default_rng(94).integers(
        0, len(counts), size=(draws, len(counts))
    )
    intervals = sums[samples].sum(1) / counts[samples].sum(1)
    return {
        "mean": float(differences.mean()),
        "ci95": np.quantile(intervals, (0.025, 0.975)).tolist(),
        "queries": len(differences),
        "album_components": len(counts),
        "draws": draws,
    }


def label_sets(data, output, samples):
    positions = {image: i for i, image in enumerate(output["gallery_ids"])}
    by_identity = {}
    for image, position in positions.items():
        for person in {
            box["identity_id"] for box in data.gt_head_boxes_by_image.get(image, [])
        }:
            by_identity.setdefault(person, set()).add(position)
    positives, same_id = [], []
    for sample in samples:
        positives.append({positions[p] for p in sample["positive_image_ids"]})
        people = [by_identity.get(i, set()) for i in required_identity_ids(sample)]
        same_id.append(
            set.intersection(*people) - {positions[sample["query_image_id"]]}
        )
    return positives, same_id


def shortlist_masks(output, full, same):
    candidates = output["coarse_topm"].tolist()
    return tuple(
        torch.tensor(
            [
                [candidate in accepted for candidate in row]
                for row, accepted in zip(candidates, labels, strict=True)
            ]
        )
        for labels in (full, same)
    )


def re_rank(output, readout, *, weight=None):
    recipe = output["score_config"]["recipe"]
    scores = final_scores(
        output["base_scores"],
        output["confidence"],
        readout,
        recipe["identity_weight"],
        recipe["context_weight"] if weight is None else weight,
    )
    ranks = rerank_topm(output["coarse_rankings"], output["coarse_topm"], scores)
    return {**output, "rankings": ranks, "final_scores": scores}


def measure(data, samples, output, labels):
    metrics = evaluate_retrieval_output(
        data, samples, output, split=output["provenance"]["split"]
    )
    full, same = labels
    for metrics_row, ranks, positives, ids in zip(
        metrics["per_query"], output["rankings"].tolist(), full, same, strict=True
    ):
        metrics_row["same_id_ap"] = average_precision(
            [i for i in ranks if i in ids], positives
        )
    return metrics


def summarize(metrics, indices=None):
    rows = metrics["per_query"]
    selected = rows if indices is None else [rows[i] for i in indices]
    if not selected:
        return {"queries": 0}
    cases = {}
    for case in sorted({row["case_type"] for row in selected}):
        group = [row for row in selected if row["case_type"] == case]
        cases[case] = {
            "queries": len(group),
            "full_map": fmean(r["full_ap"] for r in group),
        }
    return {
        "queries": len(selected),
        "full_map": fmean(r["full_ap"] for r in selected),
        "macro_full_map": fmean(case["full_map"] for case in cases.values()),
        "full_r1": fmean(r["full_r1"] for r in selected),
        "id_r1": fmean(r["id_r1"] for r in selected),
        "same_id_ap": fmean(r["same_id_ap"] for r in selected),
        "by_case": cases,
    }


def pair_diagnostics(output, mask, positive, same_id):
    """Catalog AP labels are used for diagnostics only, with no training output."""
    reasoner = output["h_bound"]
    no_context = re_rank(output, torch.zeros_like(reasoner))["final_scores"]
    final = output["final_scores"]
    caption = output["components"][..., 1]
    rows = []
    for i in range(len(mask)):
        pos = positive[i] & mask[i]
        neg = same_id[i] & ~positive[i] & mask[i]
        if not (pos.any() and neg.any()):
            rows.append(None)
            continue
        differences = {
            method: scores[i, pos][:, None] - scores[i, neg][None, :]
            for method, scores in (
                ("A4_H", reasoner),
                ("global_cosine", caption),
                ("context_off", no_context),
                ("A4_ranking", final),
            )
        }
        ap = {
            method: {
                "strict_accuracy": float(margins.gt(0).float().mean()),
                "tie_rate": float(margins.eq(0).float().mean()),
                "mean_margin": float(margins.mean()),
            }
            for method, margins in differences.items()
        }
        capacity = output["score_config"]["recipe"]["context_weight"] * (
            output["confidence"][i, pos][:, None]
            + output["confidence"][i, neg][None, :]
        )
        wrong = differences["context_off"].le(0)
        rows.append(
            {
                "pairs": int(wrong.numel()),
                "base_wrong": int(wrong.sum()),
                "base_wrong_outside_context_capacity": int(
                    (wrong & (differences["context_off"] + capacity <= 0)).sum()
                ),
                "H_correct_base_wrong": int((wrong & differences["A4_H"].gt(0)).sum()),
                "H_correct_final_wrong": int(
                    (differences["A4_H"].gt(0) & differences["A4_ranking"].le(0)).sum()
                ),
                "scores": ap,
            }
        )
    return rows


def subsets(samples):
    groups = {"all": list(range(len(samples)))}
    for index, sample in enumerate(samples):
        groups.setdefault(sample["case_type"], []).append(index)
        if sample["case_type"] != "RELATIONAL":
            continue
        parsed = condition(sample)
        tags = {edge.kind for edge in parsed.edges} if parsed else set()
        if tags & {
            "horizontal",
            "aside",
            "beside",
            "above",
            "below",
            "front",
            "behind",
        }:
            groups.setdefault("RELATIONAL_spatial_detected", []).append(index)
        if tags - {
            "horizontal",
            "aside",
            "beside",
            "above",
            "below",
            "front",
            "behind",
        }:
            groups.setdefault("RELATIONAL_non_spatial_detected", []).append(index)
        if not tags:
            groups.setdefault("RELATIONAL_no_parsed_edge", []).append(index)
    return groups


def one_run(output, baseline, data, samples):
    h = output["h_bound"]
    mask = output["context_support"] & output["confidence"].gt(0)
    expanded = output["complete_support"] & output["confidence"].gt(0)
    if not (expanded | ~mask).all():
        raise AssertionError("A4 support exceeds the frozen identity gate")
    assert torch.equal(
        re_rank(output, output["context_readout"])["rankings"], output["rankings"]
    )
    labels = label_sets(data, output, samples)
    full, same_id = shortlist_masks(output, *labels)
    ideal = full.float() * 2 - 1
    arms = {
        "A4": output["context_readout"],
        "context_off": torch.zeros_like(h),
        "oracle_A4_support": ideal * mask,
        "oracle_parser_ceiling": ideal * expanded,
        "oracle_same_id_only": torch.where(
            mask & same_id, ideal, output["context_readout"]
        ),
    }
    metrics = {
        name: measure(data, samples, re_rank(output, readout), labels)
        for name, readout in arms.items()
    }
    assert selection_metrics(metrics["A4"]) == selection_metrics(baseline)
    pairs = pair_diagnostics(output, mask, full, same_id)
    per_query = []
    for i, sample in enumerate(samples):
        out = {
            "sample_id": sample["sample_id"],
            "case": sample["case_type"],
            "selector_eligible": bool(output["selector_eligible"][i]),
            "parser": condition(sample) is not None,
            "positives": len(labels[0][i]),
            "positives_in_topm": int(full[i].sum()),
            "positive_A4_supported": int((full[i] & mask[i]).sum()),
            "positive_complete": int((full[i] & expanded[i]).sum()),
            "A4_candidates": int(mask[i].sum()),
            "complete_candidates": int(expanded[i].sum()),
            "saturated_candidates": int(
                (mask[i] & output["context_readout"][i].abs().ge(0.95)).sum()
            ),
            "saturated_positives": int(
                (mask[i] & full[i] & output["context_readout"][i].abs().ge(0.95)).sum()
            ),
            "pairs": pairs[i],
            "ap": {
                name: result["per_query"][i]["full_ap"]
                for name, result in metrics.items()
            },
        }
        per_query.append(out)
    groups = subsets(samples)
    groups["A4_supported_queries"] = [
        i for i, row in enumerate(per_query) if row["A4_candidates"]
    ]
    return {
        "seed": output["provenance"]["checkpoint_seed"],
        "support": {
            name: dict(
                sum(
                    (
                        Counter(
                            {
                                key: int(per_query[i][key])
                                for key in (
                                    "selector_eligible",
                                    "parser",
                                    "positives",
                                    "positives_in_topm",
                                    "positive_A4_supported",
                                    "positive_complete",
                                    "A4_candidates",
                                    "complete_candidates",
                                    "saturated_candidates",
                                    "saturated_positives",
                                )
                            }
                        )
                        for i in ids
                    ),
                    Counter(),
                )
            )
            for name, ids in groups.items()
        },
        "metrics": {
            name: {group: summarize(result, ids) for group, ids in groups.items()}
            for name, result in metrics.items()
        },
        "per_query": per_query,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--final-dir", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    data = load_rcr_data(args.final_dir)
    runs, identities = [], []
    for path in args.baseline:
        output, baseline, samples = load_artifact(path, data)
        identities.append(output["sample_ids"])
        result = one_run(output, baseline, data, samples)
        result["baseline_sha256"] = sha256_file(path)
        runs.append(result)
    if any(identities[0] != ids for ids in identities):
        raise ValueError("cannot pair different queries")
    groups = subsets(samples)
    clusters = album_components(samples)
    effects = {}
    for arm in runs[0]["metrics"]:
        if arm == "A4":
            continue
        changes = np.mean(
            [
                [row["ap"][arm] - row["ap"]["A4"] for row in run["per_query"]]
                for run in runs
            ],
            axis=0,
        )
        effects[arm] = {
            name: paired_ci(changes[ids], clusters[ids]) for name, ids in groups.items()
        }
    write_json(
        args.output,
        {
            "split": output["provenance"]["split"],
            "runs": runs,
            "paired_full_ap_vs_A4": effects,
        },
    )


if __name__ == "__main__":
    main()
