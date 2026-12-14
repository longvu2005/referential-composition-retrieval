"""Read signed paper bundles and write split-specific tables without fitting."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rcr.common.config import load_config
from rcr.common.io import atomic_write_text, sha256_file, write_json
from rcr.common.official import (
    method_config,
    official_methods,
    verify_official_manifest,
)
from rcr.common.protocol import pipeline_seeds
from rcr.common.provenance import source_digest
from rcr.evaluation.statistics import album_bootstrap
from rcr.whoweave.grounding.paper import ARMS, folder
from rcr.whoweave.rerank.results import (
    _aligned,
    _load_group,
    _same_pipeline,
    fit_seed_directory,
    metric_values,
)

GROUND = {
    "aligned_subject_mean_f1": "selection_subjects",
    "full_identity_f1": "full_identity_subjects",
    "full_identity_exact": "full_identity_subjects",
    "identity_recall_all_queries": "gt_ids",
    "aligned_identity_coverage": "gt_ids",
    "all_identities_aligned_query_rate": "queries",
    "cross_subject_assignment_rate": "subjects",
}


def weighted_interval(delta, weights, albums):
    _, ids = np.unique(albums, return_inverse=True)
    sums = np.bincount(ids, weights=delta * weights)
    counts = np.bincount(ids, weights=weights)
    draws = np.random.default_rng(94).integers(len(counts), size=(8000, len(counts)))
    den = counts[draws].sum(1)
    use = den > 0
    diff = sums[draws].sum(1)[use] / den[use]
    return dict(
        delta_points=100 * float(sums.sum() / counts.sum()),
        ci95=(100 * np.quantile(diff, [0.025, 0.975])).tolist(),
        valid_draws=int(use.sum()),
    )


def stats(rows):
    if len(rows) != 3:
        raise ValueError("three seeds required")
    summary = {}
    for k in rows[0]:
        if all(r.get(k) is not None for r in rows):
            x = [r[k] for r in rows]
            summary[k] = dict(mean=float(np.mean(x)), sd=float(np.std(x, ddof=1)))
    return summary


def failures(query):
    missed = query["candidate_recall"] == 0
    correct = query["full_r1"] == 1
    wrong_id = query["id_r1"] == 0
    labels = np.select(
        [missed, correct, wrong_id],
        ["missed", "success", "wrong_ID"],
        default="ID_only",
    )
    return {
        str(case): {
            name: int(np.sum((labels == name) & mask))
            for name in ("missed", "success", "wrong_ID", "ID_only")
        }
        for case, mask in [
            ("all", np.ones(len(labels), bool)),
            *(
                (case, case == query["case_types"])
                for case in np.unique(query["case_types"])
            ),
        ]
    }


def compare(reference, other, mask=None):
    if mask is None:
        mask = np.ones(len(reference[0]["sample_ids"]), bool)
    delta = np.mean(
        [b["full_ap"] - a["full_ap"] for a, b in zip(reference, other, strict=True)],
        axis=0,
    )
    return album_bootstrap(
        delta[mask],
        reference[0]["case_types"][mask],
        reference[0]["album_components"][mask],
    )


def collect(cfg, split):
    if split == "test":
        verify_official_manifest(cfg)
    elif split != "val":
        raise ValueError("expected VAL or TEST")
    seeds = pipeline_seeds(cfg)
    root = Path(cfg["pipeline"]["results_root"])
    report = {
        "split": split,
        "source": source_digest(),
        "retrieval": {},
        "grounding": {},
        "probes": {},
        "seeds": seeds,
        "manifests": {},
    }
    reference = None

    def record(name, queries, cost=None):
        rows = [metric_values(q, q["case_types"], reporting=True) for q in queries]
        entry = {
            "seeds": rows,
            "summary": stats(rows),
            "failure_counts": [failures(q) for q in queries],
            "cost": cost,
        }
        if name != "main":
            entry["minus_main"] = compare(reference, queries)
            entry["paired_by_seed"] = [
                compare([a], [b]) for a, b in zip(reference, queries, strict=True)
            ]
        report["retrieval"][name] = entry

    for method in official_methods():
        arm = None if method == "main" else method
        directory = fit_seed_directory(root, arm, split, seeds[0]).parent
        manifests, queries = _load_group(directory)
        if method == "main":
            main_manifests = manifests
            reference = [_aligned(queries[0], q) for q in queries]
        queries = [_aligned(reference[0], q) for q in queries]
        costs = []
        for seed, main, manifest in zip(seeds, main_manifests, manifests, strict=True):
            _same_pipeline(main, manifest, same_split=True)
            output = Path(method_config(cfg, seed, method)["rerank"]["output_dir"])
            checkpoint = sha256_file(output / f"seed-{seed}.pt")
            if (
                manifest["source_digest"] != source_digest()
                or manifest["reranker_checkpoint_sha256"] != checkpoint
                or manifest["ablation"] != arm
            ):
                raise ValueError("unexpected evaluation checkpoint/source")
            cost = json.loads((output / f"{split}-cost.json").read_text())
            if cost["checkpoint"] != checkpoint:
                raise ValueError("cost belongs to another checkpoint")
            history = json.loads((output / "history.json").read_text())
            cost["train_loop_seconds"] = sum(r["seconds"] for r in history)
            costs.append(cost)
            path = directory / f"seed-{seed}" / "manifest.json"
            report["manifests"][str(path)] = sha256_file(path)
        record(method, queries, costs)
        if method == "main":
            record(
                "S_init",
                [
                    {
                        **{
                            k: q[k]
                            for k in (
                                "case_types",
                                "album_components",
                                "sample_ids",
                                "candidate_recall",
                                "candidate_success_at_k",
                                "has_id_negative",
                            )
                        },
                        **{k[8:]: v for k, v in q.items() if k.startswith("initial_")},
                    }
                    for q in queries
                ],
            )
            for k in (100, 250):
                if manifests[0]["shortlist_size"] <= k:
                    continue
                if any(f"k{k}_full_ap" not in q for q in queries):
                    raise ValueError("missing fixed K sweep")
                record(
                    f"main K={k}",
                    [
                        {
                            **q,
                            **{
                                key[len(f"k{k}_") :]: v
                                for key, v in q.items()
                                if key.startswith(f"k{k}_")
                            },
                        }
                        for q in queries
                    ],
                )
        for perturbation in ("reassigned", "membership_swap"):
            key = perturbation + "_full_ap"
            if key not in queries[0]:
                continue
            use = (
                np.logical_and.reduce([q["swap_eligible"] for q in queries])
                if perturbation == "membership_swap"
                else None
            )
            perturbed = [{**q, "full_ap": q[key]} for q in queries]
            report["probes"][method + " minus " + perturbation] = compare(
                perturbed, queries, use
            )
    if split == "val":
        oracle = []
        for seed in seeds:
            path = root / "oracle-val" / f"oracle-membership-seed-{seed}.npz"
            q = _aligned(
                reference[0],
                {**dict(np.load(path, allow_pickle=False)), "split": np.asarray("val")},
            )
            if not np.array_equal(q["full_ap"], reference[len(oracle)]["full_ap"]):
                raise ValueError("oracle and main baseline AP disagree")
            oracle.append(q)
        for key in ("fixed_shortlist_full_ap", "oracle_full_ap"):
            report["probes"]["main minus " + key] = compare(
                [{**q, "full_ap": q[key]} for q in oracle],
                reference,
                np.logical_and.reduce([q["full_id_eligible"] for q in oracle]),
            )
    for arm in (None, *ARMS):
        rows, values = [], []
        for seed in seeds:
            dest = root / "grounding" / (arm or "main") / split / f"seed-{seed}"
            path = dest / "manifest.json"
            report["manifests"][str(path)] = sha256_file(path)
            manifest = json.loads(path.read_text())
            model = (
                folder(method_config(cfg, seed, "main"), arm) / "reference-grounder.pt"
            )
            if (
                manifest["fit_seed"] != seed
                or manifest["split"] != split
                or manifest["arm"] != arm
                or manifest["source_digest"] != source_digest()
                or manifest["checkpoint"] != sha256_file(model)
                or any(
                    sha256_file(dest / k) != manifest["artifacts"][k]
                    for k in ("per-query.npz", "metrics.json")
                )
            ):
                raise ValueError("grounding provenance mismatch")
            q = _aligned(
                reference[0],
                {
                    **dict(np.load(dest / "per-query.npz", allow_pickle=False)),
                    "split": np.asarray(split),
                },
            )
            rows.append(q)
            values.append(
                {
                    k: 100 * float(np.average(q[k], weights=q[w]))
                    for k, w in GROUND.items()
                }
            )
        if not arm:
            base = rows
        entry = {"seeds": values, "summary": stats(values), "minus_main": {}}
        for key, w in GROUND.items():
            if any(not np.array_equal(q[w], base[0][w]) for q in base + rows):
                raise ValueError("grounding population differs")
            if arm:
                delta = np.mean(
                    [b[key] - a[key] for a, b in zip(base, rows, strict=True)], axis=0
                )
                entry["minus_main"][key] = weighted_interval(
                    delta, base[0][w], base[0]["album_components"]
                )
        report["grounding"][arm or "main"] = entry
    return report


def render(report):
    lines = [
        f"# WhoWeave · {report['split'].upper()}",
        "",
        "Percent. Fit seeds 0, 7 and 21. Sample SD uses ddof=1. "
        "Intervals condition on these runs and resample albums 8,000 "
        "times. Historical TEST exposures are documented in "
        "docs/whoweave_test_history.md.",
        "",
    ]

    def table(header):
        lines.extend(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)])

    def interval(d):
        if d.get("ci95") is None:
            return "n/a"
        lo, hi = d["ci95"]
        return f"{d['delta_points']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    for key, columns in (
        (
            "retrieval",
            [
                "full_map",
                "macro_full_map",
                "INDIVIDUAL",
                "GROUP",
                "DUAL",
                "RELATIONAL",
                "id_filtered_full_map",
                "id_r1",
                "candidate_recall",
            ],
        ),
        ("grounding", list(GROUND)),
    ):
        lines.extend(["## " + key.title(), ""])
        table(["Method", "Seed", *columns])
        for method, data in report[key].items():
            for seed, r in zip(report["seeds"], data["seeds"], strict=True):
                lines.append(
                    f"| {method} | {seed} | "
                    + " | ".join(f"{r[c]:.3f}" for c in columns)
                    + " |"
                )
            lines.append(
                f"| {method} | mean ± SD | "
                + " | ".join(
                    f"{data['summary'][c]['mean']:.3f} ± {data['summary'][c]['sd']:.3f}"
                    for c in columns
                )
                + " |"
            )
        lines.extend(["", "### Paired differences from main with 95% intervals", ""])
        table(["Method", *columns[:6]])
        for method, data in report[key].items():
            if method == "main":
                continue
            d = data["minus_main"]
            parts = (
                [d, d["macro"], *[d["by_case"][c] for c in columns[2:6]]]
                if key == "retrieval"
                else [d[c] for c in columns[:6]]
            )
            lines.append(f"| {method} | " + " | ".join(map(interval, parts)) + " |")
        lines.append("")
    lines.extend(
        [
            "## Fixed checkpoint sensitivity",
            "",
            "Swap uses queries eligible in all seeds. Oracle uses fully "
            "aligned reference identities. Sensitivity does not establish "
            "role correctness.",
            "",
        ]
    )
    table(["Original minus perturbation", "n", "Full", "Macro", "DUAL"])
    for name, d in report["probes"].items():
        lines.append(
            f"| {name} | {d['n']} | {interval(d)} | "
            f"{interval(d['macro'])} | {interval(d['by_case']['DUAL'])} |"
        )
    lines.extend(
        [
            "",
            "## Cost and rank-one errors",
            "",
            "Scoring includes the frozen Top-500 prefix only. Failure "
            "counts below are seed means. Prefix misses take priority over "
            "rank-one categories.",
            "",
        ]
    )
    table(
        [
            "Method",
            "Train loop s",
            "Scoring s",
            "Peak MiB",
            "Trainable",
            "Miss",
            "Wrong ID",
            "ID only",
            "Success",
        ]
    )
    for name, data in report["retrieval"].items():
        costs = data["cost"]
        row = [
            f"{np.mean([x[k] for x in costs]) / scale:.2f}"
            if costs and costs[0][k] is not None
            else "—"
            for k, scale in (
                ("train_loop_seconds", 1),
                ("seconds", 1),
                ("peak_bytes", 2**20),
                ("trainable_parameters", 1),
            )
        ]
        row.extend(
            f"{np.mean([v['all'][k] for v in data['failure_counts']]):.1f}"
            for k in ("missed", "wrong_ID", "ID_only", "success")
        )
        lines.append("| " + " | ".join([name, *row]) + " |")
    lines.extend(["", "## Evidence by comparison", ""])
    for name, data in report["retrieval"].items():
        if name == "main":
            continue
        d = data["minus_main"]
        paired = data["paired_by_seed"]

        def consistent(bounds, sign):
            ci = bounds.get("ci95")
            return ci and min(sign * t for t in ci) > 0

        finding = "inconclusive"
        for sign, label in ((1, "higher than main"), (-1, "lower than main")):
            if (
                consistent(d, sign)
                and consistent(d["macro"], sign)
                and all(
                    sign * row["delta_points"] > 0
                    and sign * row["macro"]["delta_points"] > 0
                    for row in paired
                )
            ):
                finding = label
        lines.append(f"- {name} is {finding} across the two primary endpoints.")
    lines.extend(
        [
            "",
            "Independent pooling changes encoder capacity. Unbound pooling "
            "changes cost and the number of max candidates. K replays reuse "
            "the 500 scores. Grounding comparisons concern reference selection "
            "only. No equivalence or directed-role claim follows.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    args = parser.parse_args()
    cfg = load_config(args.config, args.runtime)
    report = collect(cfg, args.split)
    output = Path(cfg["pipeline"]["results_root"]) / f"paper-{args.split}"
    write_json(output.with_suffix(".json"), report)
    atomic_write_text(output.with_suffix(".md"), render(report))


if __name__ == "__main__":
    main()
