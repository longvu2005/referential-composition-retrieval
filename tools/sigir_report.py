"""Read signed paper bundles and write split-specific tables without fitting."""

import argparse
import csv
import io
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
    study,
    verify_official_manifest,
)
from rcr.common.protocol import pipeline_seeds
from rcr.common.provenance import extension_digest, source_digest
from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.statistics import album_bootstrap
from rcr.whoweave.diagnostics import verify_diagnostic
from rcr.whoweave.grounding.paper import ARMS, folder
from rcr.whoweave.reader.pairs import role_accuracy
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


TWO = "TWO-SUBJECT"
TWO_CASES = ("DUAL", "RELATIONAL")
ID_KEYS = {"ID-filtered Full": "id_filtered_full_ap", "ID-R@1": "id_r1"}
METRICS = ("Full", "Macro", *CASE_TYPES, TWO, *ID_KEYS)


def two_mask(cases):
    return np.isin(cases, TWO_CASES)


def endpoints(q):
    cases = q["case_types"]
    row = metric_values(q, cases, reporting=True)
    out = {
        "Full": row["full_map"],
        "Macro": row.get("macro_full_map"),
        **{case: row.get(case) for case in CASE_TYPES},
    }
    mask = two_mask(cases)
    out[TWO] = 100 * float(q["full_ap"][mask].mean()) if mask.any() else None
    out.update({name: 100 * float(q[key].mean()) for name, key in ID_KEYS.items()})
    return out


def interval(values, cases, albums, *, null=0):
    """Rows are seeds, columns are matched observations."""
    values = np.asarray(values, dtype=float)
    out = album_bootstrap(values.mean(0), cases, albums)
    points = 100 * values.mean(1) if values.shape[1] else []
    return signed(out, points, null)


def signed(bootstrap, points, null=0):
    return {
        **{key: bootstrap[key] for key in ("delta_points", "ci95", "valid_draws")},
        "seed_points": list(map(float, points)),
        "signs": [int(np.sign(x - null)) for x in points],
        "null": null,
    }


def ap_intervals(values, cases, albums):
    values = np.asarray(values)
    pooled = album_bootstrap(values.mean(0), cases, albums)
    out = {"Full": signed(pooled, 100 * values.mean(1))}
    parts = []
    for case in CASE_TYPES:
        mask = cases == case
        if mask.any():
            points = 100 * values[:, mask].mean(1)
            parts.append(points)
            out[case] = signed(pooled["by_case"][case], points)
    if len(parts) == len(CASE_TYPES):
        out["Macro"] = signed(pooled["macro"], np.mean(parts, 0))
    mask = two_mask(cases)
    if mask.any():
        out[TWO] = interval(values[:, mask], cases[mask], albums[mask])
    return out


def interaction(ap, coefficients):
    return sum(weight * np.asarray(ap[code]) for code, weight in coefficients.items())


def supported(row):
    bounds = row["ci95"]
    return bool(bounds and bounds[0] > row["null"] and row["signs"] == [1, 1, 1])


def contrasts(report, plan):
    by_code = {
        code: report["retrieval"][name]
        for name, (_, code, _) in plan["retrieval"].items()
    }
    findings = []
    for claim, tests in plan["contrasts"].items():
        for contrast, metrics in tests.items():
            if contrast == "accuracy" and report["split"] != "val":
                continue
            for metric in metrics:
                if contrast == "accuracy":
                    row = report["diagnostics"]["main"]["accuracy"][metric]
                elif contrast == "interaction":
                    row = report["interaction"].get(metric)
                else:
                    original = by_code[contrast.removeprefix("main-")][
                        "minus_main"
                    ].get(metric)
                    if not original:
                        continue
                    row = {
                        **original,
                        "delta_points": -original["delta_points"],
                        "ci95": [-x for x in reversed(original["ci95"])]
                        if original["ci95"]
                        else None,
                        "signs": [-s for s in original["signs"]],
                        "seed_points": [-v for v in original["seed_points"]],
                    }
                if row is None:
                    continue
                if metric == plan["negative_control"]:
                    verdict = "negative control"
                elif metric in plan["inference"]["weak_check"].get(contrast, ()):
                    if not row["ci95"]:
                        verdict = "weak check unavailable"
                    elif row["ci95"][1] >= 0:
                        verdict = "weak check passed"
                    else:
                        verdict = "weak check failed"
                else:
                    verdict = "supported" if supported(row) else "inconclusive"
                findings.append(
                    {
                        "claim": claim,
                        "contrast": contrast,
                        "metric": metric,
                        **row,
                        "verdict": verdict,
                    }
                )
    return findings


def accuracy_summary(groups, key):
    """Pair IDs for T/M and deduplicated query-target keys for W."""

    def identity(row):
        return (row["sample_id"], row.get("pair_id", row.get("target_image_id")))

    tables = [{identity(r): r for r in group} for group in groups]
    ids = sorted(set.intersection(*(set(t) for t in tables)))
    base = [tables[0][i] for i in ids]
    for table in tables:
        for i in ids:
            if any(
                table[i].get(k) != tables[0][i].get(k)
                for k in ("case", "album", "pair_text_sha256")
            ):
                raise ValueError("pair identity differs between seeds")
    margins = np.array([[table[i][key + "_margin"] for i in ids] for table in tables])
    row = interval(
        role_accuracy(margins),
        [r["case"] for r in base],
        [r["album"] for r in base],
        null=50,
    )
    row.update(
        n=len(ids),
        eligible_by_seed=list(map(len, groups)),
        mean_margin=float(margins.mean()) if ids else None,
        median_margin=float(np.median(margins)) if ids else None,
        ties_by_seed=(np.abs(margins) <= 1e-6).sum(1).tolist(),
    )
    if key in ("M", "T"):
        row["ap_change_points"] = (
            100
            * float(np.mean([[t[i][key + "_ap_change"] for i in ids] for t in tables]))
            if ids
            else None
        )
    return row


def joint_summary(entries):
    out = {}
    for level in entries[0]:
        groups = [e[level] for e in entries]
        cases = sorted({r["case"] for g in groups for r in g["records"]})
        result = {
            "noop_atol": groups[0]["noop_atol"],
            "noop_max_abs": max(g["noop_max_abs"] for g in groups),
            "cases": {},
        }
        for case in cases:
            rows = [r for g in groups for r in g["records"] if r["case"] == case]
            summary = {"n": len(rows) // len(groups)}
            for k in sorted(rows[0].keys() - {"case", "sample_id"}):
                valid = [r[k] for r in rows if r[k] is not None]
                summary[k] = float(np.mean(valid)) if valid else None
            result["cases"][case] = summary
        out[level] = result
    return out


def diagnostics(method, plan, arrays, details, split):
    _, code, _ = plan["retrieval"][method]
    ties = plan["diagnostics"]["ties"]
    cases, albums = arrays[0]["case_types"], arrays[0]["album_components"]
    two = two_mask(cases)
    out = {
        "ap": {},
        "accuracy": {},
        "structural_ties": [k for k, v in ties.items() if code in v],
    }
    for name, mask in (("M", two), ("reassigned", np.ones(len(cases), bool))):
        changes = np.stack([q[name + "_ap_change"] for q in arrays])
        out["ap"][name] = interval(changes[:, mask], cases[mask], albums[mask])
        if name == "M":
            for case in TWO_CASES:
                use = cases == case
                out["ap"]["M/" + case] = interval(
                    changes[:, use], cases[use], albums[use]
                )
            if code in ties["M_equal_members"]:
                unequal = two & np.logical_and.reduce(
                    [q["unequal_members"] for q in arrays]
                )
                out["ap"]["M/unequal"] = interval(
                    changes[:, unequal], cases[unequal], albums[unequal]
                )
                out["equal_members_by_seed"] = [
                    int((two & ~q["unequal_members"]).sum()) for q in arrays
                ]
    if split == "val":
        role_pairs = [
            [r for r in d["pairs"] if r["role_only"] and r["case"] in TWO_CASES]
            for d in details
        ]
        populations = {"": role_pairs}
        for case in TWO_CASES:
            populations["/" + case] = [
                [r for r in group if r["case"] == case] for group in role_pairs
            ]
        populations["/edited"] = [
            [r for r in d["pairs"] if not r["role_only"]] for d in details
        ]
        populations["/all"] = [d["pairs"] for d in details]
        for kind, groups in populations.items():
            for key in ("M", "T"):
                out["accuracy"][key + kind] = accuracy_summary(groups, key)
        if method == "main":
            out["stored_scores"] = [d["stored_scores"] for d in details]
        out["pair_excluded_by_seed"] = [len(d["excluded"]) for d in details]
        out["W_coverage"] = [
            {k: v for k, v in d["W"].items() if k != "records"} for d in details
        ]
        for key in ("W-context", "W-crop", "W-both"):
            out["accuracy"][key] = accuracy_summary(
                [d["W"]["records"] for d in details], key
            )
    if "J" in details[0]:
        out["J"] = joint_summary([d["J"] for d in details])
    return out


def collect(cfg, split):
    if split == "test":
        verify_official_manifest(cfg)
    elif split != "val":
        raise ValueError("expected VAL or TEST")
    seeds = pipeline_seeds(cfg)
    plan = study()
    root = Path(cfg["pipeline"]["results_root"])
    report = {
        "split": split,
        "source": source_digest(),
        "extension_digest": extension_digest(),
        "retrieval": {},
        "grounding": {},
        "probes": {},
        "diagnostics": {},
        "seeds": seeds,
        "manifests": {},
    }
    ap = {}

    def record(name, queries, costs=None):
        table, code, label = plan["retrieval"].get(name, ["diagnostics", "", name])
        rows = [endpoints(q) for q in queries]
        entry = {
            "table": table,
            "code": code,
            "label": label,
            "seeds": rows,
            "summary": stats(rows),
            "failure_counts": [failures(q) for q in queries],
            "cost": costs,
        }
        if name != "main":

            def diff(key):
                return np.stack(
                    [q[key] - m[key] for m, q in zip(reference, queries, strict=True)]
                )

            entry["minus_main"] = ap_intervals(diff("full_ap"), cases, albums)
            for metric, key in ID_KEYS.items():
                entry["minus_main"][metric] = interval(diff(key), cases, albums)
        report["retrieval"][name] = entry
        if code:
            ap[code] = np.stack([q["full_ap"] for q in queries])

    for method in official_methods():
        arm = None if method == "main" else method
        directory = fit_seed_directory(root, arm, split, seeds[0]).parent
        manifests, queries = _load_group(directory)
        if method == "main":
            main_manifests = manifests
            reference = [_aligned(queries[0], q) for q in queries]
            cases, albums = reference[0]["case_types"], reference[0]["album_components"]
        queries = [_aligned(reference[0], q) for q in queries]
        costs, arrays, details = [], [], []
        for seed, main, manifest in zip(seeds, main_manifests, manifests, strict=True):
            _same_pipeline(main, manifest, same_split=True)
            run = method_config(cfg, seed, method)
            output = Path(run["rerank"]["output_dir"])
            checkpoint = sha256_file(output / f"seed-{seed}.pt")
            if (
                manifest["source_digest"] != source_digest()
                or manifest["reranker_checkpoint_sha256"] != checkpoint
                or manifest["ablation"] != arm
                or manifest["fit_seed"] != seed
                or arm
                and manifest.get("extension_digest") != report["extension_digest"]
            ):
                raise ValueError("unexpected evaluation checkpoint/source")
            path = directory / f"seed-{seed}" / "manifest.json"
            report["manifests"][str(path)] = sha256_file(path)
            if method not in plan["diagnostics"]["exclude"]:
                dest = verify_diagnostic(run, split)
                report["manifests"][str(dest / "manifest.json")] = sha256_file(
                    dest / "manifest.json"
                )
                with np.load(dest / "per-query.npz", allow_pickle=False) as archive:
                    arrays.append(_aligned(reference[0], dict(archive)))
                if not np.array_equal(
                    arrays[-1]["full_ap"], queries[len(arrays) - 1]["full_ap"]
                ):
                    raise ValueError("diagnostic replay AP differs")
                details.append(json.loads((dest / "metrics.json").read_text()))
            cost_path = output / f"{split}-cost.json"
            cost = (
                json.loads(cost_path.read_text())
                if cost_path.exists()
                else details[-1]["cost"]
            )
            if cost.get("checkpoint", checkpoint) != checkpoint:
                raise ValueError("cost belongs to another checkpoint")
            costs.append(cost)
        record(method, queries, costs)
        if arrays:
            report["diagnostics"][method] = diagnostics(
                method, plan, arrays, details, split
            )
        if split == "val" and arrays:
            use = np.logical_and.reduce([q["full_id_eligible"] for q in arrays])
            report["oracle_coverage"] = {"eligible": int(use.sum()), "total": len(use)}
            for key in ("fixed_shortlist_full_ap", "oracle_full_ap"):
                report["probes"][method + " minus " + key] = interval(
                    [q["full_ap"][use] - q[key][use] for q in arrays],
                    cases[use],
                    albums[use],
                )
        if method == "main":
            record(
                plan["initial_reference"],
                [
                    {
                        **q,
                        **{k[8:]: v for k, v in q.items() if k.startswith("initial_")},
                    }
                    for q in queries
                ],
            )
            for k in plan["diagnostics"]["prefix_k_main"]:
                prefix = f"k{k}_"
                if prefix + "full_ap" in arrays[0]:
                    record(
                        f"main K={k}",
                        [
                            {
                                **q,
                                **{
                                    key[len(prefix) :]: v
                                    for key, v in extra.items()
                                    if key.startswith(prefix)
                                },
                            }
                            for q, extra in zip(queries, arrays, strict=True)
                        ],
                    )
    registered = next(
        c["interaction"] for c in plan["contrasts"].values() if "interaction" in c
    )
    report["interaction"] = {
        k: v
        for k, v in ap_intervals(
            interaction(ap, plan["interaction"]), cases, albums
        ).items()
        if k in registered
    }
    report["contrasts"] = contrasts(report, plan)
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
                manifest["extension_digest"] != report["extension_digest"]
                or manifest["fit_seed"] != seed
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
                    if q[w].sum()
                    else None
                    for k, w in GROUND.items()
                }
            )
        if not arm:
            base = rows
        entry = {"seeds": values, "summary": stats(values), "minus_main": {}}
        for key, w in GROUND.items():
            if any(not np.array_equal(q[w], base[0][w]) for q in base + rows):
                raise ValueError("grounding population differs")
            if arm and base[0][w].sum():
                delta = np.stack(
                    [b[key] - a[key] for a, b in zip(base, rows, strict=True)]
                )
                entry["minus_main"][key] = signed(
                    weighted_interval(
                        delta.mean(0), base[0][w], base[0]["album_components"]
                    ),
                    100 * np.average(delta, axis=1, weights=base[0][w]),
                )
        report["grounding"][arm or "main"] = entry
    return report


def interim(cfg, seed):
    """Read only this seed. Other cohorts may still be incomplete."""
    if seed not in pipeline_seeds(cfg):
        raise ValueError("unknown seed")
    root = Path(cfg["pipeline"]["results_root"])
    report = {
        "split": "val",
        "seeds": [seed],
        "source": source_digest(),
        "extension_digest": extension_digest(),
        "retrieval": {},
    }
    for name in official_methods():
        run = method_config(cfg, seed, name)
        directory = fit_seed_directory(root, run["ablation"], "val", seed)
        manifest = json.loads((directory / "manifest.json").read_text())
        path = directory / "per-query.npz"
        if (
            manifest["fit_seed"] != seed
            or manifest["ablation"] != run["ablation"]
            or manifest["split"] != "val"
            or manifest["source_digest"] != source_digest()
            or manifest["artifacts"]["per-query.npz"] != sha256_file(path)
            or manifest["reranker_checkpoint_sha256"]
            != sha256_file(Path(run["rerank"]["output_dir"]) / f"seed-{seed}.pt")
            or name != "main"
            and manifest.get("extension_digest") != report["extension_digest"]
        ):
            raise ValueError("interim VAL bundle mismatch")
        with np.load(path, allow_pickle=False) as archive:
            query = dict(archive)
        if name == "main":
            base, reference = manifest, query
        _same_pipeline(base, manifest, same_split=True)
        values = endpoints(_aligned(reference, query))
        table, code, label = study()["retrieval"][name]
        report["retrieval"][name] = {
            "table": table,
            "code": code,
            "label": label,
            "seeds": [values],
            "summary": {
                k: {"mean": v, "sd": None} for k, v in values.items() if v is not None
            },
        }
    return report


def number(value):
    return "—" if value is None else f"{value:.3f}"


def bounds(row):
    interval = row.get("ci95")
    return f"[{number(interval[0])}, {number(interval[1])}]" if interval else "—"


def signs(row):
    return "".join({-1: "−", 0: "0", 1: "+"}[s] for s in row.get("signs", [])) or "—"


def render(report):
    lines = [
        f"# WhoWeave · {report['split'].upper()}",
        "",
        "Fit seeds " + ", ".join(map(str, report["seeds"])) + ".",
    ]
    if len(report["seeds"]) == 1:
        lines.append("Interim VAL results for this seed only.")
    else:
        lines.append(
            "Percentages show mean ± sample SD. Paired changes use percentage points. "
            "CI95 resamples connected albums 8,000 times after averaging seeds. "
            "Seed order also applies to signs. See docs/whoweave_test_history.md."
        )

    def table(title, header):
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "| " + " | ".join(header) + " |",
                "|" + "---|" * len(header),
            ]
        )

    def row(*values):
        lines.append("| " + " | ".join(map(str, values)) + " |")

    for placement, title in (
        ("main", "Main table"),
        ("appendix", "Appendix"),
        ("diagnostics", "Initial ranking and prefix replay"),
    ):
        entries = [e for e in report["retrieval"].values() if e["table"] == placement]
        if not entries:
            continue
        table(title, ["Method", *METRICS])
        for e in entries:
            values = []
            for k in METRICS:
                stat = e["summary"].get(k, {})
                values.append(
                    number(stat.get("mean"))
                    + (" ± " + number(stat["sd"]) if stat.get("sd") is not None else "")
                )
            row((e["code"] + " " + e["label"]).strip(), *values)
        if any("minus_main" in e for e in entries):
            table(
                title + " paired changes",
                ["Arm − main", "Metric", "Change", "CI95", "Signs"],
            )
            for e in entries:
                for metric, estimate in e.get("minus_main", {}).items():
                    row(
                        e["code"] or e["label"],
                        metric,
                        number(estimate["delta_points"]),
                        bounds(estimate),
                        signs(estimate),
                    )
    if "contrasts" not in report:
        return "\n".join(lines) + "\n"
    table(
        "Registered contrasts",
        ["Claim", "Contrast", "Metric", "Estimate", "CI95", "Signs", "Decision"],
    )
    for d in report["contrasts"]:
        row(
            d["claim"],
            d["contrast"],
            d["metric"],
            number(d["delta_points"]),
            bounds(d),
            signs(d),
            d["verdict"],
        )
    lines.extend(
        [
            "",
            "The AP interaction is (main − A1) − (B1 − B3). "
            "Accuracy uses 50% as its null. Other contrasts use zero. "
            "Directional support needs CI95 above the null and three positive signs. "
            "For ID-filtered Full and ID-R@1 only, ‘not lower than C1’ is a weak "
            "check. It passes when the upper CI95 bound of main − C1 is at least "
            "zero, regardless of seed signs. It cannot establish non-inferiority. "
            "An interval containing zero cannot establish superiority or equivalence. "
            "Unregistered comparisons are descriptive.",
        ]
    )
    table(
        "Fixed-checkpoint AP changes",
        ["Method", "Intervention − original", "Change", "CI95", "Structural tie"],
    )
    for method, d in report["diagnostics"].items():
        for name, estimate in d["ap"].items():
            row(
                method,
                name,
                number(estimate["delta_points"]),
                bounds(estimate),
                tie_note(d, name),
            )
    if report["split"] == "val":
        table(
            "Verified pairs",
            [
                "Method",
                "Intervention",
                "Matched n",
                "Accuracy %",
                "CI95",
                "Mean margin",
                "Median margin",
                "AP change",
                "Structural tie",
            ],
        )
        for method, d in report["diagnostics"].items():
            for key, v in d["accuracy"].items():
                row(
                    method,
                    key,
                    v["n"],
                    number(v["delta_points"]),
                    bounds(v),
                    number(v["mean_margin"]),
                    number(v["median_margin"]),
                    number(v.get("ap_change_points")),
                    tie_note(d, key),
                )
        lines.extend(
            [
                "",
                "M and T pool verified role-only DUAL and RELATIONAL pairs for "
                "the registered analysis. The separate case, edited and all-pair "
                "rows are descriptive. Margin is original minus changed. "
                "Ties within 1e−6 score half. W counts each query and target once.",
            ]
        )
        table(
            "Wrong-person coverage",
            [
                "Method",
                "Seed",
                "Verified",
                "Distinct targets",
                "Eligible",
                "Exclusions",
            ],
        )
        for method, d in report["diagnostics"].items():
            for seed, v in zip(report["seeds"], d["W_coverage"], strict=True):
                row(
                    method,
                    seed,
                    v["verified_pairs"],
                    v["unique_targets"],
                    v["eligible"],
                    ", ".join(f"{k} {n}" for k, n in v["exclusions"].items()) or "none",
                )
        targets = report["diagnostics"]["main"]["stored_scores"]
        lines.extend(
            [
                "",
                f"Main VAL replay checked {sum(r['n'] for r in targets)} "
                "stored target scores across seeds. "
                f"Maximum absolute difference {max(r['max_abs'] for r in targets):.3g} "
                f"with tolerance {targets[0]['atol']:.3g}.",
            ]
        )
        coverage = report["oracle_coverage"]
        table(
            f"Oracle on {coverage['eligible']} of {coverage['total']} VAL queries",
            ["Comparison", "Change", "CI95"],
        )
        for key, v in report["probes"].items():
            row(key, number(v["delta_points"]), bounds(v))
    table(
        "Joint relabeling",
        [
            "Method",
            "Level",
            "Case",
            "n",
            "Member agreement",
            "Shortlist overlap",
            "Top 1",
            "Top 10",
            "τ-b",
            "Absolute change / SD",
            "AP change (pp)",
            "No-op max / limit",
        ],
    )
    for method, d in report["diagnostics"].items():
        for level, v in d.get("J", {}).items():
            for case, g in v["cases"].items():
                row(
                    method,
                    level,
                    case,
                    g["n"],
                    *[
                        number(g[k])
                        for k in (
                            "member_agreement",
                            "shortlist_overlap",
                            "top1_agreement",
                            "top10_overlap",
                            "kendall_tau_b",
                            "mean_abs_score_change_sd",
                        )
                    ],
                    number(100 * g["ap_change"]),
                    f"{v['noop_max_abs']:.3g} / {v['noop_atol']:.3g}",
                )
    table(
        "Grounding only",
        ["Method", "Metric", "Mean ± SD", "Arm − main", "CI95", "Signs"],
    )
    for name, entry in report["grounding"].items():
        for k, v in entry["summary"].items():
            delta = entry["minus_main"].get(k, {})
            row(
                study()["grounding_only"].get(name, "Main"),
                k,
                number(v["mean"]) + " ± " + number(v["sd"]),
                number(delta.get("delta_points")),
                bounds(delta),
                signs(delta),
            )
    return "\n".join(lines) + "\n"


def tie_note(d, key):
    base = key.split("/")[0]
    if base in d["structural_ties"]:
        return "always"
    if base == "M" and "M_equal_members" in d["structural_ties"] and key != "M/unequal":
        return "equal member counts"
    return ""


def render_csv(report):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "table",
            "method",
            "metric",
            "mean",
            "sample_sd",
            "comparison",
            "estimate",
            "ci95_low",
            "ci95_high",
            "signs",
            "decision",
        ]
    )

    def line(table, name, key, stat, compare, estimate, note=""):
        writer.writerow(
            [
                table,
                name,
                key,
                stat.get("mean"),
                stat.get("sd"),
                compare,
                estimate.get("delta_points"),
                *(estimate.get("ci95") or [None, None]),
                signs(estimate),
                note,
            ]
        )

    for name, entry in report["retrieval"].items():
        for k, v in entry["summary"].items():
            paired = entry.get("minus_main", {}).get(k, {})
            line(entry["table"], name, k, v, "arm - main" if paired else "", paired)
    for entry in report.get("contrasts", []):
        line(
            "registered",
            entry["contrast"],
            entry["metric"],
            {},
            entry["claim"],
            entry,
            entry["verdict"],
        )
    for name, entry in report.get("grounding", {}).items():
        for k, v in entry["summary"].items():
            line("grounding", name, k, v, "arm - main", entry["minus_main"].get(k, {}))
    for name, d in report.get("diagnostics", {}).items():
        for group in ("ap", "accuracy"):
            for k, v in d[group].items():
                line("diagnostics", name, k, {}, group, v, tie_note(d, k))
                if group == "accuracy":
                    for metric in (
                        "n",
                        "mean_margin",
                        "median_margin",
                        "ap_change_points",
                    ):
                        if metric in v:
                            line(
                                "diagnostics",
                                name,
                                k,
                                {"mean": v[metric]},
                                metric,
                                {},
                                tie_note(d, k),
                            )
        for seed, coverage in zip(
            report["seeds"], d.get("W_coverage", []), strict=False
        ):
            for k in ("verified_pairs", "unique_targets", "eligible"):
                line("W coverage", name, k, {"mean": coverage[k]}, f"seed {seed}", {})
            for k, n in coverage["exclusions"].items():
                line("W exclusions", name, k, {"mean": n}, f"seed {seed}", {})
        for level, v in d.get("J", {}).items():
            for k in ("noop_atol", "noop_max_abs"):
                line("J", name, k, {"mean": v[k]}, level, {})
            for case, g in v["cases"].items():
                for k, value in g.items():
                    line("J", name, k, {"mean": value}, level + "/" + case, {})
    for k, v in report.get("probes", {}).items():
        method, _, target = k.partition(" minus ")
        line("oracle", method, target, {}, "arm - oracle", v)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config, args.runtime)
    if args.seed is not None and args.split != "val":
        parser.error("interim tables are VAL only")
    report = collect(cfg, args.split) if args.seed is None else interim(cfg, args.seed)
    suffix = "" if args.seed is None else f"-seed-{args.seed}"
    output = Path(cfg["pipeline"]["results_root"]) / f"paper-{args.split}{suffix}"
    write_json(output.with_suffix(".json"), report)
    atomic_write_text(output.with_suffix(".md"), render(report))
    atomic_write_text(output.with_suffix(".csv"), render_csv(report))


if __name__ == "__main__":
    main()
