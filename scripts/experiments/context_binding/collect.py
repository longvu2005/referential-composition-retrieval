"""Collect every run into a cohort/arm ledger without filtering negative results."""

import csv
import json
import statistics

import numpy as np

from scripts.experiments.context_binding.replay import CASES, COHORTS, RUN, SEEDS, write
from scripts.experiments.context_optim.common import (
    Cohort,
    load_torch,
    paired_ci,
    per_query,
)


def table_row(source, arm, cohort, entry):
    v = entry["paired_vs_a4"]
    current = list(entry["absolute"].values())
    row = {"stage": source, "arm": arm, "cohort": cohort}
    for label in ("full_ap", "macro_full_ap", "same_id_ap", "id_r1", "full_r1"):
        row[label] = 100 * statistics.mean(r[label] for r in current)
    for case in CASES:
        row[case] = 100 * statistics.mean(
            r["by_case"][case]["full_ap"] for r in current
        )
    for metric in ("full_ap", "same_id_ap", "id_r1", "full_r1"):
        result = v[metric]["all"]
        row[f"delta_{metric}"] = 100 * result["mean"]
        row[f"ci_{metric}_lo"], row[f"ci_{metric}_hi"] = [
            100 * x for x in result["ci95"]
        ]
        row[f"delta_{metric}_per_baseline_seed"] = [
            100 * x for x in result["seed_means"]
        ]
    for case in CASES:
        result = v["full_ap"][case]
        row[f"delta_{case}"] = 100 * result["mean"]
        row[f"ci_{case}_lo"], row[f"ci_{case}_hi"] = [100 * x for x in result["ci95"]]
    return row


def album_report():
    root = RUN / "album-fold"
    groups = {}
    for path in sorted(root.glob("*-held.json")):
        if path.name.startswith("."):
            continue
        arm, seed = path.name.removesuffix("-held.json").rsplit("-", 1)
        groups.setdefault(arm, {})[seed] = json.loads(path.read_text())
    held = {}
    for arm, seeds in groups.items():
        first = next(iter(seeds.values()))
        held[arm] = {}
        for case in CASES:
            rows = {
                seed: [r for r in a["queries"] if r["case"] == case]
                for seed, a in seeds.items()
            }
            expected = [r["sample_id"] for r in next(iter(rows.values()))]
            assert all([r["sample_id"] for r in p] == expected for p in rows.values())
            item = {"queries": len(expected), "seed": {}, "paired": {}}
            by_seed = {}
            for seed, records in rows.items():
                stats = ("bound", "unbound", "siglip_scene", "scene_plus_bound")
                item["seed"][seed] = {
                    name: statistics.mean(r[name] for r in records) for name in stats
                }
                by_seed[seed] = {
                    name: np.array([r[name] for r in records]) for name in stats
                }
                pure = [p for p in seeds[seed]["pure"] if p["case"] == case]
                item["seed"][seed]["pure"] = {
                    "wins": sum(p["margin"] > 1e-6 for p in pure),
                    "n": len(pure),
                }
            album = [r["component"] for r in first["queries"] if r["case"] == case]
            for a, b in (
                ("bound", "unbound"),
                ("bound", "siglip_scene"),
                ("scene_plus_bound", "siglip_scene"),
            ):
                d = np.mean([v[a] - v[b] for v in by_seed.values()], axis=0)
                item["paired"][f"{a}_minus_{b}"] = paired_ci(d, album)
            held[arm][case] = item
    if held:
        write(root / "summary.json", held)
    return held


def candidate_repeats():
    report = {}
    for name in ("dev", "confirm", "extra"):
        primary = (
            "nuisance-control" if name == "dev" else "nuisance-control-diagnostics"
        )
        checkpoint = "roles-{seed}+single-orthogonal_veto.pt"
        sources = {
            0: RUN / primary / name / checkpoint.format(seed=0),
            **{
                seed: RUN
                / "nuisance-replicates-diagnostics"
                / name
                / checkpoint.format(seed=seed)
                for seed in (7, 21)
            },
        }
        if not all(p.is_file() for p in sources.values()):
            continue
        ref = load_torch(RUN / "phase1" / name / "a4.pt")
        candidate = {s: load_torch(p) for s, p in sources.items()}
        c = Cohort(name, SEEDS[0])
        cohort = {}
        for metric in ("full_ap", "same_id_ap", "id_r1", "full_r1"):
            before = {s: per_query(ref[f"{name}-{s}"], metric) for s in SEEDS}
            delta = {
                init: np.mean(
                    [per_query(v[f"{name}-{s}"], metric) - before[s] for s in SEEDS],
                    axis=0,
                )
                for init, v in candidate.items()
            }
            all_d = np.mean(list(delta.values()), axis=0)
            masks = {
                "overall": np.ones(len(c.cases), bool),
                **{case: c.cases == case for case in CASES},
            }
            cohort[metric] = {
                case: {
                    **paired_ci(all_d[m], c.albums[m]),
                    "by_head_initialization": {
                        s: float(v[m].mean()) for s, v in delta.items()
                    },
                }
                for case, m in masks.items()
            }
        report[name] = cohort
    if report:
        write(RUN / "nuisance-replicates-diagnostics" / "paired-summary.json", report)
    return report


def main():
    rows = []
    factor = json.loads((RUN / "phase1/factorial.json").read_text())
    for cohort in COHORTS:
        for arm, result in factor["anchors"][cohort].items():
            rows.append(table_row("anchor", arm, cohort, result))
        for arm, result in factor["factorial"][cohort].items():
            rows.append(
                table_row("matched_factorial", arm, cohort, result["calibrated"])
            )
    for tag in ("screen", "role-evidence", "seed-replicates"):
        for phase in ("dev", "diagnostic"):
            path = RUN / tag / f"eval-{phase}/results.json"
            if not path.exists():
                continue
            for arm, result in json.loads(path.read_text())["arms"].items():
                for cohort, entry in result["result"].items():
                    row = table_row(tag, arm, cohort, entry)
                    row["head_parameters"] = result["checkpoint"]["parameters"]
                    row["head_fit_seconds"] = result["checkpoint"]["fit_seconds"]
                    diagnostics = list(result["diagnostics"][cohort].values())
                    time_ms = [
                        d["runtime"]["inference_seconds"] * 1000 for d in diagnostics
                    ]
                    row["head_inference_ms_cohort"] = statistics.mean(time_ms)
                    for case in CASES[:2]:
                        raw = [d["raw"][case] for d in diagnostics]
                        row[f"{case}_pure"] = [
                            [r["pure"]["wins"], r["pure"]["ties"], r["pure"]["n"]]
                            for r in raw
                        ]
                        row[f"{case}_same_id_concordance"] = [
                            r["same_id"]["auc"] for r in raw
                        ]
                    rows.append(row)
    for tag in (
        "identity-conditioning",
        "nuisance-control",
        "assignment-readout",
        "nuisance-replicates",
    ):
        for folder in (tag, f"{tag}-diagnostics"):
            path = RUN / folder / "results.json"
            if not path.exists():
                continue
            for arm, modes in json.loads(path.read_text())["arms"].items():
                for mode, values in modes.items():
                    for cohort, entry in values.get("result", {}).items():
                        rows.append(table_row(tag, f"{arm}/{mode}", cohort, entry))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (RUN / "leaderboard.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write(
        RUN / "metrics.json",
        {
            "runs": rows,
            "album_fold": album_report(),
            "candidate_repeats": candidate_repeats(),
        },
    )
    print(len(rows), "cohort–arm results", flush=True)


if __name__ == "__main__":
    main()
