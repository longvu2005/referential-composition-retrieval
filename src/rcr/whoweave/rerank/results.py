"""Aggregate independent WhoWeave seed pipelines, with pinned provenance."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from rcr.common.io import atomic_write_text, sha256_file
from rcr.common.protocol import (
    active_seeds,
    pipeline_seed,
    pipeline_seeds,
    test_gate_record,
)
from rcr.common.provenance import artifact_provenance, config_digest
from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.statistics import album_bootstrap
from rcr.whoweave.ablation import ABLATION_LABELS, ABLATION_REGISTRY
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
from rcr.whoweave.rerank.metrics import METRIC_DECIMALS

DECIMALS = METRIC_DECIMALS
BOOTSTRAP_DRAWS = 8000
BOOTSTRAP_SEED = 94
METRICS = {
    "Full-mAP": "full_map",
    "Macro Full-mAP": "macro_full_map",
    "Individual Full-mAP": "INDIVIDUAL",
    "Group Full-mAP": "GROUP",
    "Dual Full-mAP": "DUAL",
    "Relational Full-mAP": "RELATIONAL",
    "ID-filtered Full-mAP": "id_filtered_full_map",
    "ID-R@1": "id_r1",
    "ID-mAP": "id_map",
    "ID-R@5": "id_r5",
    "ID-R@10": "id_r10",
    "Full-R@1": "full_r1",
    "Full-R@5": "full_r5",
    "Full-R@10": "full_r10",
    "CandidateRecall@500": "candidate_recall_500",
    "success@500": "candidate_success_at_500",
    "ID-negative subset Full-mAP": "id_negative_subset_full_map",
    "ID-negative subset n": "id_negative_subset_n",
}
QUERY_KEYS = ("full_ap", "id_filtered_full_ap", "full_r1", "id_r1")
IDENTITY_KEYS = ("split", "sample_ids", "case_types", "album_components")


def metric_values(
    per_query: dict, cases: np.ndarray, *, reporting=False
) -> dict[str, float]:
    """Compute percentage-point metrics without rounding before seed statistics."""
    if not len(cases) or not set(cases) <= set(CASE_TYPES):
        raise ValueError("per-query cases must be nonempty canonical case labels")
    result = {
        "full_map": 100 * float(per_query["full_ap"].mean()),
        "id_filtered_full_map": 100 * float(per_query["id_filtered_full_ap"].mean()),
        "id_r1": 100 * float(per_query["id_r1"].mean()),
    }
    for metric, key in (
        ("id_map", "id_ap"),
        ("full_r1", "full_r1"),
        ("full_r5", "full_r5"),
        ("full_r10", "full_r10"),
        ("id_r5", "id_r5"),
        ("id_r10", "id_r10"),
    ):
        if key in per_query:
            result[metric] = 100 * float(per_query[key].mean())
    for case in CASE_TYPES:
        if (use := cases == case).any():
            result[case] = 100 * float(per_query["full_ap"][use].mean())
    if not reporting or all(c in result for c in CASE_TYPES):
        result["macro_full_map"] = float(
            np.mean([result[c] for c in CASE_TYPES if c in result])
        )
    for key in ("candidate_recall_500", "candidate_success_at_500"):
        if key in per_query:
            result[key] = 100 * float(per_query[key].mean())
    if "has_id_negative" in per_query:
        use = per_query["has_id_negative"].astype(bool)
        result["id_negative_subset_n"] = int(use.sum())
        if use.any():
            result["id_negative_subset_full_map"] = 100 * float(
                per_query["full_ap"][use].mean()
            )
    return result


def seed_statistics(rows: list[dict]) -> dict:
    """Mean and sample standard deviation over fit seeds; n=1 has undefined std."""
    if not rows or any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("seed metrics must be nonempty and have identical cases")
    return {
        key: {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(rows) > 1 else None,
            "num_fit_seeds": len(rows),
        }
        for key in rows[0]
        for values in [[row[key] for row in rows]]
    }


def comparison_config(cfg: dict) -> dict:
    """Remove only workflow controls; model/training settings remain pinned."""
    from rcr.common.config import scientific_config

    cfg = scientific_config(cfg)
    cfg["ablation"] = None
    return cfg


def evaluation_manifest(
    cfg: dict, split: str, device: str | torch.device, evidence: dict
) -> dict:
    """Pin model inputs and authorization once for an evaluation cohort."""
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    manifest = artifact_provenance(
        cfg,
        device,
        seeds={
            "pipeline": pipeline_seeds(cfg),
        },
        membership_sha256=memberships.sha256,
    )
    manifest.update(
        format="whoweave-evaluation-4",
        split=split,
        ablation=cfg["ablation"],
        comparison_config_digest=config_digest(comparison_config(cfg)),
        coarse_checkpoint_sha256={
            str(seed): sha256_file(
                str(cfg["evidence"]["coarse_checkpoint_template"]).format(seed=seed)
            )
            for seed in active_seeds(cfg)
        },
        evidence_fingerprint=evidence,
        expected_fit_seeds=pipeline_seeds(cfg),
        pipeline_seed=pipeline_seed(cfg),
        resolved_config=cfg,
        selection_tables=selection_tables(cfg),
        test_gate=test_gate_record() if split == "test" else None,
    )
    return manifest


def selection_tables(cfg):
    root = Path(cfg["grounding"]["predictions_path"]).parent
    paths = {
        "grounding": root / "selection.json",
        "coarse": Path(cfg["coarse"]["checkpoint"]).parent / "selection.json",
        "rerank": Path(cfg["rerank"]["output_dir"]) / "selection.json",
    }
    return {stage: json.loads(path.read_text()) for stage, path in paths.items()}


def _npz_bytes(per_query: dict) -> bytes:
    output = io.BytesIO()
    np.savez(output, **per_query)
    return output.getvalue()


def write_bundle(
    directory: Path, metrics: dict, per_query: dict, manifest: dict, *, prefix: str = ""
) -> None:
    """Create immutable JSON/NPZ plus manifest; identical retries reuse the files."""
    files = {
        f"{prefix}metrics.json": (
            json.dumps(metrics, indent=1, allow_nan=False) + "\n"
        ).encode(),
        f"{prefix}per-query.npz": _npz_bytes(per_query),
    }
    manifest = {
        **manifest,
        "artifacts": {
            name: hashlib.sha256(value).hexdigest() for name, value in files.items()
        },
    }
    path = directory / f"{prefix}manifest.json"
    if path.exists():
        previous = json.loads(path.read_text())
        # The original UTC time belongs to this immutable result, even on retry.
        manifest["created_at"] = previous["created_at"]
        if previous != manifest:
            raise FileExistsError(
                f"{path}: manifest differs; preserve this run and choose fresh "
                f"output paths"
            )
        for name, digest in manifest["artifacts"].items():
            if (
                not (directory / name).is_file()
                or sha256_file(directory / name) != digest
            ):
                raise ValueError(
                    f"{directory / name}: artifact differs from manifest; restore the "
                    f"original bundle"
                )
        return
    if any((directory / name).exists() for name in files):
        raise FileExistsError(
            f"{directory}: unmanifested results exist; preserve them and "
            f"choose fresh output paths"
        )
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        (directory / name).write_bytes(value)
    atomic_write_text(path, json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def fit_seed_directory(root: Path, ablation: str | None, split: str, seed: int) -> Path:
    """Canonical publication path for one fit seed."""
    if ablation is not None:
        root = root / "ablations" / ablation
    return root / split / f"seed-{seed}"


def _load_group(directory: Path) -> tuple[list[dict], list[dict]]:
    for child in directory.glob("seed-*"):
        if child.is_dir() and not (child / "manifest.json").is_file():
            raise ValueError(
                f"{child}: seed manifest missing; restore the complete bundle"
            )
    paths = sorted(directory.glob("seed-*/manifest.json"))
    if not paths:
        raise ValueError(
            f"{directory}: missing seeds; run bash scripts/whoweave.bash "
            f"{directory.name}"
        )
    manifests, queries = [], []
    for path in paths:
        manifest = json.loads(path.read_text())
        if manifest.get("format") != "whoweave-evaluation-4":
            raise ValueError(
                f"{path}: unsupported evaluation format; rebuild with the current code"
            )
        required = {
            "config_digest",
            "comparison_config_digest",
            "data_snapshot",
            "membership_sha256",
            "coarse_checkpoint_sha256",
            "evidence_fingerprint",
            "source_digest",
            "expected_fit_seeds",
            "fit_seed",
            "split",
            "ablation",
            "seeds",
            "deterministic",
            "runtime",
            "artifacts",
            "reranker_checkpoint_sha256",
            "created_at",
            "gallery_ids_sha256",
        }
        if missing := required - manifest.keys():
            raise ValueError(
                f"{path}: manifest lacks {sorted(missing)}; restore the complete bundle"
            )
        for key in ("config_digest", "membership_sha256", "gallery_ids_sha256"):
            value = manifest[key]
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"manifests disagree on {key}: invalid digest")
        for key in ("coarse_checkpoint_sha256", "evidence_fingerprint"):
            if not isinstance(manifest[key], dict):
                raise ValueError(f"manifests disagree on {key}: invalid record")
        if manifest["split"] == "test" and not (
            (manifest.get("test_gate") or {}).get("allow_test") is True
            and manifest["test_gate"].get("driver") == "scripts/whoweave.bash"
            and manifest["test_gate"].get("stage") in ("test", "ablation")
        ):
            raise PermissionError(
                f"{path}: TEST has no driver gate record; run ALLOW_TEST=1 bash "
                f"scripts/whoweave.bash test"
            )
        if path.parent.name != f"seed-{manifest['fit_seed']}":
            raise ValueError(f"{path}: duplicated or misnamed fit seed")
        for name in ("metrics.json", "per-query.npz"):
            if manifest["artifacts"].get(name) != sha256_file(path.parent / name):
                raise ValueError(f"{path.parent / name}: content differs from manifest")
        with np.load(path.parent / "per-query.npz", allow_pickle=False) as archive:
            query = dict(archive)
        _validate_query(query, manifest["split"])
        manifests.append(manifest)
        queries.append(query)
    expected = manifests[0]["expected_fit_seeds"]
    actual = [m["fit_seed"] for m in manifests]
    if (
        len(set(expected)) != len(expected)
        or len(set(actual)) != len(actual)
        or set(actual) != set(expected)
    ):
        raise ValueError(
            f"{directory}: missing or duplicated fit seeds; expected "
            f"{expected}, found {actual}"
        )
    keys = (
        "comparison_config_digest",
        "data_snapshot",
        "source_digest",
        "expected_fit_seeds",
        "split",
        "ablation",
        "seeds",
        "deterministic",
        "runtime",
        "gallery_ids_sha256",
    )
    for manifest, query in zip(manifests, queries, strict=True):
        for key in keys:
            if manifest[key] != manifests[0][key]:
                raise ValueError(
                    f"{directory}: manifests disagree on {key}; use one locked "
                    f"evaluation cohort"
                )
        if manifest["split"] != directory.name:
            raise ValueError(f"{directory}: manifest split differs from directory")
        _aligned(queries[0], query)
    order = [actual.index(seed) for seed in expected]
    return [manifests[i] for i in order], [queries[i] for i in order]


def _validate_query(query: dict, split: str) -> None:
    required = {
        *QUERY_KEYS,
        *IDENTITY_KEYS,
        "base_full_ap",
        "base_id_filtered_full_ap",
        "base_id_r1",
    }
    if missing := required - query.keys():
        raise ValueError(f"per-query bundle lacks fields: {sorted(missing)}")
    ids = query["sample_ids"]
    if (
        ids.ndim != 1
        or ids.dtype.kind not in ("U", "S")
        or len(set(ids.tolist())) != len(ids)
        or query["split"].shape != ()
        or str(query["split"]) != split
    ):
        raise ValueError("per-query split/sample IDs are invalid or duplicated")
    for key in required - {"split"}:
        if query[key].shape != ids.shape:
            raise ValueError(f"per-query {key} does not match sample IDs")
    for key in query.keys() - set(IDENTITY_KEYS):
        if query[key].shape != ids.shape or not np.isfinite(query[key]).all():
            raise ValueError(f"per-query {key} must be a finite vector")


def _aligned(reference: dict, query: dict) -> dict:
    ids = query["sample_ids"].tolist()
    if set(ids) != set(reference["sample_ids"].tolist()):
        raise ValueError("paired results disagree on sample IDs")
    position = {sid: i for i, sid in enumerate(ids)}
    order = [position[sid] for sid in reference["sample_ids"].tolist()]
    result = {
        key: value[order] if value.ndim else value for key, value in query.items()
    }
    if any(not np.array_equal(reference[key], result[key]) for key in IDENTITY_KEYS):
        raise ValueError("paired results disagree on split/cases/albums")
    return result


def paired_comparison(main: list[dict], other: list[dict]) -> dict:
    """Average AP over seeds first, then bootstrap paired album components."""
    reference = main[0]
    baseline = np.mean([_aligned(reference, q)["full_ap"] for q in main], axis=0)
    difference = (
        np.mean([_aligned(reference, q)["full_ap"] for q in other], axis=0) - baseline
    )
    summary = album_bootstrap(
        difference,
        reference["case_types"],
        reference["album_components"],
        draws=BOOTSTRAP_DRAWS,
        seed=BOOTSTRAP_SEED,
    )
    entries = {"Full-mAP": summary, "Macro Full-mAP": summary["macro"]}
    entries.update(
        {
            label: summary["by_case"][case]
            for label, case in METRICS.items()
            if case in CASE_TYPES
        }
    )
    delta = {
        label: [
            round(row["delta_points"], DECIMALS),
            *[round(x, DECIMALS) for x in (row["ci95"] or [None, None])],
        ]
        for label, row in entries.items()
        if row["delta_points"] is not None and row["ci95"] is not None
    }
    return {"delta": delta, "bootstrap_accounting": summary}


def paired_delta(main: list[dict], other: list[dict]) -> dict:
    """Display intervals; full precision and invalid draws live in paired_comparison."""
    return paired_comparison(main, other)["delta"]


def _compatible(
    main: dict, other: dict, *, same_split: bool, allowed_evidence=()
) -> None:
    for key in (
        "comparison_config_digest",
        "data_snapshot",
        "source_digest",
        "expected_fit_seeds",
    ):
        if main[key] != other[key]:
            raise ValueError(
                f"manifests disagree on {key}; summaries require one locked scoring"
            )
    if same_split:
        if main["gallery_ids_sha256"] != other["gallery_ids_sha256"]:
            raise ValueError("paired results disagree on ordered gallery")
        for key in (
            main["evidence_fingerprint"].keys() & other["evidence_fingerprint"].keys()
        ):
            if (
                key not in allowed_evidence
                and main["evidence_fingerprint"][key]
                != other["evidence_fingerprint"][key]
            ):
                raise ValueError(f"manifests disagree on evidence_fingerprint.{key}")


def _same_pipeline(main, other, *, same_split):
    if main["fit_seed"] != other["fit_seed"]:
        raise ValueError("paired seed mismatch")
    for key in ("membership_sha256", "coarse_checkpoint_sha256"):
        if main[key] != other[key]:
            raise ValueError(f"paired seed manifests disagree on {key}")
    arm = ABLATION_REGISTRY.get(other.get("ablation"))
    allowed = {"condition_views"} if getattr(arm, "ownership_mode", None) else set()
    if getattr(arm, "refit_joint_basis", False):
        allowed.add("scene_tokens")
    _compatible(main, other, same_split=same_split, allowed_evidence=allowed)


def aggregate_results(
    root: Path, *, tracking_cfg=None, output_root=None, splits=("val", "test")
) -> dict:
    """Rebuild summary tables from complete immutable cohorts, refusing mixtures."""
    groups = [("WhoWeave", root)]
    groups.extend(
        (name, root / "ablations" / name)
        for name in ABLATION_REGISTRY
        if (root / "ablations" / name).is_dir()
    )
    loaded = {}
    for name, path in groups:
        for split in splits:
            if (path / split).exists():
                loaded[name, split] = _load_group(path / split)
    for name, _ in groups:
        if (name, "val") in loaded and (name, "test") in loaded:
            validation = loaded[name, "val"][0]
            testing = loaded[name, "test"][0]
            for val, test in zip(validation, testing, strict=True):
                _same_pipeline(val, test, same_split=False)
                if (
                    val["reranker_checkpoint_sha256"]
                    != test["reranker_checkpoint_sha256"]
                ):
                    raise ValueError("VAL/TEST selected checkpoint differs")
    rows = []
    anchor = None
    for (name, split), (manifests, queries) in loaded.items():
        manifest = manifests[0]
        if anchor is not None:
            _compatible(anchor, manifest, same_split=False)
        anchor = manifest
        seed_rows = [metric_values(q, q["case_types"], reporting=True) for q in queries]
        rows.append(
            {
                "configuration": ABLATION_LABELS.get(name, name),
                "split": split,
                "row_type": "fit_seed_summary",
                "metrics": seed_statistics(seed_rows),
            }
        )
        rows.extend(
            {
                "configuration": ABLATION_LABELS.get(name, name),
                "split": split,
                "row_type": "fit_seed",
                "fit_seed": m["fit_seed"],
                "metrics": r,
            }
            for m, r in zip(manifests, seed_rows, strict=True)
        )
        if name == "WhoWeave":
            if all("initial_full_ap" in q for q in queries):
                initial = [
                    metric_values(
                        {
                            **{
                                k: q[k]
                                for k in (
                                    "candidate_recall_500",
                                    "candidate_success_at_500",
                                    "has_id_negative",
                                )
                                if k in q
                            },
                            **{
                                k.removeprefix("initial_"): v
                                for k, v in q.items()
                                if k.startswith("initial_")
                            },
                        },
                        q["case_types"],
                        reporting=True,
                    )
                    for q in queries
                ]
                rows.extend(
                    {
                        "configuration": "Initial retrieval",
                        "split": split,
                        "row_type": "initial_reference_seed",
                        "fit_seed": m["fit_seed"],
                        "metrics": values,
                    }
                    for m, values in zip(manifests, initial, strict=True)
                )
                rows.append(
                    {
                        "configuration": "Initial retrieval",
                        "split": split,
                        "row_type": "initial_reference",
                        "metrics": seed_statistics(initial),
                    }
                )
            base_rows = []
            for manifest_row, query in zip(manifests, queries, strict=True):
                coarse = {
                    key.removeprefix("base_"): value
                    for key, value in query.items()
                    if key.startswith("base_")
                }
                values = metric_values(coarse, query["case_types"], reporting=True)
                base_rows.append(values)
                rows.append(
                    {
                        "configuration": "Correspondence base",
                        "split": split,
                        "row_type": "base_reference_seed",
                        "fit_seed": manifest_row["fit_seed"],
                        "metrics": values,
                    }
                )
            rows.append(
                {
                    "configuration": "Correspondence base",
                    "split": split,
                    "row_type": "base_reference",
                    "metrics": seed_statistics(base_rows),
                }
            )
            for prefix, label in (
                ("reassigned", "condition reassignment"),
                ("view_swap", "Subject-view swap"),
            ):
                if all(f"{prefix}_full_ap" in q for q in queries):
                    diagnostic = [
                        {**q, "full_ap": q[f"{prefix}_full_ap"]} for q in queries
                    ]
                    rows.append(
                        {
                            "configuration": f"WhoWeave − {label}",
                            "split": split,
                            "row_type": "binding_diagnostic",
                            "direction": "main - perturbed",
                            **paired_comparison(diagnostic, queries),
                        }
                    )
        else:
            if ("WhoWeave", split) not in loaded:
                raise ValueError(
                    f"{name}/{split}: main-model seeds missing; run bash "
                    f"scripts/whoweave.bash {split} first"
                )
            main_manifests, main_queries = loaded["WhoWeave", split]
            for main_m, other_m in zip(main_manifests, manifests, strict=True):
                _same_pipeline(main_m, other_m, same_split=True)
            rows.extend(
                {
                    "configuration": ABLATION_LABELS.get(name, name),
                    "split": split,
                    "row_type": "paired_seed_delta",
                    "fit_seed": m["fit_seed"],
                    "metrics": {k: o[k] - b[k] for k in o},
                }
                for m, o, b in zip(
                    manifests,
                    seed_rows,
                    [
                        metric_values(q, q["case_types"], reporting=True)
                        for q in main_queries
                    ],
                    strict=True,
                )
            )
            rows.append(
                {
                    "configuration": ABLATION_LABELS.get(name, name),
                    "split": split,
                    "row_type": "delta_vs_main",
                    "direction": "variant - main",
                    **paired_comparison(main_queries, queries),
                }
            )
    summary = {
        "unit": "percentage points",
        "std_ddof": 1,
        "decimals": DECIMALS,
        "bootstrap": {
            "unit": "album",
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "confidence": 0.95,
        },
        "rows": rows,
        "selection_records": {
            f"{name}/{split}/seed-{m['fit_seed']}": {
                "checkpoint_sha256": m["reranker_checkpoint_sha256"],
                "stages": m.get("selection_tables", {}),
            }
            for (name, split), (manifests, _) in loaded.items()
            for m in manifests
        },
        "manifests": {
            str(path.relative_to(root)): sha256_file(path)
            for path in sorted(root.glob("**/seed-*/manifest.json"))
        },
    }
    _write_summary(Path(output_root) if output_root is not None else root, summary)
    if tracking_cfg is not None:
        from rcr.common.tracking import track_evaluation_summary

        track_evaluation_summary(tracking_cfg, root / "summary.json")
    return summary


def _format(value: float | None) -> str:
    return "—" if value is None else f"{value:.{DECIMALS}f}"


def _write_summary(root: Path, summary: dict) -> None:
    lines = [
        "# WhoWeave results",
        "",
        "Mean ± sample Std across fit seeds (ddof=1; count stated). All "
        "values are percentage points.",
        f"Paired Δ = ablation − main; AP is averaged over seeds before "
        f"album bootstrap (95% CI, {BOOTSTRAP_DRAWS} draws, seed {BOOTSTRAP_SEED}).",
        "",
        "| Configuration | Split | Row | n / seed | " + " | ".join(METRICS) + " |",
        "| --- | --- | --- | --- | " + " | ".join("---" for _ in METRICS) + " |",
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(
        stream,
        fieldnames=[
            "configuration",
            "split",
            "row_type",
            "fit_seed",
            "num_fit_seeds",
            "metric",
            "mean",
            "std",
            "ci_low",
            "ci_high",
            "direction",
            "albums",
            "draws",
            "valid_draws",
            "invalid_draws",
            "excluded_fraction",
        ],
    )
    writer.writeheader()
    for row in summary["rows"]:
        cells, n = [], None
        for label, key in METRICS.items():
            entry = {k: row[k] for k in ("configuration", "split", "row_type")}
            if "delta" in row:
                values = row["delta"].get(label)
                cell = (
                    "—"
                    if values is None
                    else (
                        f"{_format(values[0])} "
                        f"[{_format(values[1])}, {_format(values[2])}]"
                    )
                )
                if values is not None:
                    accounting = row.get("bootstrap_accounting", {})
                    detail = (
                        accounting.get("macro", {})
                        if label == "Macro Full-mAP"
                        else accounting.get("by_case", {}).get(key, accounting)
                    )
                    writer.writerow(
                        {
                            **entry,
                            "metric": label,
                            "mean": _format(values[0]),
                            "ci_low": _format(values[1]),
                            "ci_high": _format(values[2]),
                            "direction": row.get("direction", ""),
                            "albums": accounting.get("albums", ""),
                            "draws": accounting.get("draws", ""),
                            **{
                                k: detail.get(k, "")
                                for k in (
                                    "valid_draws",
                                    "invalid_draws",
                                    "excluded_fraction",
                                )
                            },
                        }
                    )
            else:
                value = row["metrics"].get(key)
                if isinstance(value, dict):
                    n = value["num_fit_seeds"]
                    cell = f"{_format(value['mean'])} ± {_format(value['std'])}"
                    writer.writerow(
                        {
                            **entry,
                            "metric": label,
                            "num_fit_seeds": n,
                            "mean": _format(value["mean"]),
                            "std": _format(value["std"]),
                        }
                    )
                else:
                    cell = _format(value)
                    if value is not None:
                        writer.writerow(
                            {
                                **entry,
                                "metric": label,
                                "fit_seed": row.get("fit_seed", ""),
                                "mean": cell,
                            }
                        )
            cells.append(cell)
        count = n if n is not None else row.get("fit_seed", "—")
        lines.append(
            (
                f"| {row['configuration']} | {row['split'].upper()} "
                f"| {row['row_type']} | {count} | "
            )
            + " | ".join(cells)
            + " |"
        )
        if "bootstrap_accounting" in row:
            b = row["bootstrap_accounting"]
            macro = b["macro"]
            lines.extend(
                [
                    "",
                    f"{row['configuration']} ({row['split']}): "
                    f"{b['albums']} album components; Macro valid draws "
                    f"{macro['valid_draws']}/{b['draws']}, excluded "
                    f"{macro['excluded_fraction']:.4%}. {b['limitation']}",
                    "",
                ]
            )
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_text(root / "summary.md", "\n".join(lines) + "\n")
    atomic_write_text(root / "summary.csv", stream.getvalue())
    atomic_write_text(
        root / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
