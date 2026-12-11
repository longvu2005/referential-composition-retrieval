"""Evaluation of trained rerankers on a split (canonical complete-gallery metrics)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from rcr.proposed.ablation import build_evidence, build_model
from rcr.proposed.rerank.metrics import (
    mean_metrics,
    paired_ci,
    query_metrics,
    summarize,
)
from rcr.proposed.rerank.train import (
    CHECKPOINT_FORMAT,
    _device,
    _wandb,
    evidence_fingerprint,
)


@torch.no_grad()
def score(ev, model, stats, run, batch_size, variant=None, move_seed=None):
    """coarse plus learned scores for every query and Top-K candidate."""
    model.variant = variant
    out = torch.zeros_like(run["base"])
    for start in range(0, len(out), batch_size):
        pick = torch.arange(start, min(start + batch_size, len(out)), device=out.device)
        out[pick] = model(
            ev, run, pick, stats, None if move_seed is None else move_seed + start
        )
    model.variant = None
    return run["base"] + out


def _checkpoints(cfg):
    output = Path(cfg["rerank"]["output_dir"])
    names = cfg["rerank"]["evaluate"].get("checkpoints") or [
        f"seed-{s}.pt" for s in cfg["rerank"]["train"]["seeds"]
    ]
    return [Path(n) if Path(n).is_absolute() else output / n for n in names]


def _load_model(path, cfg, ev):
    saved = torch.load(str(path), map_location="cpu", weights_only=False)
    if saved.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a reranker checkpoint")
    if "ablation" not in saved or saved["ablation"] != cfg["ablation"]:
        raise ValueError(f"{path}: checkpoint ablation differs from the configuration")
    if saved["config"]["rerank"]["model"] != cfg["rerank"]["model"]:
        raise ValueError(f"{path}: model settings differ from the configuration")
    if "splits" not in saved.get("evidence", {}):
        raise ValueError(
            f"{path}: checkpoint lacks split content provenance; retrain stage 2"
        )
    current = evidence_fingerprint(cfg, saved["evidence"]["splits"])
    changed = [
        k
        for k in saved["evidence"].keys() | current.keys()
        if saved["evidence"].get(k) != current.get(k)
    ]
    if changed:
        raise ValueError(f"{path}: evidence content changed since training: {changed}")
    model = build_model(cfg).to(ev.device)
    model.load_state_dict(saved["model"])
    stats = {k: tuple(t.to(ev.device) for t in v) for k, v in saved["stats"].items()}
    return model.eval(), stats


def evaluate(cfg: dict, split: str | None = None):
    """Evaluate a split, averaging metrics over coarse and fit seeds."""
    split = split or cfg["rerank"]["evaluate"]["split"]
    if split == "train":
        raise ValueError(
            "evaluate-rerank --split train is unavailable: TRAIN banks omit the "
            "coarse tail and use partitioned galleries; complete-gallery metrics "
            "require VAL or explicitly permitted TEST"
        )
    if split == "test" and not cfg["rerank"]["evaluate"].get("allow_test", False):
        raise PermissionError(
            "TEST is reserved for the final locked evaluation "
            "(rerank.evaluate.allow_test)"
        )
    device = _device(cfg)
    ev = build_evidence(cfg, (split,), device)
    runs = ev.runs[split]
    cases, albums = runs[0]["cases"], runs[0]["albums"]
    sample_ids = np.array(runs[0]["sample_ids"])
    for run in runs[1:]:
        if not np.array_equal(run["cases"], cases) or not np.array_equal(
            run["albums"], albums
        ):
            raise ValueError("coarse seeds disagree on query cases/albums")
    batch = cfg["rerank"]["evaluate"]["batch_size"]
    diagnostics = cfg["rerank"]["evaluate"].get("diagnostics", [])
    per_fit = {"bound": [], "moved": [], "swapped": []}
    report = {
        "split": split,
        "ablation": cfg["ablation"],
        "checkpoints": [],
        "by_checkpoint": [],
    }
    for path in _checkpoints(cfg):
        model, stats = _load_model(path, cfg, ev)
        report["checkpoints"].append(str(path))
        bound = mean_metrics(
            [query_metrics(r, score(ev, model, stats, r, batch)) for r in runs]
        )
        per_fit["bound"].append(bound)
        report["by_checkpoint"].append(summarize(bound, cases))
        if (
            "moved" in diagnostics
        ):  # condition evidence moved to another person of the same image
            per_fit["moved"].append(
                mean_metrics(
                    [
                        query_metrics(
                            r, score(ev, model, stats, r, batch, move_seed=11)
                        )
                        for r in runs
                    ]
                )
            )
        if "swapped" in diagnostics:  # the two Subjects' views exchanged
            per_fit["swapped"].append(
                mean_metrics(
                    [
                        query_metrics(
                            r, score(ev, model, stats, r, batch, variant="role")
                        )
                        for r in runs
                    ]
                )
            )
        print(path.name, json.dumps(report["by_checkpoint"][-1]), flush=True)
    coarse = mean_metrics([query_metrics(r, r["base"]) for r in runs])
    result = mean_metrics(per_fit["bound"])
    report["coarse"] = summarize(coarse, cases)
    report["metrics"] = summarize(result, cases)
    report["delta_vs_coarse_full"] = paired_ci(
        result["full_ap"] - coarse["full_ap"], albums
    )
    for name in ("moved", "swapped"):
        if per_fit[name]:
            other = mean_metrics(per_fit[name])
            report[name] = summarize(other, cases)
            report[f"bound_minus_{name}_full"] = paired_ci(
                result["full_ap"] - other["full_ap"], albums
            )
    reference = cfg["rerank"]["evaluate"].get("reference")
    if (
        reference
    ):  # paired comparison with another run's per-query file on the same split
        ref = aligned_reference(reference, split, sample_ids, cases, albums)
        report["vs_reference"] = {"file": str(reference)}
        for key in ("full_ap", "same_id_ap", "id_r1"):
            report["vs_reference"][key] = paired_ci(result[key] - ref[key], albums)
        for case in np.unique(cases):
            use = cases == case
            report["vs_reference"][str(case)] = paired_ci(
                result["full_ap"][use] - ref["full_ap"][use], albums[use]
            )
    output = Path(cfg["rerank"]["output_dir"])
    np.savez(
        output / f"{split}-per-query.npz",
        **result,
        split=split,
        sample_ids=sample_ids,
        cases=cases,
        albums=albums,
    )
    (output / f"{split}-metrics.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["metrics"]), flush=True)
    run = _wandb(cfg, "eval")
    if run is not None:
        run.summary.update({f"{split}/{k}": v for k, v in report["metrics"].items()})
        run.finish()
    return report


def aligned_reference(path, split, sample_ids, cases, albums):
    """Align a paired comparison by sample ID and reject incompatible cohorts."""
    with np.load(path, allow_pickle=False) as archive:
        ref = dict(archive)
    required = {
        "split",
        "sample_ids",
        "cases",
        "albums",
        "full_ap",
        "same_id_ap",
        "id_r1",
    }
    if missing := required - ref.keys():
        raise ValueError(
            f"reference lacks query identity metadata/metrics: {sorted(missing)}"
        )
    if ref["sample_ids"].ndim != 1 or ref["sample_ids"].dtype.kind not in ("U", "S"):
        raise ValueError("reference sample_ids must be a one-dimensional string array")
    ids = ref["sample_ids"].tolist()
    if ref["split"].shape != () or str(ref["split"]) != split:
        raise ValueError("reference split differs from the evaluated split")
    if len(set(ids)) != len(ids) or set(ids) != set(sample_ids.tolist()):
        raise ValueError(
            "reference sample_ids must be unique and match the evaluated query set"
        )
    position = {sid: i for i, sid in enumerate(ids)}
    order = [position[sid] for sid in sample_ids]
    for key in required - {"split"}:
        if ref[key].shape != (len(ids),):
            raise ValueError(f"reference {key} must contain one value per sample_id")
        ref[key] = ref[key][order]
    if not np.array_equal(ref["cases"], cases) or not np.array_equal(
        ref["albums"], albums
    ):
        raise ValueError("reference cases/albums differ for matching sample_ids")
    if any(
        not np.isfinite(ref[key]).all() for key in ("full_ap", "same_id_ap", "id_r1")
    ):
        raise ValueError("reference metrics must be finite")
    return ref
