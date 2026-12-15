"""Separate immutable fixed-checkpoint study bundles."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from rcr.common.io import sha256_file
from rcr.common.official import method_config, official_methods, study
from rcr.common.protocol import (
    pipeline_seeds,
    require_test_access,
    require_training,
    test_access_scope,
    test_gate_record,
)
from rcr.common.provenance import extension_digest, fit_extension, source_digest
from rcr.whoweave.ablation import load_reranker_evidence
from rcr.whoweave.diagnostics.exchange import verified_diagnostics
from rcr.whoweave.diagnostics.relabel import NOOP_ATOL, joint_metrics, joint_replay
from rcr.whoweave.reader.pairs import swap_memberships
from rcr.whoweave.rerank.evaluate import _load_model, prefix_metrics, score_shortlist
from rcr.whoweave.rerank.evidence import evaluator_run
from rcr.whoweave.rerank.metrics import per_query_gallery_metrics
from rcr.whoweave.rerank.probes import pooling_population
from rcr.whoweave.rerank.results import fit_seed_directory, write_bundle
from rcr.whoweave.rerank.train import _device


def diagnostic_directory(cfg, split):
    return (
        Path(cfg["pipeline"]["results_root"])
        / "diagnostics"
        / (cfg["ablation"] or "main")
        / split
        / f"seed-{cfg['pipeline']['seed']}"
    )


def diagnostic_identity(cfg, split):
    seed = cfg["pipeline"]["seed"]
    root = Path(cfg["pipeline"]["results_root"])
    output = Path(cfg["rerank"]["output_dir"])
    if cfg["ablation"]:
        fit_extension(output)
    return {
        "format": "whoweave-diagnostics-1",
        "ablation": cfg["ablation"],
        "fit_seed": seed,
        "split": split,
        "source_digest": source_digest(),
        "extension_digest": extension_digest(),
        "reranker_checkpoint_sha256": sha256_file(output / f"seed-{seed}.pt"),
        "evaluation_sha256": sha256_file(
            fit_seed_directory(root, cfg["ablation"], split, seed) / "manifest.json"
        ),
        "normalization_sha256": sha256_file(output / "normalization.pt"),
    }


def verify_diagnostic(cfg, split):
    dest = diagnostic_directory(cfg, split)
    manifest = json.loads((dest / "manifest.json").read_text())
    if (
        any(manifest.get(k) != v for k, v in diagnostic_identity(cfg, split).items())
        or any(
            manifest["artifacts"][k] != sha256_file(dest / k)
            for k in ("metrics.json", "per-query.npz")
        )
        or split == "test"
        and not (manifest.get("test_gate") or {}).get("allow_test")
    ):
        raise ValueError(
            "diagnostics differ from the selected checkpoint or evaluation"
        )
    return dest


def verify_target_scores(publication, pairs):
    """The immutable main VAL bundle retains scores for verified targets only."""
    saved = json.loads((publication / "metrics.json").read_text())
    original = {r["pair_id"]: r for r in saved["condition_swaps"]["records"]}
    if original.keys() != {r["pair_id"] for r in pairs}:
        raise ValueError("verified target cohort differs from main VAL")
    errors = []
    for row in pairs:
        prior = original[row["pair_id"]]
        if prior["pair_text_sha256"] != row["pair_text_sha256"]:
            raise ValueError("verified target or pair text changed")
        errors.append(abs(prior["original_score"] - row["original_score"]))
    worst = max(errors, default=0.0)
    if not np.isfinite(worst) or worst > NOOP_ATOL:
        raise ValueError("verified target replay differs from main VAL")
    return {"n": len(pairs), "max_abs": worst, "atol": NOOP_ATOL}


@torch.no_grad()
def _run_one(cfg, split):
    seed = cfg["pipeline"]["seed"]
    method = cfg["ablation"] or "main"
    plan = study()["diagnostics"]
    dest = diagnostic_directory(cfg, split)
    if (dest / "manifest.json").exists():
        verify_diagnostic(cfg, split)
        return
    manifest = diagnostic_identity(cfg, split)
    device = _device(cfg)
    ev = load_reranker_evidence(cfg, (split,), device)
    model, stats = _load_model(
        Path(cfg["rerank"]["output_dir"]) / f"seed-{seed}.pt", cfg, ev
    )
    run = ev.banks[split][0]
    batch = cfg["rerank"]["evaluate"]["batch_size"]
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    scores = score_shortlist(ev, model, stats, run, batch)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    metrics = {
        "cost": {
            "seconds": time.perf_counter() - started,
            "queries": len(scores),
            "peak_bytes": torch.cuda.max_memory_allocated(device)
            if device.startswith("cuda")
            else None,
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
        }
    }
    interventions = {}
    if "M" in plan[split]:
        interventions["M"] = score_shortlist(
            ev, model, stats, swap_memberships(run), batch
        )
    if "reassigned" in plan[split]:
        interventions["reassigned"] = score_shortlist(
            ev, model, stats, run, batch, reassignment_seed=plan["reassignment_seed"]
        )
    replay = (
        joint_replay(ev, model, stats, run, scores, batch)
        if "J" in plan[split] and method in plan["J"]
        else None
    )

    run = evaluator_run(cfg, ev, run, split)
    ap = per_query_gallery_metrics(run, scores)["full_ap"]
    publication = fit_seed_directory(
        Path(cfg["pipeline"]["results_root"]), cfg["ablation"], split, seed
    )
    with np.load(publication / "per-query.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["sample_ids"], run["sample_ids"])
        np.testing.assert_array_equal(stored["full_ap"], ap)
    arrays = {
        k: np.asarray(run[k]) for k in ("sample_ids", "case_types", "album_components")
    }
    arrays.update(
        split=np.asarray(split),
        full_ap=ap,
        unequal_members=pooling_population(run)["unequal_members"].cpu().numpy(),
    )
    for name, values in interventions.items():
        arrays[name + "_ap_change"] = (
            per_query_gallery_metrics(run, values)["full_ap"] - ap
        )
    if method == "main" and "prefix" in plan[split]:
        for k in plan["prefix_k_main"]:
            if k <= scores.shape[1]:
                arrays.update(
                    {
                        f"k{k}_{key}": v
                        for key, v in prefix_metrics(run, scores, k).items()
                    }
                )
    if replay:
        metrics["J"] = joint_metrics(run, scores, ap, replay)
        arrays["original_scores"] = scores.cpu().numpy()
    if split == "val" and {"T", "W"} <= set(plan[split]):
        metrics.update(verified_diagnostics(cfg, ev, model, stats, run, scores, ap))
        if method == "main":
            metrics["stored_scores"] = verify_target_scores(
                publication, metrics["pairs"]
            )
        changes = dict(zip(run["sample_ids"], arrays["M_ap_change"], strict=True))
        for row in metrics["pairs"]:
            row["M_ap_change"] = float(changes[row["sample_id"]])
    if split == "val" and "oracle" in plan[split]:
        from rcr.whoweave.grounding.oracle import oracle_membership_probe

        metrics["oracle"], oracle = oracle_membership_probe(cfg, ev, model, stats)
        np.testing.assert_array_equal(oracle["full_ap"], ap)
        for key in ("fixed_shortlist_full_ap", "oracle_full_ap", "full_id_eligible"):
            arrays[key] = oracle[key]
    write_bundle(
        dest,
        metrics,
        arrays,
        {
            **manifest,
            "created_at": datetime.now(UTC).isoformat(),
            "test_gate": test_gate_record() if split == "test" else None,
        },
    )
    print("diagnostics", split, seed, method, flush=True)


@test_access_scope
def run_study(cfg, split):
    if cfg["pipeline"]["seed"] is not None or cfg["ablation"] is not None:
        raise ValueError("study diagnostics require the full matrix")
    if split == "test":
        require_test_access(cfg)
        if not cfg["rerank"]["evaluate"]["allow_test"]:
            raise PermissionError("locked TEST scoring requires explicit authorization")
    elif split == "val":
        require_training(cfg)
    else:
        raise ValueError("expected VAL or TEST")
    for seed in pipeline_seeds(cfg):
        for name in official_methods():
            if name in study()["diagnostics"]["exclude"]:
                continue
            run = method_config(cfg, seed, name)
            if split == "test":
                run["evidence"]["allow_test"] = True
                run["rerank"]["evaluate"].update(allow_test=True, split="test")
            _run_one(run, split)
