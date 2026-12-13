"""Stage 2 APSI evaluation: complete-gallery metrics for independent seed pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from torch.nn import Module

from rcr.common.io import sha256_file
from rcr.common.protocol import (
    active_seeds,
    pipeline_seed,
    pipeline_seeds,
    require_test_access,
    seed_config,
    test_access_scope,
)
from rcr.whoweave import scorer_schema
from rcr.whoweave.ablation import build_reranker, load_reranker_evidence
from rcr.whoweave.rerank.metrics import (
    paired_album_bootstrap,
    per_query_gallery_metrics,
    summarize,
)
from rcr.whoweave.rerank.results import (
    aggregate_results,
    evaluation_manifest,
    fit_seed_directory,
    write_bundle,
)
from rcr.whoweave.rerank.train import (
    CHECKPOINT_FORMAT,
    _device,
    evidence_fingerprint,
)

if TYPE_CHECKING:
    from rcr.whoweave.rerank.evidence import RerankerEvidence


@torch.no_grad()
def score_shortlist(
    ev: RerankerEvidence,
    model: Module,
    stats: dict,
    run: dict,
    batch_size: int,
    diagnostic: str | None = None,
    reassignment_seed: int | None = None,
) -> Tensor:
    """Direct rho scores for every query and Top-K candidate."""
    from rcr.whoweave.rerank.evidence import public_evidence, scoring_run

    run = scoring_run(run)
    ev = public_evidence(ev)
    if diagnostic == "membership-swap":
        from rcr.whoweave.rerank.probes import pooling_population

        eligible = pooling_population(run)["swap_eligible"]
        slots = run["reference_subject_indices"]
        run["reference_subject_indices"] = torch.where(
            eligible[:, None] & (run["reference_detection_rows"] >= 0), 1 - slots, slots
        )
    elif diagnostic is not None:
        raise ValueError(f"unknown diagnostic {diagnostic}")
    ids = run["candidate_image_indices"]
    out = torch.empty(ids.shape, dtype=torch.float32, device=ids.device)
    for start in range(0, len(out), batch_size):
        pick = torch.arange(start, min(start + batch_size, len(out)), device=out.device)
        out[pick] = model(ev, run, pick, stats, reassignment_seed)
    return out


def _checkpoints(cfg):
    output = Path(cfg["rerank"]["output_dir"])
    names = cfg["rerank"]["evaluate"]["checkpoints"] or [
        f"seed-{s}.pt" for s in active_seeds(cfg)
    ]
    return [Path(n) if Path(n).is_absolute() else output / n for n in names]


def _load_model(path, cfg, ev):
    from rcr.whoweave.evidence.fitted import (
        load_phase,
        phase_path,
        validate_image_moments,
    )

    saved = torch.load(str(path), map_location="cpu", weights_only=False)
    if saved.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            f"{path}: unsupported reranker format (expected direct rho "
            "with two image inputs); rebuild with the current code"
        )
    schema = scorer_schema(cfg)
    weight = saved.get("model_state_dict", {}).get(
        "residual_fusion.hidden_layers.0.weight"
    )
    if (
        saved.get("scorer_schema") != schema
        or not isinstance(weight, Tensor)
        or weight.ndim != 2
        or weight.shape[1] != schema["rho_input_dim"]
    ):
        raise ValueError(
            f"{path}: expected direct rho with two image inputs and a shared sentence "
            "[z_caption, log1p(n)] under the current text policy; retrain reranker"
        )
    if saved.get("seed") != pipeline_seed(cfg):
        raise ValueError("reranker checkpoint uses a different pipeline seed")
    if "ablation" not in saved or saved["ablation"] != cfg["ablation"]:
        raise ValueError(f"{path}: checkpoint ablation differs from the configuration")
    if saved["config"]["rerank"]["model"] != cfg["rerank"]["model"]:
        raise ValueError(f"{path}: model settings differ from the configuration")
    trained = {k: v for k, v in saved["config"]["rerank"]["train"].items()}
    current_train = {k: v for k, v in cfg["rerank"]["train"].items()}
    if trained != current_train:
        raise ValueError(
            f"{path}: TRAIN settings differ; "
            "evaluate-reranker with the fitted configuration"
        )
    if "splits" not in saved.get("evidence_fingerprint", {}):
        raise ValueError(
            f"{path}: checkpoint lacks split content provenance; retrain stage 2"
        )
    normalization = load_phase(cfg, "normalization")["values"]
    if saved.get("normalization_sha256") != sha256_file(
        phase_path(cfg, "normalization")
    ):
        raise ValueError("reranker normalization artifact SHA differs")
    stored = saved.get("normalization_moments", {})
    validate_image_moments(stored)
    if any(
        not torch.equal(a, b)
        for a, b in zip(
            stored["image_features"],
            normalization["moments"]["image_features"],
            strict=True,
        )
    ):
        raise ValueError("checkpoint image moments differ from the fitted TRAIN phase")
    current = evidence_fingerprint(cfg, saved["evidence_fingerprint"]["splits"])
    changed = [
        k
        for k in saved["evidence_fingerprint"].keys() | current.keys()
        if saved["evidence_fingerprint"].get(k) != current.get(k)
    ]
    if changed:
        raise ValueError(f"{path}: evidence content changed since training: {changed}")
    model = build_reranker(cfg).to(ev.device)
    model.load_state_dict(saved["model_state_dict"])
    stats = {
        k: tuple(t.to(ev.device) for t in v)
        for k, v in normalization["moments"].items()
    }
    return model.eval(), stats


@test_access_scope
def evaluate_reranker(cfg: dict, split: str | None = None) -> dict:
    """Evaluate each independent selected pipeline without upstream averaging."""
    split = split or cfg["rerank"]["evaluate"]["split"]
    if split == "test":
        require_test_access(cfg)
    if cfg["pipeline"]["seed"] is None:
        reports = [
            evaluate_reranker(seed_config(cfg, s), split) for s in pipeline_seeds(cfg)
        ]
        aggregate_results(Path(cfg["pipeline"]["results_root"]), tracking_cfg=cfg)
        return {"split": split, "by_seed": reports}
    if split == "train":
        raise ValueError(
            "evaluate-reranker --split train is unavailable: TRAIN banks omit the "
            "coarse tail and use partitioned galleries; complete-gallery metrics "
            "require VAL or explicitly permitted TEST"
        )
    if split == "test" and not cfg["rerank"]["evaluate"]["allow_test"]:
        raise PermissionError(
            "TEST is reserved for the final locked evaluation "
            "(rerank.evaluate.allow_test)"
        )
    if split == "test":
        require_test_access(cfg)
    expected = active_seeds(cfg)
    paths = _checkpoints(cfg)
    seeds = [
        torch.load(p, map_location="cpu", weights_only=False)["seed"] for p in paths
    ]
    if (
        not expected
        or len(set(expected)) != len(expected)
        or len(set(seeds)) != len(seeds)
        or set(seeds) != set(expected)
    ):
        raise ValueError(
            "missing or duplicated fit seeds; evaluate_reranker every "
            "pipeline.seeds checkpoint exactly once"
        )
    device = _device(cfg)
    ev = load_reranker_evidence(cfg, (split,), device)
    runs = ev.banks[split]
    if len(runs) != 1:
        raise ValueError("evaluation requires exactly one matching upstream seed")
    # Scoring precedes evaluator-label decoding. Each diagnostic also receives
    # only the public model interface.
    from rcr.whoweave.rerank.evidence import evaluator_run

    predictions = []
    for path in paths:
        model, stats = _load_model(path, cfg, ev)
        predictions.append(
            (
                model,
                stats,
                score_shortlist(
                    ev, model, stats, runs[0], cfg["rerank"]["evaluate"]["batch_size"]
                ),
            )
        )
    runs = [evaluator_run(cfg, ev, runs[0], split)]
    cases, albums = runs[0]["case_types"], runs[0]["album_components"]
    sample_ids = np.array(runs[0]["sample_ids"])
    batch = cfg["rerank"]["evaluate"]["batch_size"]
    diagnostics = cfg["rerank"]["evaluate"]["diagnostics"]
    per_fit: dict[str, list[dict]] = {
        "main": [],
        "reassigned": [],
        "membership-swap": [],
    }
    report = {
        "split": split,
        "ablation": cfg["ablation"],
        "checkpoints": [],
        "by_checkpoint": [],
    }
    manifest = evaluation_manifest(
        cfg, split, torch.device(device), evidence_fingerprint(cfg, (split,))
    )
    from rcr.evaluation.provenance import digest_json

    manifest["gallery_ids_sha256"] = digest_json(
        [ev.image_ids[i] for i in runs[0]["gallery_image_indices"].tolist()]
    )
    identity = dict(
        split=split, sample_ids=sample_ids, case_types=cases, album_components=albums
    )
    checkpoint_shas = {}
    for path, seed, (model, stats, scores) in zip(
        paths, seeds, predictions, strict=True
    ):
        report["checkpoints"].append(str(path))
        bound = per_query_gallery_metrics(runs[0], scores, diagnostics=True)
        per_fit["main"].append(bound)
        report["by_checkpoint"].append(summarize(bound, cases))
        if (
            "reassigned" in diagnostics
        ):  # condition evidence moved to another person of the same image
            per_fit["reassigned"].append(
                per_query_gallery_metrics(
                    runs[0],
                    score_shortlist(
                        ev, model, stats, runs[0], batch, reassignment_seed=11
                    ),
                )
            )
        if "membership-swap" in diagnostics:
            per_fit["membership-swap"].append(
                per_query_gallery_metrics(
                    runs[0],
                    score_shortlist(
                        ev, model, stats, runs[0], batch, diagnostic="membership-swap"
                    ),
                )
            )
        print(path.name, json.dumps(report["by_checkpoint"][-1]), flush=True)
        checkpoint_shas[str(seed)] = sha256_file(path)
        selected = torch.load(path, weights_only=True, map_location="cpu")
        seed_metrics = {
            "selection_table": selected.get("selection_table"),
            "selected_epoch": selected.get("epoch"),
            "split": split,
            "fit_seed": seed,
            "ablation": cfg["ablation"],
            "metrics": summarize(bound, cases),
        }
        seed_query = {
            **bound,
            **identity,
        }
        for name in ("reassigned", "membership-swap"):
            if name in diagnostics:
                other = per_fit[name][-1]
                prefix = "membership_swap" if name == "membership-swap" else name
                seed_query.update({f"{prefix}_{k}": v for k, v in other.items()})
                seed_metrics[
                    "main_minus_membership_swap_ci"
                    if name == "membership-swap"
                    else "main_minus_reassigned_ci"
                ] = paired_album_bootstrap(bound["full_ap"] - other["full_ap"], albums)
        write_bundle(
            fit_seed_directory(
                Path(cfg["pipeline"]["results_root"]), cfg["ablation"], split, seed
            ),
            seed_metrics,
            seed_query,
            {
                **manifest,
                "fit_seed": seed,
                "reranker_checkpoint_sha256": checkpoint_shas[str(seed)],
            },
        )
    result = per_fit["main"][0]
    report["metrics"] = summarize(result, cases)
    for name in ("reassigned", "membership-swap"):
        if per_fit[name]:
            other = per_fit[name][0]
            report[name] = summarize(other, cases)
            report[
                "main_minus_membership_swap_ci"
                if name == "membership-swap"
                else "main_minus_reassigned_ci"
            ] = paired_album_bootstrap(result["full_ap"] - other["full_ap"], albums)
    reference = cfg["rerank"]["evaluate"]["reference_npz"]
    if (
        reference
    ):  # paired comparison with another run's per-query file on the same split
        ref = aligned_reference(reference, split, sample_ids, cases, albums)
        report["vs_reference"] = {"file": str(reference)}
        for key in ("full_ap", "id_filtered_full_ap", "id_r1"):
            report["vs_reference"][key] = paired_album_bootstrap(
                result[key] - ref[key], albums
            )
        for case in np.unique(cases):
            use = cases == case
            report["vs_reference"][str(case)] = paired_album_bootstrap(
                result["full_ap"][use] - ref["full_ap"][use], albums[use]
            )
    output = Path(cfg["rerank"]["output_dir"])
    write_bundle(
        output,
        report,
        {**result, **identity},
        {**manifest, "reranker_checkpoint_sha256": checkpoint_shas},
        prefix=f"{split}-",
    )
    root = Path(cfg["pipeline"]["results_root"])
    cohort = fit_seed_directory(root, cfg["ablation"], split, seed).parent
    if all(
        (cohort / f"seed-{s}" / "manifest.json").exists() for s in pipeline_seeds(cfg)
    ):
        aggregate_results(root, tracking_cfg=cfg)
    print(json.dumps(report["metrics"]), flush=True)
    return report


def aligned_reference(
    path: str | Path,
    split: str,
    sample_ids: np.ndarray,
    cases: np.ndarray,
    albums: np.ndarray,
) -> dict[str, np.ndarray]:
    """Align a paired comparison by sample ID and reject incompatible cohorts."""
    with np.load(path, allow_pickle=False) as archive:
        ref = dict(archive)
    required = {
        "split",
        "sample_ids",
        "case_types",
        "album_components",
        "full_ap",
        "id_filtered_full_ap",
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
    if not np.array_equal(ref["case_types"], cases) or not np.array_equal(
        ref["album_components"], albums
    ):
        raise ValueError("reference cases/albums differ for matching sample_ids")
    if any(
        not np.isfinite(ref[key]).all()
        for key in ("full_ap", "id_filtered_full_ap", "id_r1")
    ):
        raise ValueError("reference metrics must be finite")
    return ref
