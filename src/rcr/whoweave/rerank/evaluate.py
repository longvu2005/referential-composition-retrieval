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


def post_apsi_scores(ev, model, stats, run, pick, seed):
    """Move the final (mixed-body,head) pair jointly. Keep identity fixed."""
    import hashlib

    x, local, member, owner = model.features(ev, run, pick)
    B, m = len(pick), run["candidate_image_indices"].shape[1]
    if len(local):
        counts = torch.bincount(local, minlength=B * m)
        start = counts.cumsum(0) - counts
        keys = run["candidate_keys"]
        global_query = pick.tolist()
        shifts = []
        for i, n in enumerate(counts.tolist()):
            if n <= 1:
                shifts.append(0)
                continue
            key = keys[global_query[i // m] * m + i % m]
            digest = hashlib.sha256(
                json.dumps([int(seed), key], separators=(",", ":")).encode()
            ).digest()
            shifts.append(1 + int.from_bytes(digest[:8], "big") % (n - 1))
        position = torch.arange(len(local), device=x.device) - start[local]
        shifted = (
            start[local] + (position + local.new_tensor(shifts)[local]) % counts[local]
        )
        x = torch.cat((x[..., :1], x[shifted, ..., 1:]), -1)
    pair = (
        model.pair_evidence(ev, run, pick, stats, x, local, member, owner)
        if hasattr(model, "pair_output")
        else None
    )
    x = (x - stats["pair_features"][0]) / stats["pair_features"][1]
    z = model.pool_person_features(x, local, member, owner, B, m, run, pick)
    score = model.fusion(z, ev, run, pick, stats)
    return score if pair is None else score + pair @ model.pair_output


def prefix_metrics(run, scores, k):
    """Replay a shorter prefix and return untouched coarse ranks k..499 to the tail."""
    if not 0 < k <= scores.shape[1]:
        raise ValueError("K outside scored prefix")
    short = dict(run)
    for head, tail in (
        ("candidate_image_indices", "tail_image_indices"),
        ("full_positive_mask", "tail_full_positive_mask"),
        ("id_positive_mask", "tail_id_positive_mask"),
    ):
        short[head] = run[head][:, :k]
        short[tail] = torch.cat((run[head][:, k:].cpu(), run[tail].cpu()), 1)
    return per_query_gallery_metrics(short, scores[:, :k], diagnostics=True)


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
        if reassignment_seed is not None:
            out[pick] = post_apsi_scores(ev, model, stats, run, pick, reassignment_seed)
        else:
            out[pick] = model(ev, run, pick, stats, None)
        if (
            reassignment_seed is not None
            and getattr(model, "role_fit_mode", None) == "joint"
        ):
            out[pick] += (
                model.role_components(
                    ev, run, pick, model.role_sigma, reassignment_seed
                )
                * model.role_coefficient
            )
        if hasattr(model, "role_beta"):
            out[pick] += (
                model.role_components(
                    ev, run, pick, model.role_sigma, reassignment_seed
                )
                * model.role_beta
            )
    return out


def _checkpoints(cfg):
    output = Path(cfg["rerank"]["output_dir"])
    names = cfg["rerank"]["evaluate"]["checkpoints"] or [
        f"seed-{s}.pt" for s in active_seeds(cfg)
    ]
    return [Path(n) if Path(n).is_absolute() else output / n for n in names]


def _load_model(path, cfg, ev, *, with_role_term=True):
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
    weight = saved.get("model_state_dict", {}).get("fusion.hidden_layers.0.weight")
    if (
        saved.get("scorer_schema") != schema
        or not isinstance(weight, Tensor)
        or weight.ndim != 2
        or weight.shape[1] != schema["rho_input_dim"]
    ):
        raise ValueError(
            f"{path}: expected direct rho with two image inputs, shared sentence "
            "and Subject views "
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
    if cfg["ablation"] == "image-level-fusion":
        mean, std = normalization["moments"]["initial_z_id"]
        if (
            any(
                t.shape != (1,) or not torch.isfinite(t).all() or not torch.equal(t, s)
                for t, s in zip((mean, std), stored["initial_z_id"], strict=True)
            )
            or std.item() <= 0
        ):
            raise ValueError("invalid image baseline TRAIN moments")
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
    if with_role_term:
        from rcr.whoweave.rerank.role_term import attach_role_term

        attach_role_term(cfg, model, ev.device)
    return model.eval(), stats


@test_access_scope
def evaluate_reranker(cfg: dict, split: str | None = None, *, paper=False) -> dict:
    """Evaluate each independent selected pipeline without upstream averaging."""
    split = split or cfg["rerank"]["evaluate"]["split"]
    if split == "test":
        from rcr.common.official import official_methods

        require_test_access(cfg)
        if (cfg["ablation"] or "main") not in official_methods():
            raise PermissionError("TEST restricted to registered retrieval methods")
    if cfg["pipeline"]["seed"] is None:
        reports = [
            evaluate_reranker(seed_config(cfg, s), split, paper=paper)
            for s in pipeline_seeds(cfg)
        ]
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
    if cfg["ablation"] is not None:
        from rcr.common.provenance import fit_extension

        fit_extension(cfg["rerank"]["output_dir"])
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
    import time

    from rcr.common.io import write_json
    from rcr.whoweave.rerank.evidence import evaluator_run

    predictions = []
    for path in paths:
        model, stats = _load_model(path, cfg, ev)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        predictions.append(
            (
                model,
                stats,
                score_shortlist(
                    ev, model, stats, runs[0], cfg["rerank"]["evaluate"]["batch_size"]
                ),
            )
        )
        cuda = torch.device(device).type == "cuda"
        if cuda:
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        cost = Path(cfg["rerank"]["output_dir"]) / f"{split}-cost.json"
        if not cost.exists():
            write_json(
                cost,
                dict(
                    scope="score_shortlist",
                    seconds=seconds,
                    queries=len(predictions[-1][2]),
                    peak_bytes=torch.cuda.max_memory_allocated(device)
                    if cuda
                    else None,
                    trainable_parameters=sum(
                        p.numel() for p in model.parameters() if p.requires_grad
                    ),
                    checkpoint=sha256_file(path),
                ),
            )
    runs = [evaluator_run(cfg, ev, runs[0], split)]
    cases, albums = runs[0]["case_types"], runs[0]["album_components"]
    sample_ids = np.array(runs[0]["sample_ids"])
    batch = cfg["rerank"]["evaluate"]["batch_size"]
    diagnostics = cfg["rerank"]["evaluate"]["diagnostics"]
    if cfg["ablation"] is not None and (
        paper or split == "test" or cfg["ablation"] == "image-level-fusion"
    ):
        diagnostics = [
            d
            for d in diagnostics
            if d == "reassigned"
            and cfg["ablation"] in ("unbound-pooling", "independent-pooling")
        ]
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
    if cfg["ablation"] is not None:
        from rcr.common.provenance import extension_digest

        manifest["extension_digest"] = extension_digest()
    from rcr.whoweave.evidence.fitted import phase_path

    manifest["role_term_sha256"] = sha256_file(phase_path(cfg, "role-term"))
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
        epoch = torch.load(path, weights_only=True, map_location="cpu").get("epoch")
        selection = manifest["selection_tables"]["rerank"]
        selected_epoch = selection["selected"]["epoch"]
        if epoch != selected_epoch:
            raise ValueError(
                f"{path}: checkpoint epoch {epoch} differs from "
                f"selection.json (selected epoch {selected_epoch})"
            )
        seed_metrics = {
            "selection_table": selection["table"],
            "selected_epoch": epoch,
            "split": split,
            "fit_seed": seed,
            "ablation": cfg["ablation"],
            "metrics": summarize(bound, cases),
        }
        if split == "val" and cfg["ablation"] is None:
            from rcr.whoweave.reader.pairs import pair_records, summarize_records

            records, excluded = pair_records(cfg, ev, model, stats, runs[0])
            seed_metrics["condition_swaps"] = {
                "records": records,
                "excluded": excluded,
                "groups": summarize_records(records),
            }
            report.setdefault("condition_swaps", {})[str(seed)] = seed_metrics[
                "condition_swaps"
            ]
        seed_query = {
            **bound,
            **identity,
        }
        if cfg["ablation"] is None:
            from rcr.whoweave.rerank.probes import pooling_population

            seed_query["swap_eligible"] = (
                pooling_population(runs[0])["swap_eligible"].cpu().numpy()
            )
            for k in (100, 250):
                if k < scores.shape[1]:
                    seed_query.update(
                        {
                            f"k{k}_{key}": value
                            for key, value in prefix_metrics(runs[0], scores, k).items()
                        }
                    )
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
