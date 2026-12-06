"""Validate cached RCR inputs and exercise the existing training components."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError(
            "run ID must contain 1–80 letters, digits, underscores or dashes"
        )
    return value


def source_snapshot(root):
    root = Path(root)
    paths = [root / name for name in ("modal_app.py", "pyproject.toml", "README.md")]
    for name, pattern in (
        ("src/rcr", "*.py"),
        ("tools", "*.py"),
        ("configs", "*.yaml"),
        ("requirements", "*.txt"),
    ):
        paths.extend((root / name).rglob(pattern))
    files = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
        if path.is_file() and not path.name.startswith(".")
    }
    return {"sha256": digest(files), "files": files}


def scientific_config(cfg):
    """Retain every setting except storage locations and logging transport."""
    value = deepcopy(cfg)
    for key in (
        "final_dir",
        "image_root",
        "detection_cache",
        "scene_cache",
        "fafa_image_cache",
        "fafa_query_cache",
    ):
        value["data"].pop(key, None)
    value["cache"].pop("supervision_cache", None)
    value.pop("checkpoint", None)
    value.pop("output", None)
    value.pop("checkpointing", None)
    value.get("wandb", {}).pop("mode", None)
    return value


def remote_config(base, name, *, data, cache, runs, wandb_mode=None):
    """Map storage paths without overriding the experiment's scientific settings."""
    from rcr.common.config import override_config

    run_name(name)
    overrides = {
        "data.final_dir": str(Path(data) / "final"),
        "data.image_root": str(Path(data) / "images"),
        "data.detection_cache": str(Path(cache) / "detections"),
        "data.scene_cache": str(Path(cache) / Path(base["data"]["scene_cache"]).name),
        "data.fafa_image_cache": str(Path(cache) / "person-images"),
        "data.fafa_query_cache": str(Path(cache) / "person-queries"),
        "cache.supervision_cache": str(Path(cache) / "train-supervision.json"),
        "checkpoint": str(Path(runs) / name / "best.pt"),
        "output.dir": str(Path(runs) / name),
    }
    if wandb_mode is not None:
        if wandb_mode not in ("online", "offline"):
            raise ValueError("W&B mode must be online or offline")
        overrides["wandb.mode"] = wandb_mode
    result = override_config(base, overrides)
    if scientific_config(base) != scientific_config(result):
        raise ValueError("Modal path mapping changed the experiment")
    return result


def calibration_config(settings, base, mapped, runs, name):
    result = deepcopy(settings)
    original = Path(base["output"]["dir"])
    result["rankings"] = [
        str(Path(mapped["output"]["dir"]) / Path(path).relative_to(original))
        for path in settings["rankings"]
    ]
    result["output_dir"] = str(Path(runs) / (run_name(name) + "-calibration"))
    return result


def prepare_training_run(output, source, inputs, *, resume=False):
    """Protect existing outputs while permitting explicit continuation of last.pt."""
    from rcr.common.io import write_json

    output = Path(output)
    if resume:
        if not (output / "last.pt").is_file():
            raise FileNotFoundError(
                "resume requires last.pt in this run's output directory"
            )
        return ["--resume"]
    if any(
        (output / name).exists()
        for name in ("config.yaml", "best.pt", "last.pt", "modal-started.json")
    ):
        raise FileExistsError("training output exists; use --resume or a new run ID")
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "modal-started.json"
    with marker.open("x", encoding="utf-8") as handle:
        json.dump({"source": source, "inputs": inputs}, handle)
    write_json(
        output / "training_status.json", {"complete": False, "reason": "initializing"}
    )
    return []


def require_smoke(report, input_sha256, source_sha256, gpu):
    if (
        not report.get("ok")
        or report.get("inputs", {}).get("input_sha256") != input_sha256
        or report.get("source_sha256") != source_sha256
        or report.get("gpu_requested") != gpu
    ):
        raise ValueError(
            "a successful smoke test for these exact inputs/code/GPU is required"
        )


def inspect_inputs(cfg, *, check_shards=True):
    """Check the existing cache contracts without changing data or loading models."""
    from rcr.common.config import validate_training_schedule
    from rcr.common.data import (
        inference_samples,
        load_rcr_data,
        split_fingerprint,
        split_samples,
    )
    from rcr.proposed.cache.build import check_cache_config, check_query_text_config
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.nn.encoders import check_encoder_config

    if cfg["method"] != "proposed":
        raise ValueError("the Modal launcher requires method: proposed")
    validate_training_schedule(cfg)
    check_encoder_config(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"], cfg["data"]["image_root"])
    cache = GalleryCache(**gallery_cache_options(cfg))
    check_cache_config(cache, cfg)
    check_query_text_config(cache, cfg)
    cache.validate_gallery(data.gallery_ids)
    splits = {}
    for split in ("train", "val", "test"):
        samples = split_samples(data, split)
        cache.validate_samples(inference_samples(samples))
        splits[split] = {
            "queries": len(samples),
            "sha256": split_fingerprint(data, split),
        }
    if check_shards:
        scene = Path(cfg["data"]["scene_cache"])
        images = Path(cfg["data"]["fafa_image_cache"])
        query = cache.native.query_cache
        paths = [scene / "features" / f"{i}.pt" for i in range(len(data.gallery_ids))]
        paths += [images / "targets" / f"{i}.pt" for i in range(len(data.gallery_ids))]
        keys = {key for item in query.queries.values() for key in item["features"]}
        paths += [query.root / "features" / f"{key}.pt" for key in keys]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing {len(missing)} shards: {missing[:10]}")
    metadata = {
        "splits": splits,
        "gallery_images": len(data.gallery_ids),
        "cache_ids": {
            "detections": cache.detection_cache_id,
            "scene": cache.scene_cache_id,
            "person_images": cache.cache_id,
            "person_queries": cache.native.query_cache.cache_id,
        },
        "dimensions": [cache.scene_dim, cache.person_dim, cache.global_dim],
        "patch_hw": list(cache.patch_hw),
        "text_policy": cache.native.text_policy,
        "scientific_config": scientific_config(cfg),
    }
    return data, cache, {**metadata, "input_sha256": digest(metadata)}


def environment_report(*, gpu):
    import torch

    report = {
        "python": sys.version.split()[0],
        "versions": {
            name: version(name)
            for name in ("torch", "torchvision", "transformers", "numpy", "scipy")
        },
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    constraints = (
        Path(__file__).resolve().parents[1] / "requirements/modal-gpu-constraints.txt"
    )
    expected = dict(
        line.split("==")
        for line in constraints.read_text().splitlines()
        if "==" in line
    )
    if sys.version_info[:2] != (3, 11) or torch.version.cuda != "12.4":
        raise RuntimeError("the remote image must use Python 3.11 and CUDA wheels 12.4")
    for name, pinned in expected.items():
        if report["versions"][name].split("+")[0] != pinned:
            raise RuntimeError(f"unexpected {name} version: {report['versions'][name]}")
    if gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("expected exactly one CUDA GPU")
        properties = torch.cuda.get_device_properties(0)
        report.update(gpu=properties.name, gpu_memory_bytes=properties.total_memory)
        subprocess.run(["nvidia-smi"], check=True)
    return report


def prepare_text(cfg):
    from rcr.proposed.nn.encoders import load_text_modules

    tokenizer, encoder = load_text_modules(
        cfg["model"]["text_model"],
        cfg["model"]["dim"],
        "cpu",
        revision=cfg["image_encoder"]["revision"],
        lora=cfg["model"].get("text_lora"),
    )
    del tokenizer, encoder


def gradient_diagnostics(model, text, weights, *, matched_context=True):
    """Describe unscaled gradients without treating inactive or zero paths as errors."""
    import torch

    ground = weights.get("grounding_weight", 0) > 0
    identity = weights.get("identity_weight", 0) > 0
    coarse = weights.get("coarse_weight", 0) > 0
    fine = weights.get("context_weight", weights.get("fine_weight", 0)) > 0
    context = fine and matched_context
    state = weights.get("state_weight", 0) > 0
    active = {
        "model.grounding.score": ground or coarse,
        "model.grounding.binding": ground or coarse,
        "model.reasoning_binding": context,
        "model.visual_proj": ground or coarse or context,
        "model.person_proj": ground or identity or coarse or context,
        "model.identity_head": identity or coarse,
        "model.composition": context,
        "model.target_builder": context,
        "model.reasoner": context,
        "model.context_token_output": context,
        "model.context_token_norm": context,
        "model.null_person": context,
        "model.state_text_proj": state,
        "model.state_image_proj": state,
        "text.proj": ground or coarse or context,
        "text.backbone": False,
        "text.lora": ground or coarse or fine or state,
    }
    rows = []
    modules = {}
    parameters = [
        (prefix + "." + name, parameter)
        for prefix, module in (("model", model), ("text", text))
        for name, parameter in module.named_parameters()
    ]
    for name, parameter in parameters:
        family = next(
            (
                prefix
                for prefix in active
                if name == prefix or name.startswith(prefix + ".")
            ),
            name.rsplit(".", 1)[0],
        )
        if family == "text.backbone" and name.endswith((".lora_a", ".lora_b")):
            family = "text.lora"
        expected = parameter.requires_grad and active.get(family, True)
        row = {
            "name": name,
            "module": name.rsplit(".", 1)[0],
            "family": family,
            "requires_grad": parameter.requires_grad,
            "expected_active": expected,
            "numel": parameter.numel(),
            "parameter_dtype": str(parameter.dtype),
            "norm_l2": None,
        }
        gradient = parameter.grad
        if gradient is None:
            row["state"] = "none" if parameter.requires_grad else "frozen"
        else:
            values = gradient.detach()
            row["gradient_dtype"] = str(values.dtype)
            finite = torch.isfinite(values)
            row.update(
                nan_elements=int(torch.isnan(values).sum()),
                inf_elements=int(torch.isinf(values).sum()),
                zero_elements=int((values == 0).sum()),
            )
            good = values[finite].double()
            row["finite_norm_l2"] = float(torch.linalg.vector_norm(good))
            row["max_finite_abs"] = float(good.abs().max()) if good.numel() else None
            if not bool(finite.all()):
                row["state"] = "nonfinite"
            else:
                row["norm_l2"] = row["finite_norm_l2"]
                row["state"] = (
                    "zero" if row["zero_elements"] == values.numel() else "finite"
                )
        rows.append(row)
        module = modules.setdefault(
            family,
            {
                "name": family,
                "parameters": 0,
                "with_grad": 0,
                "none": 0,
                "zero": 0,
                "frozen": 0,
                "nonfinite": 0,
                "expected_active": False,
                "finite_norm_l2": 0.0,
            },
        )
        module["parameters"] += 1
        module["expected_active"] |= expected
        if gradient is not None:
            module["with_grad"] += 1
        if row["state"] in ("none", "zero", "frozen", "nonfinite"):
            module[row["state"]] += 1
        module["finite_norm_l2"] = math.hypot(
            module["finite_norm_l2"], row.get("finite_norm_l2", 0.0)
        )
    nonfinite = [row["name"] for row in rows if row["state"] == "nonfinite"]
    unexpected_frozen = [
        row["name"]
        for row in rows
        if not row["requires_grad"] and row["state"] != "frozen"
    ]
    missing = [
        row["name"]
        for row in modules.values()
        if row["expected_active"] and not row["with_grad"]
    ]
    return {
        "ok": not nonfinite and not missing and not unexpected_frozen,
        "nonfinite_parameters": nonfinite,
        "missing_active_modules": missing,
        "unexpected_frozen_gradients": unexpected_frozen,
        "finite_norm_l2": math.hypot(
            *(row["finite_norm_l2"] for row in modules.values())
        ),
        "modules": list(modules.values()),
        "parameters": rows,
    }


def print_gradient_diagnostics(phase, precision, diagnostics):
    """Log module norms and exceptional parameters; retain every parameter in JSON."""
    for module in diagnostics["modules"]:
        print(
            "SMOKE_GRAD_MODULE",
            json.dumps(
                {
                    "phase": phase,
                    "precision": precision,
                    **module,
                }
            ),
            flush=True,
        )
    for row in diagnostics["parameters"]:
        if row["state"] == "nonfinite" or (
            row["state"] == "none" and row["expected_active"]
        ):
            print(
                "SMOKE_GRAD_PARAMETER",
                json.dumps(
                    {
                        "phase": phase,
                        "precision": precision,
                        **row,
                    }
                ),
                flush=True,
            )


def skip_smoke_overflow(scaler, optimizer, step_counter):
    """Apply the trainer's automatic AMP backoff and verify no optimizer step ran."""
    if not scaler.is_enabled():
        raise FloatingPointError("non-finite gradients without enabled AMP scaling")
    scale_before = scaler.get_scale()
    steps_before = step_counter["steps"]
    scaler.step(optimizer)
    scaler.update()
    scale_after = scaler.get_scale()
    if step_counter["steps"] != steps_before or not scale_after < scale_before:
        raise RuntimeError("GradScaler did not skip the overflowed optimizer step")
    return {
        "scale_before": scale_before,
        "scale_after": scale_after,
        "optimizer_step_skipped": True,
        "skip_verified_by_optimizer_hook": True,
    }


def smoke(cfg, *, report=None, publish=None):
    """Exercise the current warmup, bounded mining, loss and retrieval paths."""
    import torch

    from rcr.common.data import split_image_ids, split_samples
    from rcr.common.runtime import derived_generator, seed_everything
    from rcr.dataset.audit import negative_exclusions
    from rcr.proposed.batch import build_batch, prepare_visual_batch
    from rcr.proposed.losses import compute_loss
    from rcr.proposed.nn.encoders import QueryTextCache, load_text_modules
    from rcr.proposed.nn.model import RCRModel
    from rcr.proposed.ranking import mine_hard_negatives, retrieve_rankings
    from rcr.proposed.sampling import (
        CONTEXT_CANDIDATES,
        CandidateIndex,
        annotation_candidate_pools,
        natural_condition_negatives,
        sample_candidates,
        training_batches,
    )
    from rcr.proposed.scores import BOUNDED_SCORE_MODE, context_scale_settings
    from rcr.proposed.supervision import TrainSupervision
    from rcr.proposed.train import (
        _training_config,
        build_optimizer,
        split_reasoning_binding,
    )

    report = {} if report is None else report
    publish = (lambda: None) if publish is None else publish
    report.update(ok=False, phase="setup", batches=[])
    publish()
    data, cache, inputs = inspect_inputs(cfg, check_shards=False)
    cfg = _training_config(cfg)
    report.update(environment=environment_report(gpu=True), inputs=inputs)
    publish()
    torch.cuda.reset_peak_memory_stats()
    seed = cfg["train"]["seed"]
    seed_everything(seed, deterministic=cfg["runtime"]["deterministic"])
    device = torch.device("cuda")
    amp = bool(cfg["train"].get("amp", False))
    samples = split_samples(data, "train")
    val = split_samples(data, "val")
    if not samples or not val:
        raise ValueError("smoke requires train and validation queries")
    retrieval = cfg["retrieval"]
    bounded = retrieval["fine_score_mode"] == BOUNDED_SCORE_MODE
    gallery = split_image_ids(data, "train")
    generator = derived_generator(seed, "modal-smoke")
    rows = max(
        training_batches(
            samples, min(cfg["train"]["batch_size"], 12), generator, case_balanced=False
        ),
        key=lambda batch: len(batch) + bool(len(batch[0]["subjects"]) == 2),
    )
    pools, partial = annotation_candidate_pools(data, rows, gallery)
    exclusions = negative_exclusions(samples)
    index = CandidateIndex(rows, gallery, pools, exclusions, partial_pools=partial)
    supervision = TrainSupervision(
        data,
        cache,
        cache_file=cfg["cache"].get("supervision_cache"),
        settings=cfg.get("supervision", {}),
    )
    supervision.prepare(rows)
    tokenizer, text = load_text_modules(
        cfg["model"]["text_model"],
        cfg["model"]["dim"],
        device,
        revision=cfg["image_encoder"]["revision"],
        lora=cfg["model"]["text_lora"],
        train_amp=amp,
    )
    if text.global_dim != cache.global_dim:
        raise ValueError("smoke image and text feature dimensions differ")
    text_cache = QueryTextCache(tokenizer)
    model = RCRModel.from_config(
        cfg["model"],
        input_dim=cache.scene_dim,
        global_dim=cache.global_dim,
        person_input_dim=cache.person_dim,
        native_input_dim=cache.native.dim,
        body_head=cache.body_head,
        shared_binding=True,
    ).to(device)
    optimizer = build_optimizer(model, text, cfg["optimizer"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    step_counter = {"steps": 0}

    def count_step(*args, **kwargs):
        step_counter["steps"] += 1

    optimizer.register_step_post_hook(count_step)
    phases = ("warmup", "context") if cfg["loss"]["context_weight"] else ("warmup",)
    for phase in phases:
        use_context = phase == "context"
        report["phase"] = phase
        publish()
        model.train()
        text.train(not use_context)
        weights = dict(cfg["loss"])
        hard_pools = None
        if use_context:
            split_reasoning_binding(model, optimizer)
            model.freeze_matching_base()
            model.grounding.eval()
            text.requires_grad_(False)
            for key in (
                "grounding_weight",
                "identity_weight",
                "coarse_weight",
                "state_weight",
            ):
                weights[key] = 0.0
            calibration = {} if cfg["train"].get("fit_context_scale", False) else None
            hard_pools = mine_hard_negatives(
                rows,
                cache,
                tokenizer,
                text,
                model,
                device,
                index=index,
                retrieval=retrieval,
                rejection_top_m=retrieval["top_m"],
                text_cache=text_cache,
                natural_negatives=natural_condition_negatives(samples, exclusions),
                seed=seed,
                context_calibration=calibration,
            )
            if calibration is not None:
                retrieval = {**retrieval, **context_scale_settings(calibration)}
        else:
            weights.update(context_weight=0.0, context_rejection_weight=0.0)

        sampling = cfg["train"]["sampling"]
        count = cfg["train"]["candidates"]
        if use_context and bounded:
            count = min(count, CONTEXT_CANDIDATES)
        sampled = sample_candidates(
            rows,
            count,
            generator,
            index=index,
            hard_pools=hard_pools,
            positives_per_query=sampling["positives_per_query"],
            identity_fraction=sampling["identity_fraction"],
            partial_id_quota=sampling["partial_id_quota"],
            rejection_enabled=bool(weights["context_rejection_weight"]),
            context_score_weight=retrieval["context_weight"],
            context_temperature=weights["context_temperature"],
        )
        common = dict(
            supervision=supervision,
            identity_image_ids=[set(pools[row["sample_id"]]) for row in rows],
        )
        prepared = prepare_visual_batch(
            rows,
            sampled.images,
            cache,
            **common,
            hard_identity_image_ids=sampled.hard_identity_ids,
            semantic_pairs=sampled.semantic_pairs,
            context_base=[
                [
                    hard_pools[row["sample_id"]]["base_scores"].get(i, 0.0)
                    for i in images
                ]
                for row, images in zip(rows, sampled.images, strict=True)
            ]
            if use_context and bounded
            else None,
            fafa_pooling=retrieval["pooling"] if use_context else None,
            defer_native_targets=True,
            defer_target_scenes=use_context,
            load_target_context=use_context,
            load_weak_grounding=not use_context,
            pack_target_persons=True,
        )
        attempts = []
        for attempt in range(1, 5):
            optimizer.zero_grad(set_to_none=True)
            batch = build_batch(
                rows,
                sampled.images,
                cache,
                tokenizer,
                text,
                device,
                **common,
                prepared_visual=prepared,
                text_cache=text_cache,
            )
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss, parts = compute_loss(
                    model,
                    batch,
                    cache.patch_hw,
                    **weights,
                    context_batch_size=cfg["train"]["context_batch_size"],
                    context_score_weight=retrieval["context_weight"],
                    coverage_score_weight=retrieval["coverage_weight"],
                    tau_bg=retrieval["tau_bg"],
                    **context_scale_settings(retrieval),
                )
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"{phase} smoke loss is not finite")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            matched = bool(parts["context_active_fraction"] > 0)
            diagnostics = gradient_diagnostics(
                model, text, weights, matched_context=matched
            )
            log = {
                "attempt": attempt,
                "scaler_before": scaler.state_dict(),
                "gradients": diagnostics,
            }
            attempts.append(log)
            if diagnostics["ok"] and (not use_context or matched):
                scaler.step(optimizer)
                scaler.update()
                break
            if not amp or not diagnostics["nonfinite_parameters"] or attempt == 4:
                print_gradient_diagnostics(phase, "amp" if amp else "fp32", diagnostics)
                raise RuntimeError(
                    f"{phase} smoke did not produce finite, active gradients"
                )
            log["amp_backoff"] = skip_smoke_overflow(scaler, optimizer, step_counter)
        report["batches"].append(
            {
                "phase": phase,
                "loss": float(loss.detach()),
                "parts": {
                    k: float(v) for k, v in parts.items() if k != "fine_pair_counts"
                },
                "gradients": diagnostics,
                "gradient_attempts": len(attempts),
                "overflow_attempts": len(attempts) - 1,
                "attempts": attempts,
            }
        )
        publish()

    if "context" not in phases:
        retrieval = {**retrieval, "context_weight": 0.0}
    output = retrieve_rankings(
        val[:1],
        cache,
        tokenizer,
        text,
        model,
        device,
        gallery_ids=split_image_ids(data, "val"),
        **retrieval,
        state_trained=bool(cfg["loss"]["state_weight"]),
        compute_context="context" in phases,
        text_cache=text_cache,
    )
    report.update(
        ok=True,
        phase="complete",
        validation_probe={
            "queries": len(output["sample_ids"]),
            "timings_seconds": output["timings_seconds"],
        },
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_cuda_bytes=torch.cuda.max_memory_reserved(),
        final_grad_scaler=scaler.state_dict(),
    )
    return report


def main():
    from rcr.common.config import load_config
    from rcr.common.io import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "prepare-text", "smoke"))
    parser.add_argument("--config", default="configs/proposed.yaml")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.stage == "smoke":
        report = {
            "ok": False,
            "phase": "setup",
            "batches": [],
            "source_sha256": source_snapshot(Path(__file__).resolve().parents[1])[
                "sha256"
            ],
            "gpu_requested": os.environ.get("RCR_MODAL_GPU", "T4"),
        }

        def publish():
            write_json(args.report, report)
            if archive := os.environ.get("RCR_MODAL_SMOKE_REPORT_ARCHIVE"):
                write_json(archive, report)

        try:
            report = smoke(cfg, report=report, publish=publish)
            publish()
        except Exception as error:
            import torch

            report.update(
                ok=False,
                error={"type": type(error).__name__, "message": str(error)},
                peak_cuda_bytes=torch.cuda.max_memory_allocated()
                if torch.cuda.is_initialized()
                else 0,
                peak_reserved_cuda_bytes=torch.cuda.max_memory_reserved()
                if torch.cuda.is_initialized()
                else 0,
            )
            publish()
            print(
                "SMOKE_FAILED",
                json.dumps(
                    {
                        "phase": report.get("phase"),
                        "error": report["error"],
                        "peak_cuda_bytes": report["peak_cuda_bytes"],
                        "report": args.report,
                    }
                ),
                flush=True,
            )
            raise
    elif args.stage == "prepare-text":
        environment = environment_report(gpu=False)
        prepare_text(cfg)
        report = {"ok": True, "environment": environment}
    else:
        _, _, report = inspect_inputs(cfg)
    write_json(args.report, report)
    if args.stage == "smoke":
        summary = {
            key: report[key]
            for key in (
                "ok",
                "peak_cuda_bytes",
                "peak_reserved_cuda_bytes",
                "final_grad_scaler",
                "validation_probe",
            )
        }
        summary["batches"] = [
            {
                "phase": batch["phase"],
                "loss": batch["loss"],
                "parts": batch["parts"],
                "gradient_norm_l2": batch["gradients"]["finite_norm_l2"],
                "gradient_attempts": batch["gradient_attempts"],
                "overflow_attempts": batch["overflow_attempts"],
                "attempts": [
                    {
                        "attempt": attempt["attempt"],
                        "scaler_before": attempt["scaler_before"],
                        "nonfinite_parameters": attempt["gradients"][
                            "nonfinite_parameters"
                        ],
                        "amp_backoff": attempt.get("amp_backoff"),
                        "classification": attempt.get("classification"),
                    }
                    for attempt in batch["attempts"]
                ],
            }
            for batch in report["batches"]
        ]
        print(json.dumps(summary, indent=2), flush=True)
    else:
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
