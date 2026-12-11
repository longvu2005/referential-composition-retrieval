"""Fit the SigLIP 2 D + A4 model from scratch on TRAIN.

Fit grounding, identity projections and the residual selector, then calibrate
confidence, the fallback margin and A4 scale on TRAIN shortlists. Record VAL
evaluation and the selected checkpoint in ``selected.yaml``.
"""

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch

from rcr.common.config import (
    load_config,
    save_config,
    training_operation_settings,
    validate_training_schedule,
)
from rcr.common.data import (
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_samples,
)
from rcr.common.io import save_results, sha256_file, write_json
from rcr.common.runtime import numerical_runtime, resolve_device, seed_everything
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import (
    candidate_cutoffs,
    evaluate_retrieval_output,
    selection_metrics,
)
from rcr.evaluation.provenance import retrieval_metadata
from rcr.evaluation.runner import save_evaluation
from rcr.proposed.cache.build import cache_coverage, cache_paths, split_prompts
from rcr.proposed.cache.crops import CROP_POLICY
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.calibration import (
    album,
    calibration_training_settings,
    context_scale,
    fit_confidence,
    identity_margin,
    link_labels,
)
from rcr.proposed.conditions import condition
from rcr.proposed.contracts import (
    GROUNDING_TAU_BG,
    SELECTED_RETRIEVAL_KEYS,
    recipe_values,
)
from rcr.proposed.grounding_training import fit_grounding
from rcr.proposed.identity import (
    identity_training_slots,
    train_identity_projections,
)
from rcr.proposed.nn.encoders import (
    NATIVE_TEXT_POLICY,
    TEXT_POLICY,
    NativeTextCache,
    QueryTextCache,
    check_encoder_config,
)
from rcr.proposed.nn.model import RCRModel, build_checkpoint
from rcr.proposed.ranking import retrieval_settings, retrieve_rankings
from rcr.proposed.resume import require_new_run, source_digest, training_lock
from rcr.proposed.selector_training import (
    Examples,
    fit_selector,
    selector_examples,
    selector_training_settings,
)
from rcr.proposed.supervision import TrainIdentityLabels, identity_codes
from rcr.proposed.training_run import TrainingInterrupted, TrainingRun


def contracts_record():
    return {
        "crop_preprocessing": CROP_POLICY,
        "token_text_policy": TEXT_POLICY,
        "native_text_policy": NATIVE_TEXT_POLICY,
        "grounding_tau_bg": GROUNDING_TAU_BG,
    }


def _training_config(cfg, *, keep_checkpoint=False):
    cfg = deepcopy(cfg)
    check_encoder_config(cfg)
    if not keep_checkpoint:
        validate_training_schedule(cfg)
        cfg.update(training_operation_settings(cfg))
        cfg["retrieval"] = retrieval_settings(cfg.get("retrieval"))
        name = "best.pt" if cfg["evaluation"]["enabled"] else "last.pt"
        cfg["checkpoint"] = str(Path(cfg["output"]["dir"]) / name)
    cfg["split"] = "val"
    for key in list(cfg):
        if key.startswith("selected_"):
            del cfg[key]
    return cfg


def _write_selection(cfg, output, checkpoint_path, data, recipe):
    selected = deepcopy(cfg)
    selected["output"]["dir"] = str(output / "selected")
    selected["checkpoint"] = str(checkpoint_path)
    selected["selected_checkpoint_sha256"] = sha256_file(checkpoint_path)
    selected["selected_validation_sha256"] = split_fingerprint(data, "val")
    selected["selected_retrieval"] = {
        key: recipe[key] for key in SELECTED_RETRIEVAL_KEYS
    }
    save_config(output / "selected.yaml", selected)
    return selected


def recalibrate(cfg):
    """Refit TRAIN calibration for an existing checkpoint into output.dir/best.pt."""
    from rcr.proposed.retrieve import load_checkpoint

    cfg = _training_config(cfg, keep_checkpoint=True)
    source, source_sha256 = load_checkpoint(cfg["checkpoint"])
    output = Path(cfg["output"]["dir"])
    require_new_run(output)
    device = resolve_device(cfg)
    seed_everything(
        source["seed"], deterministic=cfg["runtime"].get("deterministic", True)
    )
    data = load_rcr_data(cfg["data"]["final_dir"], cfg["data"]["image_root"])
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    prompts = NativeTextCache(cfg["data"]["native_text_cache"])
    text_cache = QueryTextCache(cfg["data"]["text_cache"])
    labels = TrainIdentityLabels(
        data,
        cache.detections,
        settings=cfg.get("supervision", {}),
        cache_file=cfg.get("cache", {}).get("supervision_cache"),
    )
    model = RCRModel.from_checkpoint(source, device)
    values, report = _calibrate(
        cfg,
        data,
        cache,
        model,
        prompts,
        text_cache,
        labels,
        identity_codes(data),
        device,
    )
    labels.save()
    checkpoint = build_checkpoint(
        **{
            key: source[key]
            for key in (
                "seed",
                "encoder",
                "detector",
                "contracts",
                "identity",
                "selector",
                "grounding",
                "recipe",
            )
        },
        calibration=values,
        training={
            **source["training"],
            "mode": "recalibrated",
            "calibrated_from": source_sha256,
            "train_split_sha256": split_fingerprint(data, "train"),
            "calibration_report": report,
        },
        provenance=source["provenance"],
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "best.pt"
    save_torch(checkpoint, path)
    save_config(output / "config.yaml", {**cfg, "checkpoint": str(path)})
    print(f"Recalibrated {source_sha256} -> {path}", flush=True)
    return path


def train_slot_labels(cache, labels, codes, train_images):
    values = torch.full((int(cache.offsets[-1]),), -1, dtype=torch.long)
    for image in train_images:
        first, last = cache.offsets[image : image + 2].tolist()
        values[first:last] = torch.tensor(
            [codes.get(identity, 0) if identity else -1 for identity in labels(image)],
            dtype=torch.long,
        )
    return values


def _calibrate(cfg, data, cache, model, prompts, text_cache, labels, codes, device):
    """Fit confidence, fallback margin and A4 scale on TRAIN shortlists."""
    settings = calibration_training_settings(cfg["train"]["calibration"])
    samples = split_samples(data, "train")
    collected = []
    retrieve_rankings(
        samples,
        cache,
        model,
        prompts,
        text_cache,
        device,
        gallery_ids=split_image_ids(data, "train"),
        description="TRAIN calibration",
        settings=cfg.get("retrieval", {}),
        collect=collected,
    )
    threshold = model.recipe["identity_threshold"]
    rows, gaps, h_bound, support = [], [], [], []

    def slot_codes(image):
        return torch.tensor(
            [codes.get(identity, 0) if identity else 0 for identity in labels(image)],
            dtype=torch.long,
        )

    for sample, item in zip(samples, collected, strict=True):
        h_bound.append(item["h_bound"])
        support.append(item["support"])
        if not item["eligible"] or not item["complete"].any():
            continue
        reference = cache.by_id[sample["query_image_id"]]
        reference_labels = slot_codes(reference)
        groups = [
            torch.tensor([codes.get(str(pid), -1) for pid in subject["identity_ids"]])
            for subject in sample["subjects"]
        ]
        complete = item["complete"]
        targets = item["targets"][complete]
        slots = item["target_slots"][complete]
        target_labels = torch.stack(
            [slot_codes(int(t))[s] for t, s in zip(targets, slots, strict=True)]
        )
        member = item["membership"].gt(0)
        if item["features"] is not None:
            sources = member.long().argmax(1)
            rows.append(
                {
                    "x": item["features"],
                    "label": link_labels(
                        groups, reference_labels, sources, target_labels
                    ),
                    "album": album(sample["query_image_id"]),
                }
            )
        if condition(sample) is None or any(len(group) != 1 for group in groups):
            continue
        expected = torch.stack([torch.isin(reference_labels, g) for g in groups])
        if (member & expected).any(1).sum() != 2:
            continue
        correct = target_labels.eq(torch.cat(groups)).all(1)
        gaps.extend((item["minimum"][complete][correct] - threshold).tolist())
    confidence = fit_confidence(
        rows, settings["confidence_l2"], settings["diagnostic_album_modulus"]
    )
    margin = identity_margin(gaps, settings["margin_floor"])
    scale, scale_queries = context_scale(
        torch.stack(h_bound),
        torch.stack(support),
        settings["scale_min_candidates"],
        settings["scale_floor"],
    )
    return {
        "confidence": confidence,
        "identity_margin": margin,
        "context_scale": scale,
    }, {
        "queries": len(samples),
        "confidence_queries": len(rows),
        "margin_pairs": len(gaps),
        "scale_queries": scale_queries,
    }


def train(cfg, *, resume=False):
    cfg = _training_config(cfg)
    output = Path(cfg["output"]["dir"])
    with training_lock(output):
        if not resume:
            require_new_run(output)
        try:
            return _train(cfg, output, resume)
        except TrainingInterrupted:
            return output / "last.pt"


def _train(cfg, output, resume):
    cache_paths(cfg)
    seed = cfg["train"]["seed"]
    seed_everything(seed, deterministic=cfg["runtime"].get("deterministic", True))
    device = resolve_device(cfg)
    data_cfg = cfg["data"]
    data = load_rcr_data(data_cfg["final_dir"], data_cfg["image_root"])
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    cache.detections.check_config(cfg["detector"], current=True)
    if cache.encoder != cfg["image_encoder"]:
        raise ValueError("crop/scene cache image encoder differs from config")
    prompts = NativeTextCache(data_cfg["native_text_cache"])
    text_cache = QueryTextCache(
        data_cfg["text_cache"], lru_mib=cfg.get("cache", {}).get("text_lru_mib", 256)
    )
    train_samples = split_samples(data, "train")
    train_images = [cache.by_id[image] for image in split_image_ids(data, "train")]
    if not train_samples or len(train_images) < 2:
        raise ValueError("training needs TRAIN queries and at least two gallery images")
    val_samples = []
    splits = ["train"]
    if cfg["evaluation"]["enabled"]:
        val_samples = split_samples(data, "val")
        if not val_samples:
            raise ValueError("validation requires a nonempty VAL split")
        splits.append("val")
    gallery, references = cache_coverage(data, cache.detections, splits)
    cache.require(gallery, references)
    samples, texts = split_prompts(data, splits)
    text_cache.validate_samples(samples)
    if missing := prompts.missing(texts):
        raise ValueError(
            f"{len(missing)} native prompts missing; run build-cache --cache-stage text"
        )

    labels = TrainIdentityLabels(
        data,
        cache.detections,
        settings=cfg.get("supervision", {}),
        cache_file=cfg.get("cache", {}).get("supervision_cache"),
    )
    signature = {
        "source": source_digest(),
        "train_split_sha256": split_fingerprint(data, "train"),
        "val_split_sha256": split_fingerprint(data, "val") if val_samples else None,
        "cache": cache.signature(),
        "native_text": prompts.signature,
        "token_text": text_cache.signature,
        "train": cfg["train"],
        "supervision": labels.key,
        "runtime": numerical_runtime(device),
        "grounding_config": cfg["model"]["grounding"],
        "recipe": recipe_values(cfg["recipe"]),
        "retrieval": cfg["retrieval"],
        "evaluation": cfg["evaluation"],
    }

    run = TrainingRun(cfg, output, signature, device, resume=resume)
    if run.finished_checkpoint is not None:
        run.restore_logs()
        if _ensure_selection(run, data, cache, prompts, text_cache, val_samples):
            run.save(reason="completed", checkpoint=run.finished_checkpoint)
        return Path(cfg["checkpoint"])

    save_config(output / "config.yaml", cfg)
    write_json(output / "runtime.json", {**signature["runtime"], "seed": seed})
    write_json(
        output / "training_data.json",
        {
            "split": "train",
            "queries": len(train_samples),
            "gallery": len(train_images),
            "train_sha256": signature["train_split_sha256"],
        },
    )
    run.save()
    run.restore_logs()
    print(
        f"Training {len(train_samples)} queries on {device} "
        f"with seed {seed} in {output}",
        flush=True,
    )
    with run:
        run.start_tracking(
            train_queries=len(train_samples), val_queries=len(val_samples)
        )
        run.check_interrupt()
        return _fit_stages(
            run,
            data,
            cache,
            prompts,
            text_cache,
            labels,
            train_samples,
            train_images,
            val_samples,
            signature,
        )


def _fit_stages(
    run,
    data,
    cache,
    prompts,
    text_cache,
    labels,
    train_samples,
    train_images,
    val_samples,
    signature,
):
    started = perf_counter()
    cfg, device = run.cfg, run.device
    settings = cfg["train"]
    seed = settings["seed"]
    codes = identity_codes(data)

    def fit_grounding_stage():
        model, report = fit_grounding(
            train_samples,
            cache,
            text_cache,
            labels,
            seed,
            cfg["model"]["grounding"],
            settings["grounding"],
            device,
            run=run,
        )
        labels.save()
        return {"model": model, "report": report}

    grounding = run.stage("grounding", signature, fit_grounding_stage)
    print("Grounding", grounding["report"], flush=True)

    def fit_identity_stage():
        slot_labels = train_slot_labels(cache, labels, codes, train_images)
        tables = identity_training_slots(
            cache.slots(train_images), slot_labels, cache.head_valid
        )
        weights, report = train_identity_projections(
            cache.crops.body,
            cache.crops.head,
            slot_labels,
            tables,
            seed,
            settings["identity"],
            device,
            run=run,
        )
        labels.save()
        return {"weights": weights, "report": report}

    identity = run.stage("identity", signature, fit_identity_stage)
    print("Identity D", identity["report"], flush=True)

    common = {
        "seed": seed,
        "encoder": {"image": cfg["image_encoder"], "text": cfg["text_encoder"]},
        "detector": cfg["detector"],
        "contracts": contracts_record(),
        "identity": identity["weights"],
        "grounding": grounding["model"],
        "recipe": signature["recipe"],
    }

    def checkpoint_for(selector, calibration):
        return build_checkpoint(
            **common,
            selector={k: v for k, v in selector.items() if k != "report"},
            calibration=calibration["values"],
            training={
                "mode": "trained",
                "initialization": "random",
                "train_split_sha256": signature["train_split_sha256"],
                "cache": signature["cache"],
                "native_text": prompts.signature,
                "token_text": text_cache.signature,
                "covered_train_images": len(train_images),
                "train_images": len(train_images),
                "train_queries": len(train_samples),
                "grounding_report": grounding["report"],
                "identity_report": identity["report"],
                "selector_report": selector["report"],
                "calibration_report": calibration["report"],
                "seconds": perf_counter() - started,
            },
            provenance={
                "source_sha256": signature["source"],
                "runtime": signature["runtime"],
            },
        )

    def calibrate_selector(selector):
        provisional = build_checkpoint(
            **common,
            selector={k: v for k, v in selector.items() if k != "report"},
            calibration={
                "confidence": None,
                "identity_margin": 1.0,
                "context_scale": 1.0,
            },
            training={"mode": "provisional"},
            provenance={},
        )
        model = RCRModel.from_checkpoint(provisional, device)
        values, report = _calibrate(
            cfg, data, cache, model, prompts, text_cache, labels, codes, device
        )
        labels.save()
        return {"values": values, "report": report}

    def validate_epoch(state, report):
        epoch = report["epoch"]
        if (
            epoch % cfg["evaluation"]["every_epochs"]
            and epoch != settings["selector"]["epochs"]
        ):
            return None
        selector = _selector_record(state, report)
        calibration = calibrate_selector(selector)
        candidate = checkpoint_for(selector, calibration)
        metrics = _validate_candidate(
            run,
            candidate,
            data,
            cache,
            prompts,
            text_cache,
            val_samples,
            epoch=run.epoch,
        )
        run.progress["last_validation"] = calibration
        return metrics

    def fit_selector_stage():
        selector_settings = selector_training_settings(settings["selector"])
        rows = selector_examples(
            train_samples,
            cache,
            labels,
            selector_settings["holdout_album_modulus"],
            lambda image: bool(cache.crops.covered[image]),
        )
        if not rows:
            raise ValueError("selector fit needs eligible queries in TRAIN")
        state, report = fit_selector(
            Examples(rows, cache, prompts, device),
            seed,
            selector_settings,
            run=run,
            validate_epoch=validate_epoch if val_samples else None,
        )
        labels.save()
        return _selector_record(state, report)

    selector = run.stage("selector", signature, fit_selector_stage)
    print("Selector", selector["epoch"], selector["report"]["calibration"], flush=True)

    calibration_signature = {
        **signature,
        "identity": identity["weights"],
        "selector": selector,
        "grounding": grounding["model"],
    }

    def fit_calibration_stage():
        if val_samples:
            # The final selector epoch already ran TRAIN calibration before VAL.
            return run.progress["last_validation"]
        return calibrate_selector(selector)

    calibration = run.stage("calibration", calibration_signature, fit_calibration_stage)
    print("Calibration", calibration["report"], flush=True)
    _ensure_selection(run, data, cache, prompts, text_cache, val_samples)
    checkpoint = checkpoint_for(selector, calibration)
    run.save(reason="completed", checkpoint=checkpoint)
    return Path(cfg["checkpoint"])


def _selector_record(state, report):
    return {
        "state": state,
        "null": report["calibration"]["null"],
        "null_offset": report["calibration"]["null_offset"],
        "epoch": report["epoch"],
        "report": {k: v for k, v in report.items() if k != "history"},
    }


def _validate_candidate(
    run,
    checkpoint,
    data,
    cache,
    prompts,
    text_cache,
    samples,
    *,
    epoch,
    restore=False,
):
    cfg, device, output = run.cfg, run.device, run.output
    started = perf_counter()
    model = RCRModel.from_checkpoint(checkpoint, device)
    rankings = retrieve_rankings(
        samples,
        cache,
        model,
        prompts,
        text_cache,
        device,
        gallery_ids=split_image_ids(data, "val"),
        description="VAL",
        settings=cfg["retrieval"],
    )
    elapsed = perf_counter() - started
    top_m = checkpoint["recipe"]["top_m"]
    cutoffs = sorted({*candidate_cutoffs(cfg), top_m})
    metrics = evaluate_retrieval_output(data, samples, rankings, cutoffs, split="val")
    score = selection_metrics(metrics)
    print(
        f"epoch {epoch}: calibrated val Full-mAP={score['full_map']:.4f}, "
        f"macro={score['macro_full_map']:.4f}, score={score['checkpoint_score']:.4f}",
        flush=True,
    )
    epoch_dir = output / "evaluation" / f"epoch_{epoch:03d}"
    write_json(
        epoch_dir / "metrics.json",
        {
            **metrics,
            "selection": score,
            "checkpoint_fingerprint": checkpoint["fingerprint"],
        },
    )

    best = run.progress["best"]
    if restore or best is None or score["checkpoint_score"] > best["checkpoint_score"]:
        path = output / "best.pt"
        save_torch(checkpoint, path)
        digest = sha256_file(path)
        selected_cfg = {
            **cfg,
            "checkpoint": str(path),
            "output": {"dir": str(output / "selected")},
        }
        metadata = retrieval_metadata(
            data,
            selected_cfg,
            rankings,
            checkpoint,
            checkpoint_sha256=digest,
            device=device,
            elapsed_seconds=elapsed,
            caches={
                **cache.signature(),
                "token_text": text_cache.signature,
                "native_text": prompts.signature,
            },
        )
        metadata["selection"] = {"epoch": epoch, **score}
        rankings["provenance"] = metadata
        save_results(output / "selected" / "val", rankings, metadata)
        save_evaluation(selected_cfg, metrics, metadata=metadata)
        _write_selection(cfg, output, path, data, checkpoint["recipe"])
        write_json(
            output / "validation.json",
            {
                "checkpoint_sha256": digest,
                "epoch": epoch,
                "overall": metrics["overall"],
                **score,
            },
        )
        best = {"epoch": epoch, "checkpoint": checkpoint, "sha256": digest, **score}
        run.progress["best"] = best
        run.track_best(best)
    return {
        **score,
        "id_map": metrics["overall"]["id_map"],
        "full_r1": metrics["overall"]["full_r1"],
        "candidate_recall": metrics["overall"][f"candidate_recall_{top_m}"],
        **{
            f"full_map_{case.lower()}": values["full_map"]
            for case, values in metrics["by_case"].items()
        },
    }


def _ensure_selection(run, data, cache, prompts, text_cache, samples):
    """Verify the selected checkpoint and recover any missing VAL artifacts."""
    best = run.progress["best"]
    if best is None:
        if samples:
            raise ValueError("completed training is missing a VAL checkpoint selection")
        return False
    output = run.output
    path = output / "best.pt"
    selection = output / "selected.yaml"
    if path.is_file() and sha256_file(path) != best["sha256"]:
        raise ValueError("best.pt differs from the completed training run")
    if (
        selection.is_file()
        and load_config(selection).get("selected_checkpoint_sha256") != best["sha256"]
    ):
        raise ValueError("selected.yaml differs from the completed training run")
    results = output / "selected" / "val"
    if not all(
        member.is_file()
        for member in (
            path,
            selection,
            output / "validation.json",
            *(results / name for name in ("rankings.pt", "run.json", "metrics.json")),
        )
    ):
        _validate_candidate(
            run,
            best["checkpoint"],
            data,
            cache,
            prompts,
            text_cache,
            samples,
            epoch=best["epoch"],
            restore=True,
        )
        return True
    return False
