"""Fit the SigLIP 2 D + A4 model from scratch on TRAIN.

Fit grounding, identity projections and the residual selector, then calibrate
confidence, the fallback margin and A4 scale on TRAIN shortlists. Record VAL
evaluation and the selected checkpoint in ``selected.yaml``.
"""

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch

from rcr.common.config import save_config, validate_training_schedule
from rcr.common.data import (
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_inputs,
    split_samples,
)
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import numerical_runtime, resolve_device, seed_everything
from rcr.common.torch_io import save_torch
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
from rcr.proposed.resume import (
    load_stage,
    require_new_run,
    save_stage,
    source_digest,
    training_lock,
)
from rcr.proposed.selector_training import (
    Examples,
    fit_selector,
    selector_examples,
    selector_training_settings,
)
from rcr.proposed.supervision import TrainIdentityLabels, identity_codes


def _load(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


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
        cfg["checkpoint"] = str(Path(cfg["output"]["dir"]) / "best.pt")
    cfg["split"] = "val"
    for key in list(cfg):
        if key.startswith("selected_"):
            del cfg[key]
    return cfg


def _write_selection(cfg, output, checkpoint_path, data, recipe):
    selected = deepcopy(cfg)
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
    from rcr.proposed.ranking import retrieve_rankings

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
        return _train(cfg, output, resume)


def _train(cfg, output, resume):
    started = perf_counter()
    cache_paths(cfg)
    seed = cfg["train"]["seed"]
    deterministic = cfg.get("runtime", {}).get("deterministic", True)
    seed_everything(seed, deterministic=deterministic)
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
    splits = ["train"]
    if cfg.get("evaluation", {}).get("enabled", True) and data.splits["val"]:
        splits.append("val")
    gallery, references = cache_coverage(data, cache.detections, splits)
    cache.require(gallery, references)
    samples, texts = split_prompts(data, splits)
    text_cache.validate_samples(samples)
    if missing := prompts.missing(texts):
        raise ValueError(
            f"{len(missing)} native prompts missing; run build-cache --cache-stage text"
        )

    save_config(output / "config.yaml", cfg)
    print(
        f"TRAIN: {len(train_samples)} queries, {len(train_images)} images, "
        f"seed {seed}, {device}, output {output}",
        flush=True,
    )
    labels = TrainIdentityLabels(
        data,
        cache.detections,
        settings=cfg.get("supervision", {}),
        cache_file=cfg.get("cache", {}).get("supervision_cache"),
    )
    codes = identity_codes(data)
    ground_config = cfg["model"]["grounding"]
    runtime = numerical_runtime(device)
    signature = {
        "source": source_digest(),
        "train_split_sha256": split_fingerprint(data, "train"),
        "cache": cache.signature(),
        "native_text": prompts.signature,
        "token_text": text_cache.signature,
        "train": cfg["train"],
        "supervision": labels.key,
        "runtime": runtime,
        "grounding_config": ground_config,
    }

    grounding = load_stage(output, "grounding", signature, resume=resume)
    if grounding is None:
        model, report = fit_grounding(
            train_samples,
            cache,
            text_cache,
            labels,
            seed,
            ground_config,
            cfg["train"]["grounding"],
            device,
        )
        grounding = {"model": model, "report": report}
        save_stage(output, "grounding", signature, grounding)
        labels.save()
    print("Grounding", grounding["report"], flush=True)

    identity = load_stage(output, "identity", signature, resume=resume)
    if identity is None:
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
            cfg["train"]["identity"],
            device,
        )
        identity = {"weights": weights, "report": report}
        save_stage(output, "identity", signature, identity)
        labels.save()
    print("Identity D", identity["report"], flush=True)

    selector = load_stage(output, "selector", signature, resume=resume)
    if selector is None:
        settings = selector_training_settings(cfg["train"]["selector"])
        rows = selector_examples(
            train_samples,
            cache,
            labels,
            settings["holdout_album_modulus"],
            lambda image: bool(cache.crops.covered[image]),
        )
        if not rows:
            raise ValueError("selector fit needs eligible queries in TRAIN")
        examples = Examples(rows, cache, prompts, device)
        state, report = fit_selector(examples, seed, settings)
        selector = {
            "state": state,
            "null": report["calibration"]["null"],
            "null_offset": report["calibration"]["null_offset"],
            "epoch": report["epoch"],
            "report": {k: v for k, v in report.items() if k != "history"},
        }
        save_stage(output, "selector", signature, selector)
        labels.save()
    print("Selector", selector["epoch"], selector["report"]["calibration"], flush=True)

    recipe = recipe_values(cfg["recipe"])
    common = {
        "seed": seed,
        "encoder": {"image": cfg["image_encoder"], "text": cfg["text_encoder"]},
        "detector": cfg["detector"],
        "contracts": contracts_record(),
        "identity": identity["weights"],
        "selector": {k: v for k, v in selector.items() if k != "report"},
        "grounding": grounding["model"],
        "recipe": recipe,
    }
    provisional = build_checkpoint(
        **common,
        calibration={"confidence": None, "identity_margin": 1.0, "context_scale": 1.0},
        training={"mode": "provisional"},
        provenance={},
    )
    calibration_signature = {
        **signature,
        "identity": common["identity"],
        "selector": common["selector"],
        "grounding": common["grounding"],
        "recipe": recipe,
        "retrieval": cfg.get("retrieval", {}),
    }
    calibration = load_stage(
        output, "calibration", calibration_signature, resume=resume
    )
    if calibration is None:
        model = RCRModel.from_checkpoint(provisional, device)
        values, report = _calibrate(
            cfg, data, cache, model, prompts, text_cache, labels, codes, device
        )
        calibration = {"values": values, "report": report}
        save_stage(output, "calibration", calibration_signature, calibration)
        labels.save()
    print("Calibration", calibration["report"], flush=True)
    checkpoint = build_checkpoint(
        **common,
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
            "runtime": runtime,
        },
    )
    path = output / "best.pt"
    save_torch(checkpoint, path)
    if cfg.get("evaluation", {}).get("enabled", True):
        _validate(cfg, output, path, data)
    return path


def _validate(cfg, output, path, data):
    """Evaluate the trained checkpoint on VAL and record its selection."""
    from rcr.evaluation.runner import evaluate_run
    from rcr.proposed.retrieve import retrieve

    run_cfg = deepcopy(cfg)
    run_cfg["checkpoint"] = str(path)
    run_cfg["split"] = "val"
    run_cfg["output"] = {"dir": str(output / "selected")}
    if not split_inputs(data, "val"):
        return None
    retrieve(run_cfg)
    metrics = evaluate_run(run_cfg, data=data)
    checkpoint = _load(path)
    _write_selection(cfg, output, path, data, checkpoint["recipe"])
    write_json(
        output / "validation.json",
        {"checkpoint_sha256": sha256_file(path), "overall": metrics["overall"]},
    )
    return metrics
