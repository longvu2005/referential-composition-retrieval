"""Train or import the SigLIP 2 D + A4 checkpoint.

Training uses TRAIN only: supervised contrastive identity projections, the
residual selector, the frozen fallback grounding, then confidence, fallback
margin and A4 scale calibration on TRAIN shortlists. VAL is evaluated with the
locked recipe and calibration and recorded in ``selected.yaml``.
"""

import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch

from rcr.common.config import save_config, seed_recipe, validate_training_schedule
from rcr.common.data import (
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_inputs,
    split_samples,
)
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import resolve_device, seed_everything
from rcr.common.torch_io import save_torch
from rcr.proposed.cache.build import cache_paths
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
    ARCHITECTURE_VERSION,
    GROUNDING_TAU_BG,
    SELECTED_RETRIEVAL_KEYS,
)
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
from rcr.proposed.nn.grounding import DEFAULT_GROUNDING_CONFIG, grounding_state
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


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
    validate_training_schedule(cfg)
    cfg_dir = Path(cfg["output"]["dir"])
    if not keep_checkpoint:
        cfg["checkpoint"] = str(cfg_dir / "best.pt")
    cfg["split"] = "val"
    for key in list(cfg):
        if key.startswith("selected_"):
            del cfg[key]
    return cfg


def load_grounding_source(path, expected_sha256, config=None):
    """Frozen fallback grounding from a schema-7 or D + A4 checkpoint."""
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"grounding checkpoint {path} differs from its locked SHA-256")
    state = _load(path)
    if state.get("architecture_version") == ARCHITECTURE_VERSION:
        record = dict(state["grounding"])
        record["source_sha256"] = record.get("source_sha256", digest)
        return record
    weights = state.get("model", state)
    return {
        "state": grounding_state(weights),
        "config": dict(config or DEFAULT_GROUNDING_CONFIG),
        "source_sha256": digest,
        "source_architecture": state.get("architecture_version"),
    }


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


def import_locked_checkpoint(cfg):
    """Import the locked pilot artifacts after verifying every SHA-256 link."""
    cfg = _training_config(cfg)
    output = Path(cfg["output"]["dir"])
    require_new_run(output)
    seed = cfg["train"]["seed"]
    key = str(seed)
    locked = cfg["locked"]
    identity_lock_path = Path(locked["identity_lock"])
    identity_lock = _read(identity_lock_path)
    d_settings = identity_lock["settings"][key]["D"]
    projections_path = Path(locked["projections"])
    if sha256_file(projections_path) != identity_lock["sha256"]["projections.pt"]:
        raise ValueError("projections differ from the locked D lock")
    weights = _load(projections_path)[f"{seed}/{d_settings['round']}"]["weights"]
    recipe = seed_recipe(cfg, seed)
    if (
        d_settings["threshold"] != recipe["identity_threshold"]
        or d_settings["weights"] != recipe["fine_weights"]
    ):
        raise ValueError("configs recipe differs from the locked D settings")
    grounding_path = Path(locked["grounding_checkpoints"][key])
    grounding = load_grounding_source(
        grounding_path,
        identity_lock["grounding_checkpoint_sha256"][key],
        cfg["model"]["grounding"],
    )
    selector_path = Path(locked["selectors"])
    selector_fit = _read(locked["selector_fit"])
    if sha256_file(selector_path) != selector_fit["checkpoints"]:
        raise ValueError("selectors.pt differs from selector-fit.json")
    arm = _load(selector_path)["arms"][f"residual/{seed}"]
    fit_settings = selector_fit["arms"][f"residual/{seed}"]
    if (
        arm["settings"]["calibration"] != fit_settings["calibration"]
        or arm["settings"]["epoch"] != fit_settings["epoch"]
    ):
        raise ValueError("selector weights differ from the recorded selector fit")
    margin_path = Path(locked["margin_lock"])
    confidence_path = Path(locked["confidence_lock"])
    confidence_lock = _read(confidence_path)
    if confidence_lock["hashes"]["round1"] != sha256_file(margin_path):
        raise ValueError("confidence lock was fitted against another round-1 lock")
    confidence = confidence_lock["models"][f"D/{seed}"]
    margin = _read(margin_path)["calibration"][f"D/{seed}"]["identity_margin"]
    synchronized_path = Path(locked["synchronized_lock"])
    synchronized = _read(synchronized_path)
    if synchronized["source"]["archive_locks"]["D_lock"] != sha256_file(
        identity_lock_path
    ):
        raise ValueError("synchronized lock belongs to another D lock")
    if (
        synchronized["identity_weight"] != recipe["identity_weight"]
        or synchronized["context_weight"] != recipe["context_weight"]
    ):
        raise ValueError("configs recipe differs from the synchronized A4 lock")
    sigma = synchronized["context_scales"][f"D/{seed}"]["sigma"]
    checkpoint = build_checkpoint(
        seed=seed,
        encoder={"image": cfg["image_encoder"], "text": cfg["text_encoder"]},
        detector=cfg["detector"],
        contracts=contracts_record(),
        identity={"body": weights[0], "head": weights[1]},
        selector={
            "state": arm["weights"],
            "null": arm["settings"]["calibration"]["null"],
            "null_offset": arm["settings"]["calibration"]["null_offset"],
            "epoch": arm["settings"]["epoch"],
        },
        grounding=grounding,
        recipe=recipe,
        calibration={
            "confidence": confidence,
            "identity_margin": margin,
            "context_scale": sigma,
        },
        training={"mode": "imported-locked", "train_split_sha256": None},
        provenance={
            "identity_lock_sha256": sha256_file(identity_lock_path),
            "projections_sha256": sha256_file(projections_path),
            "projection_key": f"{seed}/{d_settings['round']}",
            "grounding_checkpoint_sha256": sha256_file(grounding_path),
            "selectors_sha256": sha256_file(selector_path),
            "selector_fit_sha256": sha256_file(locked["selector_fit"]),
            "confidence_lock_sha256": sha256_file(confidence_path),
            "margin_lock_sha256": sha256_file(margin_path),
            "synchronized_lock_sha256": sha256_file(synchronized_path),
        },
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "best.pt"
    save_torch(checkpoint, path)
    save_config(output / "config.yaml", cfg)
    print(f"Imported locked D + A4 seed {seed}: {path}", flush=True)
    if cfg.get("evaluation", {}).get("enabled", True):
        data = load_rcr_data(cfg["data"]["final_dir"], cfg["data"]["image_root"])
        _validate(cfg, output, path, data)
    return path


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


def _train_labels(data, cache, labels, codes, train_images):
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
        "confidence_queries": len(rows),
        "margin_pairs": len(gaps),
        "scale_queries": scale_queries,
    }


def train(cfg, *, resume=None, import_locked=False):
    if import_locked:
        return import_locked_checkpoint(cfg)
    cfg = _training_config(cfg)
    output = Path(cfg["output"]["dir"])
    with training_lock(output):
        if not resume:
            require_new_run(output)
        return _train(cfg, output, bool(resume))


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
    save_config(output / "config.yaml", cfg)
    labels = TrainIdentityLabels(
        data,
        cache.detections,
        settings=cfg.get("supervision", {}),
        cache_file=cfg.get("cache", {}).get("supervision_cache"),
    )
    codes = identity_codes(data)
    train_images = [cache.by_id[image] for image in split_image_ids(data, "train")]
    covered = [image for image in train_images if bool(cache.crops.covered[image])]
    signature = {
        "source": source_digest(),
        "train_split_sha256": split_fingerprint(data, "train"),
        "cache": cache.signature(),
        "native_text": prompts.signature,
        "train": cfg["train"],
        "supervision": labels.key,
        "covered_train_images": len(covered),
    }

    identity = load_stage(output, "identity", signature, resume=resume)
    if identity is None:
        slot_labels = _train_labels(data, cache, labels, codes, covered)
        tables = identity_training_slots(
            cache.slots(covered), slot_labels, cache.head_valid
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

    selector_signature = {**signature, "identity": identity["weights"]}
    selector = load_stage(output, "selector", selector_signature, resume=resume)
    if selector is None:
        settings = selector_training_settings(cfg["train"]["selector"])
        covered_set = set(covered)
        rows = selector_examples(
            split_samples(data, "train"),
            cache,
            labels,
            settings["holdout_album_modulus"],
            lambda image: image in covered_set,
        )
        examples = Examples(rows, cache, prompts, device)
        state, report = fit_selector(examples, seed, settings)
        selector = {
            "state": state,
            "null": report["calibration"]["null"],
            "null_offset": report["calibration"]["null_offset"],
            "epoch": report["epoch"],
            "report": {k: v for k, v in report.items() if k != "history"},
        }
        save_stage(output, "selector", selector_signature, selector)
        labels.save()
    print("Selector", selector["epoch"], selector["report"]["calibration"], flush=True)

    grounding_cfg = cfg["model"]
    grounding = load_grounding_source(
        grounding_cfg["grounding_checkpoint"],
        grounding_cfg.get("grounding_checkpoint_sha256"),
        grounding_cfg["grounding"],
    )
    recipe = seed_recipe(cfg, seed)
    common = {
        "seed": seed,
        "encoder": {"image": cfg["image_encoder"], "text": cfg["text_encoder"]},
        "detector": cfg["detector"],
        "contracts": contracts_record(),
        "identity": identity["weights"],
        "selector": {k: v for k, v in selector.items() if k != "report"},
        "grounding": grounding,
        "recipe": recipe,
    }
    provisional = build_checkpoint(
        **common,
        calibration={"confidence": None, "identity_margin": 1.0, "context_scale": 1.0},
        training={"mode": "provisional"},
        provenance={},
    )
    calibration_signature = {
        **selector_signature,
        "selector": selector["state"],
        "grounding": grounding["source_sha256"],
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
            "train_split_sha256": signature["train_split_sha256"],
            "cache": signature["cache"],
            "native_text": prompts.signature,
            "covered_train_images": len(covered),
            "train_images": len(train_images),
            "identity_report": identity["report"],
            "selector_report": selector["report"],
            "calibration_report": calibration["report"],
            "seconds": perf_counter() - started,
        },
        provenance={
            "source_sha256": signature["source"],
            "grounding_checkpoint": str(grounding_cfg["grounding_checkpoint"]),
            "grounding_checkpoint_sha256": grounding["source_sha256"],
        },
    )
    path = output / "best.pt"
    save_torch(checkpoint, path)
    if cfg.get("evaluation", {}).get("enabled", True):
        _validate(cfg, output, path, data)
    return path


def _validate(cfg, output, path, data):
    """Evaluate VAL with the locked recipe; bind the checkpoint in selected.yaml."""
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
