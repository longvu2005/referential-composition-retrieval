"""Train the proposed model with cached visual features and a paired text tower."""

import hashlib
import json
import math
import uuid
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from tqdm import tqdm

from rcr.common.config import (
    checkpoint_settings,
    save_config,
    validate_training_schedule,
)
from rcr.common.data import (
    inference_samples,
    load_rcr_data,
    split_image_ids,
    split_samples,
)
from rcr.common.io import atomic_write_text, sha256_file, write_json
from rcr.common.runtime import derived_generator, resolve_device, seed_everything
from rcr.common.tensor_checks import TensorChecks, check_tensor
from rcr.common.torch_io import save_torch
from rcr.dataset.audit import negative_exclusions
from rcr.evaluation.evaluate import selection_metrics
from rcr.evaluation.provenance import digest_json, retrieval_metadata
from rcr.proposed.batch import build_batch, prepare_visual_batch
from rcr.proposed.cache.build import (
    cache_paths,
    check_cache_config,
    check_query_text_config,
)
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.calibration import (
    calibrate_rankings,
    save_selection,
    write_calibration,
)
from rcr.proposed.contracts import CALIBRATED_RETRIEVAL_KEYS
from rcr.proposed.diagnostics import validation_diagnostics
from rcr.proposed.identity import IdentityCropSampler, identity_sampling_settings
from rcr.proposed.losses import FINE_COUNT_FIELDS, compute_loss, loss_settings
from rcr.proposed.matching import matching_settings
from rcr.proposed.nn.encoders import (
    QueryTextCache,
    check_encoder_config,
    load_text_encoder_state,
    load_text_modules,
    text_encoder_state,
    text_lora_settings,
)
from rcr.proposed.nn.model import DEFAULT_COARSE_BETA, RCRModel
from rcr.proposed.prefetch import OrderedPrefetch, VisualStager
from rcr.proposed.ranking import (
    mine_hard_negatives,
    retrieval_settings,
    retrieve_rankings,
)
from rcr.proposed.resume import (
    TrainingControl,
    TrainingProgress,
    checkpoint_version,
    cleanup_validation_caches,
    load_resume,
    require_new_run,
    restore_history,
    restore_rng,
    resume_signature,
    training_lock,
    training_state,
    verify_best,
    verify_resume,
)
from rcr.proposed.sampling import (
    CONTEXT_CANDIDATES,
    CandidateIndex,
    annotation_candidate_pools,
    choose_reciprocal_pairs,
    natural_condition_negatives,
    reciprocal_condition_options,
    reciprocal_training_batches,
    reviewed_candidate_pools,
    sample_candidates,
    sampling_settings,
)
from rcr.proposed.scores import BOUNDED_SCORE_MODE, context_scale_settings
from rcr.proposed.supervision import TrainSupervision

DEFAULT_TEXT_LORA_LR = 1e-4


def _grad_scaler(enabled):
    if hasattr(getattr(torch, "amp", None), "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _wandb_run(cfg, output, cache, num_train_samples, num_val_samples, progress):
    """Start optional experiment tracking without exposing local data paths."""
    wandb_cfg = cfg.get("wandb", {})
    if not wandb_cfg.get("enabled", False):
        return None
    project = wandb_cfg.get("project", "referential-composition-retrieval")
    if progress.wandb_project is not None and progress.wandb_project != project:
        raise ValueError("resume must retain the W&B project or disable tracking")
    resuming = progress.wandb_id is not None
    progress.wandb_id = progress.wandb_id or uuid.uuid4().hex[:8]
    progress.wandb_project = project

    log_every = int(wandb_cfg.get("log_every_steps", 20))
    if log_every < 1:
        raise ValueError("wandb.log_every_steps must be at least 1")

    try:
        import wandb
    except ImportError as error:
        raise RuntimeError(
            "W&B tracking is enabled but wandb is not installed; "
            "install the proposed dependencies or set wandb.enabled=false"
        ) from error

    tracked_config = {
        key: cfg[key]
        for key in (
            "model",
            "train",
            "optimizer",
            "loss",
            "retrieval",
            "candidate_ks",
        )
    }
    tracked_config.update(
        optimizer={
            **cfg["optimizer"],
            "schedule": "cosine",
            "min_lr_ratio": cfg["optimizer"].get("min_lr_ratio", 0.1),
        },
        evaluation=cfg.get("evaluation", {"enabled": False}),
        cache={
            "id": cache.cache_id,
            "scene_id": cache.scene_cache_id,
            "detection_id": cache.detection_cache_id,
            "patch_hw": list(cache.patch_hw),
            "scene_dim": cache.scene_dim,
            "person_dim": cache.person_dim,
            "encoders": cache.encoder_metadata,
        },
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
    )
    run = wandb.init(
        project=project,
        id=progress.wandb_id,
        **(
            {"resume": "allow"}
            if resuming and wandb_cfg.get("mode", "online") == "online"
            else {}
        ),
        name=wandb_cfg.get("name"),
        mode=wandb_cfg.get("mode", "online"),
        dir=str(output),
        config=tracked_config,
    )
    if run is None:
        raise RuntimeError("wandb.init() did not return a run")
    run.define_metric("global_step")
    run.define_metric("train/*", step_metric="global_step")
    run.define_metric("epoch")
    run.define_metric("epoch/*", step_metric="epoch")
    run.define_metric("val/*", step_metric="epoch")
    return run


def _gradient_norm(*modules):
    """Compute the global L2 gradient norm without changing gradients."""
    squared_norms = []
    for module in modules:
        for parameter in module.parameters():
            if parameter.grad is not None:
                squared_norms.append(parameter.grad.detach().float().square().sum())
    if not squared_norms:
        parameter = next((p for module in modules for p in module.parameters()), None)
        return torch.zeros(()) if parameter is None else parameter.new_zeros(())
    return torch.stack(squared_norms).sum().sqrt()


def build_optimizer(model, text_encoder, config):
    """Keep distinct rates for the model, text projection and text adapters."""
    groups = [
        {
            "params": [p for p in model.parameters() if p.requires_grad],
            "lr": config["lr"],
        },
        {"params": text_encoder.proj.parameters(), "lr": config["text_lr"]},
    ]
    adapters = [
        parameter
        for _, parameter in text_encoder.named_lora_parameters()
        if parameter.requires_grad
    ]
    if adapters:
        groups.append(
            {"params": adapters, "lr": config.get("text_lora_lr", DEFAULT_TEXT_LORA_LR)}
        )
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def split_reasoning_binding(model, optimizer):
    """Add the cloned binding to the model group with fresh optimizer state."""
    if model.split_reasoning_binding():
        optimizer.param_groups[0]["params"].extend(
            p for p in model.reasoning_binding.parameters() if p.requires_grad
        )


def _record_fine_counts(totals, rows, counts):
    fields = ("fine_queries", *FINE_COUNT_FIELDS)
    for row, query_counts in zip(rows, counts.tolist(), strict=True):
        case = totals.setdefault(row["case_type"], dict.fromkeys(fields, 0))
        for name, count in zip(fields, (1, *query_counts), strict=True):
            case[name] += int(count)


def _fine_epoch_metrics(totals):
    if not totals:
        return {}
    overall = {
        name: sum(row[name] for row in totals.values())
        for name in ("fine_queries", *FINE_COUNT_FIELDS)
    }
    groups = {"": overall, **{f"_{case.lower()}": row for case, row in totals.items()}}
    metrics = {}
    for suffix, row in groups.items():
        metrics.update({f"{name}{suffix}": value for name, value in row.items()})
        metrics[f"fine_effective_fraction{suffix}"] = (
            row["fine_effective_queries"] / row["fine_queries"]
        )
    return metrics


def _evaluate(
    samples,
    data,
    cache,
    tokenizer,
    text_encoder,
    text_cache,
    model,
    device,
    cfg,
    epoch,
    output,
    *,
    state_trained,
):
    started = perf_counter()
    base_validation = model.body_head and model.binding_shared
    retrieval = cfg["retrieval"]
    if base_validation:
        retrieval = {**retrieval, "context_weight": 0.0, "compute_context": False}
    directory = output / "evaluation" / f"epoch_{epoch:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    pending = directory / "pending_validation.pt"
    checkpoint_sha256 = sha256_file(output / "last.pt")
    if pending.is_file():
        saved = torch.load(pending, map_location="cpu", weights_only=True)
        if saved.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError("pending validation cache differs from last.pt")
        rankings = saved["rankings"]
    else:
        rankings = retrieve_rankings(
            samples,
            cache,
            tokenizer,
            text_encoder,
            model,
            device,
            gallery_ids=split_image_ids(data, "val"),
            text_cache=text_cache,
            description=f"val epoch {epoch}",
            state_trained=state_trained,
            **retrieval,
        )
        save_torch(
            {"checkpoint_sha256": checkpoint_sha256, "rankings": rankings}, pending
        )
        print("RCR_VALIDATION_CACHE " + str(pending), flush=True)
    # An untrained H must never choose the base checkpoint.
    grid = {"context_weights": [0.0]} if base_validation else {}
    selection = calibrate_rankings(rankings, data, samples, cfg, **grid)
    selection.output["provenance"]["elapsed_seconds"] = perf_counter() - started
    write_json(
        directory / "val_metrics.json",
        {key: selection.metrics[key] for key in ("overall", "by_case")},
    )
    write_calibration(directory, selection, epoch=epoch)
    return selection


def _make_checkpoint(
    *,
    epoch,
    model,
    text_encoder,
    tokenizer,
    cfg,
    cache,
    dim,
    scene_dim,
    person_dim,
    best,
    state_pairs,
    validation=None,
):
    return {
        "epoch": epoch,
        "model": model.state_dict(),
        "text_encoder": text_encoder_state(text_encoder, tokenizer),
        "text_model_revision": getattr(
            text_encoder.backbone.config, "_commit_hash", None
        ),
        "config": {
            **cfg,
            "model": {
                **cfg["model"],
                "text_lora": dict(text_encoder.lora),
                "fine_matching": dict(model.fine_matching),
            },
            "retrieval": {
                **cfg["retrieval"],
                **(
                    {"context_weight": 0.0}
                    if model.body_head and model.binding_shared
                    else {}
                ),
            },
        },
        "dim": dim,
        "input_dim": scene_dim,
        "person_input_dim": person_dim,
        "native_input_dim": model.native_input_dim,
        "global_dim": model.global_dim,
        "encoder_metadata": cache.encoder_metadata,
        "cache_id": cache.cache_id,
        "scene_cache_id": cache.scene_cache_id,
        "detection_cache_id": cache.detection_cache_id,
        "native_cache": cache.native.metadata,
        "architecture_version": model.architecture_version,
        "person_views": "body_head" if model.body_head else "body",
        "binding_shared": model.binding_shared,
        "representation": "shared_person",
        "best_epoch": best["epoch"],
        "best_full_map": best["full_map"],
        "best_macro_full_map": best["macro_full_map"],
        "best_score": best["score"],
        **{f"best_{key}": best.get(key) for key in CALIBRATED_RETRIEVAL_KEYS},
        "validation": validation,
        "state_supervised_pairs": state_pairs,
    }


def _training_config(cfg):
    check_encoder_config(cfg)
    lora = text_lora_settings(cfg["model"].get("text_lora"))
    optimizer = cfg["optimizer"]
    if lora["enabled"]:
        lr = optimizer.get("text_lora_lr", DEFAULT_TEXT_LORA_LR)
        if type(lr) not in (float, int) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("optimizer.text_lora_lr must be finite and positive")
        optimizer = {**optimizer, "text_lora_lr": lr}
    cfg = {
        **cfg,
        "loss": loss_settings(cfg["loss"]),
        "optimizer": optimizer,
        "checkpointing": checkpoint_settings(cfg.get("checkpointing", {})),
        "model": {
            **cfg["model"],
            "text_lora": lora,
            "fine_matching": matching_settings(cfg["model"].get("fine_matching")),
        },
        "train": {
            **cfg["train"],
            "context_batch_size": cfg["train"].get("context_batch_size", 64),
            "identity_sampling": identity_sampling_settings(
                cfg["train"].get("identity_sampling", {})
            ),
            "sampling": sampling_settings(cfg["train"].get("sampling", {})),
        },
        "checkpoint": str(
            Path(cfg["output"]["dir"])
            / (
                "best.pt"
                if cfg.get("evaluation", {}).get("enabled", False)
                else "last.pt"
            )
        ),
        "retrieval": retrieval_settings(
            cfg["retrieval"], cfg["model"].get("coarse_beta", DEFAULT_COARSE_BETA)
        ),
    }
    # A selected.yaml may supply useful settings for a new run, but its frozen
    # checkpoint/validation contract belongs only to the previous inference run.
    for key in (
        "selected_checkpoint_sha256",
        "selected_validation_sha256",
        "selected_retrieval",
        "selected_background_logit",
        "selected_ownership_background_logit",
    ):
        cfg.pop(key, None)
    if not cfg["loss"]["state_weight"] and cfg["retrieval"]["coarse_beta"] != 0:
        raise ValueError("loss.state_weight=0 requires retrieval.coarse_beta=0")
    fit_scale = cfg["train"].get("fit_context_scale", False)
    if type(fit_scale) is not bool:
        raise ValueError("train.fit_context_scale must be a boolean")
    if cfg["retrieval"]["fine_score_mode"] != BOUNDED_SCORE_MODE and (
        fit_scale
        or cfg["loss"]["context_reciprocal_weight"]
        or cfg["loss"]["context_range_weight"]
    ):
        raise ValueError(
            "context scale fitting and auxiliary losses require bounded scoring"
        )
    warmup_epochs = cfg["train"].get("context_warmup_epochs", 0)
    if warmup_epochs and not any(
        cfg["loss"][key]
        for key in (
            "grounding_weight",
            "identity_weight",
            "coarse_weight",
            "state_weight",
        )
    ):
        raise ValueError(
            "context warmup requires a non-context loss; "
            "set train.context_warmup_epochs=0 for context-only training"
        )
    return cfg


def _load_warmup_base(path, model, tokenizer, text_encoder, cache, cfg, progress):
    """Initialize only the frozen query, matching and state branches of a new run."""
    with Path(path).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        source = torch.load(handle, map_location="cpu", weights_only=True)
    if (
        source.get("architecture_version")
        not in ("fafa-aligned-pair-cls-v11", model.architecture_version)
        or source.get("person_views") != "body_head"
    ):
        raise ValueError("warmup base requires a compatible body/head checkpoint")
    source_cfg = source["config"]
    for key in ("cache_id", "scene_cache_id", "detection_cache_id", "encoder_metadata"):
        if source[key] != getattr(cache, key):
            raise ValueError(f"warmup base differs from current {key}")
    if (
        source_cfg["model"]["num_heads"] != model.grounding.binding.num_heads
        or source_cfg["model"]["text_model"] != cfg["model"]["text_model"]
        or source_cfg["image_encoder"]["revision"] != cfg["image_encoder"]["revision"]
    ):
        raise ValueError("warmup base uses different attention heads or text backbone")
    weights = source["model"]
    for name in model.matching_base_modules:
        prefix = name + "."
        module = model.get_submodule(name)
        module.load_state_dict(
            {
                key.removeprefix(prefix): value
                for key, value in weights.items()
                if key.startswith(prefix)
            }
        )
    with torch.no_grad():
        model.binding_log_scale.copy_(weights["binding_log_scale"])
    load_text_encoder_state(text_encoder, tokenizer, source["text_encoder"])
    progress.epoch = cfg["train"]["context_warmup_epochs"]
    progress.state_pairs_seen = source["state_supervised_pairs"]
    progress.warmup_base_sha256 = digest


def train(
    cfg: dict,
    *,
    resume: str | Path | None = None,
    warmup_base: str | Path | None = None,
) -> Path:
    """Train a new run, optionally from a frozen matching base, or resume last.pt."""
    if resume is not None and warmup_base is not None:
        raise ValueError("choose either resume or a warmup base")
    validate_training_schedule(cfg)
    cfg = _training_config(deepcopy(cfg))
    output = Path(cfg["output"]["dir"])
    checkpoint = None
    if resume is not None:
        path = output / "last.pt" if resume == "auto" else Path(resume)
        loaded_version = checkpoint_version(path)
        checkpoint = load_resume(path, output)
    else:
        require_new_run(output)
    with training_lock(output):
        if checkpoint is None:
            require_new_run(output)
        elif checkpoint_version(path) != loaded_version:
            checkpoint = load_resume(path, output)
        return _train(cfg, output, checkpoint, warmup_base)


def _train(cfg, output, resumed, warmup_base):
    warmup_epochs = cfg["train"].get("context_warmup_epochs", 0)
    evaluation = cfg.get("evaluation", {"enabled": False})
    sampling = cfg["train"]["sampling"]
    context_enabled = cfg["loss"]["context_weight"] > 0
    bounded = cfg["retrieval"]["fine_score_mode"] == BOUNDED_SCORE_MODE
    rejection_start = (
        warmup_epochs if bounded else max(warmup_epochs, sampling["warmup_epochs"])
    ) + 1
    rejection_weight = cfg["loss"]["context_rejection_weight"]
    seed = cfg["train"]["seed"]
    deterministic = cfg["runtime"].get("deterministic", True)
    seed_everything(seed, deterministic=deterministic)
    device = resolve_device(cfg)

    cache_paths(cfg)
    data_cfg = cfg["data"]
    cache_cfg = cfg.get("cache", {})
    data = load_rcr_data(data_cfg["final_dir"], data_cfg["image_root"])
    train_samples = split_samples(data, "train")
    val_samples = split_samples(data, "val")
    train_gallery = split_image_ids(data, "train")
    catalog_path = data_cfg.get("positive_catalog")
    reviewed_candidates = (
        reviewed_candidate_pools(catalog_path, train_samples)
        if context_enabled and catalog_path
        else None
    )

    cache = GalleryCache(**gallery_cache_options(cfg))
    if bounded and context_enabled and not getattr(cache, "body_head", False):
        raise ValueError("bounded context training requires a frozen body/head base")
    check_cache_config(cache, cfg, current_detections=True)
    cache.validate_gallery(data.gallery_ids)
    if evaluation.get("enabled", False):
        cache.validate_samples(inference_samples(val_samples))
    if context_enabled:
        # Validate the training query cache before the phase transition.
        cache.validate_samples(inference_samples(train_samples))
    check_query_text_config(cache, cfg)
    amp = bool(cfg["train"].get("amp", False)) and device.type == "cuda"
    signature = resume_signature(cfg, data, cache, device, amp)
    if reviewed_candidates is not None:
        signature["inputs"]["reviewed_candidates_sha256"] = digest_json(
            {sample_id: sorted(ids) for sample_id, ids in reviewed_candidates.items()}
        )
    progress = TrainingProgress()

    def apply_context_scale(calibration):
        return {
            **cfg["retrieval"],
            **context_scale_settings(calibration),
        }

    def mining_path(epoch):
        if bounded and epoch > warmup_epochs + 1:
            return output / "mining" / f"epoch_{epoch:03d}" / "hard_negatives.json"
        return output / "hard_negatives.json"

    hard_pools = None
    if resumed is not None:
        progress = verify_resume(resumed, signature)
        verify_best(output, progress)
        if progress.context_calibration is not None:
            cfg["retrieval"] = apply_context_scale(progress.context_calibration)
        if progress.hard_negatives_sha256 is not None:
            hard_negatives_path = mining_path(progress.epoch)
            if (
                not hard_negatives_path.is_file()
                or sha256_file(hard_negatives_path) != progress.hard_negatives_sha256
            ):
                raise ValueError(
                    "hard_negatives.json differs from the resume checkpoint"
                )
            hard_pools = json.loads(hard_negatives_path.read_text())["pools"]
        cleanup_validation_caches(output, progress)
        if progress.phase == "epoch_end" and progress.epoch == cfg["train"]["epochs"]:
            restore_rng(resumed["training_state"]["rng"])
            write_json(
                output / "training_status.json",
                {
                    "epoch": progress.epoch,
                    "phase": progress.phase,
                    "next_batch": progress.next_batch,
                    "global_step": progress.global_step,
                    "complete": True,
                    "reason": "completed",
                },
            )
            print("Training is already complete", flush=True)
            return output / (
                "best.pt" if progress.best["epoch"] is not None else "last.pt"
            )

    supervision = TrainSupervision(
        data,
        cache,
        cache_file=cache_cfg.get("supervision_cache"),
        settings=cfg.get("supervision", {}),
    )
    identity_settings = cfg["train"]["identity_sampling"]
    use_extra_identities = (
        identity_settings["max_crops"] > 0 and cfg["loss"]["identity_weight"] != 0
    )
    supervision.prepare(
        train_samples,
        all_train=use_extra_identities,
        supplemental=use_extra_identities
        and identity_settings["hard_negative_fraction"] > 0,
    )
    identity_sampler = (
        IdentityCropSampler(supervision, identity_settings)
        if use_extra_identities
        else None
    )
    identity_pools, partial_pools = annotation_candidate_pools(
        data,
        train_samples,
        train_gallery,
        include_partial=bool(
            sampling["partial_id_quota"]
            and (not context_enabled or warmup_epochs or bounded)
        ),
    )
    excluded = negative_exclusions(train_samples)
    natural = (
        natural_condition_negatives(train_samples, excluded, reviewed_candidates)
        if bounded and context_enabled
        else None
    )
    reciprocal_options = (
        list(reciprocal_condition_options(train_samples, excluded, reviewed_candidates))
        if context_enabled and cfg["loss"]["context_reciprocal_weight"]
        else []
    )
    candidate_index = CandidateIndex(
        train_samples,
        train_gallery,
        identity_pools,
        excluded,
        partial_pools=partial_pools,
    )
    del partial_pools
    identity_images = {
        sample_id: set(pool) for sample_id, pool in identity_pools.items()
    }

    scene, people, *_ = cache.load(torch.tensor([0]))
    scene_dim, person_dim = scene.shape[-1], people.shape[-1]
    model_cfg = cfg["model"]
    use_text_lora = model_cfg["text_lora"]["enabled"]
    dim = model_cfg.get("dim", scene_dim)
    tokenizer, text_encoder = load_text_modules(
        model_cfg["text_model"],
        dim,
        device,
        revision=cfg["image_encoder"]["revision"],
        cache_mib=cache_cfg.get("text_lru_mib", 0),
        lora=model_cfg["text_lora"],
        train_amp=amp,
        **({"tokenizer_source": output / "tokenizer"} if resumed is not None else {}),
    )
    if text_encoder.global_dim != cache.global_dim:
        raise ValueError("image/text global dimensions differ")
    text_cache = QueryTextCache(tokenizer)
    text_cache.prepare(
        [*train_samples, *(val_samples if evaluation.get("enabled", False) else [])]
    )
    cfg = {**cfg, "text_stats": dict(text_cache.stats)}
    print(f"{model_cfg['text_model']} text policy: {text_cache.stats}", flush=True)
    if warmup_base is not None and not (
        getattr(cache, "body_head", False) and context_enabled
    ):
        raise ValueError("warmup base requires body/head context training")
    if getattr(cache, "body_head", False):
        if context_enabled and not 0 < warmup_epochs < cfg["train"]["epochs"]:
            raise ValueError(
                "body/head training requires warmup followed by context epochs"
            )
        if matching_settings(model_cfg.get("fine_matching"))["duplicate_iou"] != 1:
            raise ValueError(
                "BPJDet slots were already deduplicated; use duplicate_iou=1"
            )
    model = RCRModel.from_config(
        model_cfg,
        input_dim=scene_dim,
        global_dim=cache.global_dim,
        person_input_dim=person_dim,
        body_head=getattr(cache, "body_head", False),
        native_input_dim=cache.native.dim,
        shared_binding=True,
    ).to(device)

    optimizer = build_optimizer(model, text_encoder, cfg["optimizer"])
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    min_lr_ratio = cfg["optimizer"].get("min_lr_ratio", 0.1)
    scaler = _grad_scaler(amp)

    if resumed is not None:
        if not resumed["binding_shared"]:
            # Match the parameter ordering used when the run first split.
            split_reasoning_binding(model, optimizer)
        model.load_state_dict(resumed["model"])
        load_text_encoder_state(text_encoder, tokenizer, resumed["text_encoder"])
        optimizer.load_state_dict(resumed["training_state"]["optimizer"])
        scaler.load_state_dict(resumed["training_state"]["scaler"])
    else:
        if warmup_base is not None:
            _load_warmup_base(
                warmup_base, model, tokenizer, text_encoder, cache, cfg, progress
            )
        atomic_write_text(output / "history.jsonl", "")
        tokenizer.save_pretrained(output / "tokenizer")
    write_json(
        output / "runtime.json",
        {
            **signature["runtime"],
            "warmup_base_sha256": progress.warmup_base_sha256,
            "seed": seed,
            "deterministic": deterministic,
            "scene_dim": scene_dim,
            "person_dim": person_dim,
            "patch_hw": list(cache.patch_hw),
        },
    )
    write_json(
        output / "training_data.json",
        {
            "queries": len(train_samples),
            "gallery": len(train_gallery),
            "sampling": sampling,
            "identity_sampling": identity_settings,
            "excluded_negative_pairs": sum(map(len, excluded.values())),
        },
    )
    print(
        f"Training {len(train_samples)} queries on {device}; "
        f"batch={cfg['train']['batch_size']}, candidates={cfg['train']['candidates']}, "
        f"AMP={amp}",
        flush=True,
    )

    run = _wandb_run(cfg, output, cache, len(train_samples), len(val_samples), progress)
    log_every = (
        int(cfg.get("wandb", {}).get("log_every_steps", 20)) if run is not None else 0
    )
    epochs = cfg["train"]["epochs"]
    every_steps = cfg["checkpointing"]["every_steps"]
    prefetch = bool(cfg["train"].get("prefetch_batches", 0))

    def make_checkpoint(validation=None):
        checkpoint = _make_checkpoint(
            epoch=progress.epoch,
            model=model,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            cfg=cfg,
            cache=cache,
            dim=dim,
            scene_dim=scene_dim,
            person_dim=person_dim,
            best=progress.best,
            state_pairs=progress.state_pairs_seen + progress.state_pairs_epoch,
            validation=validation,
        )
        checkpoint["warmup_base_sha256"] = progress.warmup_base_sha256
        return checkpoint

    def save_last(validation=None, *, reason="running"):
        if device.type == "cuda":
            # Commit consumed model/optimizer work; do not fence the producer's
            # independent copies for the following input batch.
            torch.cuda.current_stream(device).synchronize()
        checkpoint = make_checkpoint(validation)
        checkpoint["training_state"] = training_state(
            progress, optimizer, scaler, signature
        )
        save_torch(checkpoint, output / "last.pt")
        status = {
            "epoch": progress.epoch,
            "phase": progress.phase,
            "next_batch": progress.next_batch,
            "global_step": progress.global_step,
            "complete": progress.phase == "epoch_end" and progress.epoch == epochs,
            "reason": "interrupted" if control.stopping else reason,
        }
        write_json(output / "training_status.json", status)
        print("RCR_CHECKPOINT " + json.dumps(status), flush=True)

    with TrainingControl(run) as control, ExitStack() as resources:
        stager = resources.enter_context(VisualStager(device, enabled=prefetch))
        if resumed is not None:
            restore_history(output, progress)
            restore_rng(resumed["training_state"]["rng"])
            print(
                f"Resuming epoch {progress.epoch}, phase={progress.phase}, "
                f"next_batch={progress.next_batch}, global_step={progress.global_step}",
                flush=True,
            )
        else:
            save_last()
        save_config(output / "config.yaml", cfg)
        first_epoch = progress.epoch + (progress.phase == "epoch_end")

        for epoch in range(first_epoch, epochs + 1):
            context_only = model.body_head and context_enabled and epoch > warmup_epochs
            if (
                context_only
                and model.binding_shared
                and progress.best["epoch"] is not None
            ):
                # Only the first transition reads the validated base. A resumed
                # split checkpoint already contains that exact base and its reasoner.
                base = torch.load(
                    output / "best.pt", map_location="cpu", weights_only=True
                )
                model.load_state_dict(base["model"])
                load_text_encoder_state(text_encoder, tokenizer, base["text_encoder"])
                progress.state_pairs_seen = base["state_supervised_pairs"]
                del base
            if epoch > warmup_epochs:
                split_reasoning_binding(model, optimizer)
            if context_only:
                model.freeze_matching_base()
                text_encoder.requires_grad_(False)

            resuming_epoch = progress.epoch == epoch and progress.phase != "epoch_end"
            if not resuming_epoch:
                progress.epoch, progress.phase, progress.next_batch = epoch, "train", 0
                progress.state_pairs_epoch = 0
            # Apply one cosine factor to every group without resetting AdamW state.
            epoch_fraction = (epoch - 1) / max(1, epochs - 1)
            lr_factor = (
                min_lr_ratio
                + (1 - min_lr_ratio) * (1 + math.cos(math.pi * epoch_fraction)) / 2
            )
            for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                group["lr"] = base_lr * lr_factor
            learning_rates = {
                "model_lr": optimizer.param_groups[0]["lr"],
                "text_lr": optimizer.param_groups[1]["lr"],
            }
            if use_text_lora:
                learning_rates["text_lora_lr"] = optimizer.param_groups[2]["lr"]
            in_warmup = epoch <= warmup_epochs and cfg["loss"]["context_weight"] > 0
            phase = "warmup" if in_warmup else ("context" if context_only else "joint")
            epoch_loss = {
                **cfg["loss"],
                "context_weight": 0.0 if in_warmup else cfg["loss"]["context_weight"],
                "context_rejection_weight": (
                    rejection_weight
                    if context_enabled and epoch >= rejection_start
                    else 0.0
                ),
            }
            if context_only:
                for objective in (
                    "grounding_weight",
                    "identity_weight",
                    "coarse_weight",
                    "state_weight",
                ):
                    epoch_loss[objective] = 0.0
            # Warmup does not score fine candidates.
            fafa_pooling = (
                cfg["retrieval"]["pooling"]
                if context_enabled and not in_warmup
                else None
            )
            # One independent stream per (seed, purpose, epoch); see derive_seed.
            generator = derived_generator(seed, "sampling", epoch)
            identity_generator = derived_generator(seed, "identity", epoch)
            epoch_index = epoch - 1
            crop_mining = (
                use_extra_identities
                and not context_only
                and identity_settings["hard_negative_fraction"] > 0
                and epoch_index >= sampling["warmup_epochs"]
            )
            rejection_enabled = bool(epoch_loss["context_rejection_weight"])
            if epoch_loss["context_weight"] and (
                hard_pools is None or (bounded and not resuming_epoch)
            ):
                rejection_top_m = (
                    sampling["rejection_top_m"]
                    if rejection_weight and rejection_start <= epochs
                    else 0
                )
                started = perf_counter()
                calibration = (
                    {}
                    if cfg["train"].get("fit_context_scale", False)
                    and progress.context_calibration is None
                    else None
                )
                hard_pools = mine_hard_negatives(
                    train_samples,
                    cache,
                    tokenizer,
                    text_encoder,
                    model,
                    device,
                    index=candidate_index,
                    retrieval=cfg["retrieval"],
                    rejection_top_m=rejection_top_m,
                    reviewed_candidates=reviewed_candidates,
                    query_batch_size=cfg["train"].get("mining_batch_size", 1),
                    text_cache=text_cache,
                    previous_pools=hard_pools if bounded else None,
                    natural_negatives=natural,
                    context_calibration=calibration,
                    seed=seed,
                )
                if calibration is not None:
                    progress.context_calibration = calibration
                    cfg["retrieval"] = apply_context_scale(calibration)
                    write_json(output / "context_scale.json", calibration)
                hard_negatives_path = mining_path(epoch)
                atomic_write_text(
                    hard_negatives_path,
                    json.dumps(
                        {
                            "epoch": epoch,
                            "rejection_top_m": (
                                cfg["retrieval"]["top_m"]
                                if bounded
                                else rejection_top_m
                            ),
                            "pools": hard_pools,
                        },
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n",
                )
                progress.hard_negatives_sha256 = sha256_file(hard_negatives_path)
                print(
                    f"Prepared train negatives in {perf_counter() - started:.2f}s",
                    flush=True,
                )
            candidate_count = cfg["train"]["candidates"]
            if context_only:
                candidate_count = min(
                    candidate_count,
                    CONTEXT_CANDIDATES
                    if bounded
                    else (2 * sampling["positives_per_query"] + rejection_enabled),
                )
            eligible_contrasts = (
                list(
                    choose_reciprocal_pairs(
                        reciprocal_options,
                        hard_pools,
                        cfg["retrieval"]["context_weight"],
                    )
                )
                if reciprocal_options and epoch_loss["context_weight"]
                else []
            )
            batch_plan = reciprocal_training_batches(
                train_samples,
                cfg["train"]["batch_size"],
                generator,
                eligible_contrasts,
                case_balanced=cfg["train"].get("case_balanced", True),
            )
            batches = [rows for rows, _ in batch_plan]
            scheduled_contrasts = Counter(
                pair.case_type for _, pairs in batch_plan for pair in pairs
            )
            if resuming_epoch:
                if progress.batches != [
                    [row["sample_id"] for row in batch] for batch in batches
                ]:
                    raise ValueError(
                        "resume batch plan differs from the seeded training order"
                    )
                generator.set_state(progress.sampling_rng)
                identity_generator.set_state(progress.identity_rng)
            else:
                progress.batches = [
                    [row["sample_id"] for row in batch] for batch in batches
                ]
            model.train()
            text_encoder.train(not context_only)
            if context_only:
                # model.train() recursively enables dropout; the owner scores
                # must use exactly the same frozen grounding as retrieval.
                model.grounding.eval()
            totals = dict.fromkeys(
                (
                    "loss",
                    "grounding",
                    "identity",
                    "coarse",
                    "context",
                    "context_semantic",
                    "context_rejection",
                    "context_reciprocal",
                    "context_range",
                    "context_saturated_fraction",
                    "context_fda_error",
                    "state",
                    "context_active_fraction",
                    "context_rejection_active_fraction",
                ),
                0.0,
            )
            crop_totals = dict.fromkeys(
                (
                    "identity_hard_crops",
                    "identity_random_crops",
                    "identity_supplemental_crops",
                ),
                0,
            )
            state_pairs_epoch = (
                torch.tensor(
                    progress.state_pairs_epoch, dtype=torch.long, device=device
                )
                if epoch_loss["state_weight"]
                else None
            )
            candidate_totals = {
                "candidate_semantic_pairs": 0,
                "candidate_semantic_base_violations": 0,
                "candidate_identity_hard": 0,
                "candidate_partial_id": 0,
            }
            if resuming_epoch:
                totals, crop_totals, candidate_totals = (
                    progress.totals,
                    progress.crop_totals,
                    progress.candidate_totals,
                )
            else:
                progress.totals, progress.crop_totals, progress.candidate_totals = (
                    totals,
                    crop_totals,
                    candidate_totals,
                )
                progress.fine_case_totals = {}
            if control.stopping:
                progress.sampling_rng, progress.identity_rng = (
                    generator.get_state(),
                    identity_generator.get_state(),
                )
                save_last(reason="interrupted")
                return output / (
                    "best.pt" if progress.best["epoch"] is not None else "last.pt"
                )
            # Worker RNGs can advance ahead; checkpoints commit only consumed states.
            sampling_worker = torch.Generator().set_state(generator.get_state())
            identity_worker = torch.Generator().set_state(
                identity_generator.get_state()
            )
            visual_options = {
                "supervision": supervision,
                "load_weak_grounding": bool(epoch_loss["grounding_weight"]),
                "identity_sampling": identity_settings if crop_mining else None,
                "fafa_pooling": fafa_pooling,
                "defer_native_targets": True,
                "load_target_context": fafa_pooling is not None,
                "defer_target_scenes": fafa_pooling is not None,
                "preserve_storage": device.type == "cuda",
                "pack_target_persons": True,
            }

            def prepare_training_batch(
                index_rows,
                sampling_worker=sampling_worker,
                identity_worker=identity_worker,
                active_identity_sampler=None if context_only else identity_sampler,
                identity_fraction=0.0
                if context_only
                else sampling["identity_fraction"],
                visual_options=visual_options,
                hard_pools=hard_pools,
                rejection_enabled=rejection_enabled,
                candidate_count=candidate_count,
            ):
                batch_index, (rows, reciprocal_pairs) = index_rows
                required_pairs = {}
                for pair in reciprocal_pairs:
                    a, b = pair.sample_ids
                    positive_a, positive_b = pair.positives
                    required_pairs[a] = (positive_a, positive_b)
                    required_pairs[b] = (positive_b, positive_a)
                sampled = sample_candidates(
                    rows,
                    candidate_count,
                    sampling_worker,
                    index=candidate_index,
                    positives_per_query=sampling["positives_per_query"],
                    identity_fraction=identity_fraction,
                    hard_pools=hard_pools,
                    semantic_redraw=sampling["semantic_redraw"],
                    rejection_enabled=rejection_enabled,
                    partial_id_quota=sampling["partial_id_quota"],
                    context_score_weight=cfg["retrieval"]["context_weight"],
                    context_temperature=cfg["loss"]["context_temperature"],
                    required_pairs=required_pairs,
                )
                identity_crops = (
                    active_identity_sampler.sample(
                        rows, sampled.images, identity_worker
                    )
                    if active_identity_sampler is not None
                    else []
                )
                visual = prepare_visual_batch(
                    rows,
                    sampled.images,
                    cache,
                    identity_image_ids=[
                        identity_images[row["sample_id"]] for row in rows
                    ],
                    identity_crops=identity_crops,
                    hard_identity_image_ids=sampled.hard_identity_ids,
                    semantic_pairs=sampled.semantic_pairs,
                    reciprocal_pairs=reciprocal_pairs,
                    context_base=(
                        [
                            [
                                hard_pools[row["sample_id"]]["base_scores"].get(
                                    image, 0.0
                                )
                                for image in images
                            ]
                            for row, images in zip(rows, sampled.images, strict=True)
                        ]
                        if bounded and hard_pools is not None
                        else None
                    ),
                    **visual_options,
                )
                if prefetch and "context_layout" in visual:
                    selected = visual["context_layout"][
                        "rejection_rows" if rejection_enabled else "identity_rows"
                    ]
                    visual["target_scene"].prepare(selected)
                    visual["fafa_targets"].prepare(
                        selected,
                        min(cache_cfg.get("native_lru_mib", 0), 128) * 1024**2,
                    )
                return (
                    batch_index,
                    rows,
                    sampled,
                    identity_crops,
                    stager.stage(visual),
                    sampling_worker.get_state(),
                    identity_worker.get_state(),
                )

            prepared_batches = resources.enter_context(
                OrderedPrefetch(
                    enumerate(batch_plan[progress.next_batch :], progress.next_batch),
                    prepare_training_batch,
                    enabled=prefetch,
                )
            )
            batch_progress = tqdm(
                prepared_batches,
                initial=progress.next_batch,
                total=len(batches),
                desc=f"epoch {epoch}/{epochs} ({phase})",
            )
            for (
                batch_index,
                rows,
                sampled,
                identity_crops,
                prepared_visual,
                sampling_state,
                identity_state,
            ) in batch_progress:
                generator.set_state(sampling_state)
                identity_generator.set_state(identity_state)
                optimizer.zero_grad(set_to_none=True)
                candidates = sampled.images
                candidate_totals["candidate_semantic_pairs"] += sum(
                    map(len, sampled.semantic_pairs or ())
                )
                candidate_totals["candidate_semantic_base_violations"] += (
                    sampled.semantic_base_violations
                )
                candidate_totals["candidate_identity_hard"] += sum(
                    map(len, sampled.hard_identity_ids)
                )
                candidate_totals["candidate_partial_id"] += sampled.partial_id_count
                batch = build_batch(
                    rows,
                    candidates,
                    cache,
                    tokenizer,
                    text_encoder,
                    device,
                    identity_image_ids=[
                        identity_images[row["sample_id"]] for row in rows
                    ],
                    identity_crops=identity_crops,
                    hard_identity_image_ids=sampled.hard_identity_ids,
                    semantic_pairs=sampled.semantic_pairs,
                    text_cache=text_cache,
                    prepared_visual=prepared_visual,
                    **visual_options,
                )
                if state_pairs_epoch is not None:
                    positives = (
                        batch["positive_mask"] & batch["identity_positive_mask"]
                    ).sum(1)
                    negatives = (
                        ~batch["positive_mask"] & batch["identity_positive_mask"]
                    ).sum(1)
                    state_pairs_epoch += (positives * negatives).sum()

                with TensorChecks() as checks:
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        loss, parts = compute_loss(
                            model,
                            batch,
                            cache.patch_hw,
                            context_batch_size=cfg["train"]["context_batch_size"],
                            context_score_weight=cfg["retrieval"]["context_weight"],
                            coverage_score_weight=cfg["retrieval"]["coverage_weight"],
                            tau_bg=cfg["retrieval"]["tau_bg"],
                            **context_scale_settings(cfg["retrieval"]),
                            **epoch_loss,
                        )
                    check_tensor(
                        torch.isfinite(loss),
                        f"non-finite loss at epoch {epoch}: "
                        f"{[row['sample_id'] for row in rows]}",
                        FloatingPointError,
                    )
                    metrics = {"loss": loss.detach()}
                    metrics.update(
                        (key, value)
                        for key, value in parts.items()
                        if key not in crop_totals
                    )
                    host_metrics = checks.cpu_values(metrics)
                    fine_counts = host_metrics.pop("fine_pair_counts", None)
                    values = dict(
                        zip(
                            host_metrics,
                            torch.stack(list(host_metrics.values())).tolist(),
                            strict=True,
                        )
                    )
                # Values and all numerical checks share one device-to-host copy.
                # Reject invalid loss before backward or an optimizer side effect.
                scaler.scale(loss).backward()
                progress.global_step += 1
                should_log = run is not None and (
                    progress.global_step == 1 or progress.global_step % log_every == 0
                )
                if should_log:
                    scaler.unscale_(optimizer)
                    norms = {
                        "model": _gradient_norm(model),
                        "text": _gradient_norm(text_encoder.proj),
                    }
                    if use_text_lora:
                        norms["text_lora"] = _gradient_norm(text_encoder.backbone)
                    gradient_norms = {
                        key: value.item()
                        for key, value in checks.cpu_values(norms).items()
                    }
                scaler.step(optimizer)
                scaler.update()

                if fine_counts is not None:
                    _record_fine_counts(progress.fine_case_totals, rows, fine_counts)
                for key in crop_totals:
                    crop_totals[key] += int(parts[key])
                for name, value in values.items():
                    totals[name] += value * len(rows)
                batch_progress.set_postfix(loss=f"{values['loss']:.4f}")
                if should_log:
                    run.log(
                        {
                            "global_step": progress.global_step,
                            **{
                                f"train/{name}": value for name, value in values.items()
                            },
                            "train/gradient_norm": math.hypot(*gradient_norms.values()),
                            **{
                                f"train/{key}_gradient_norm": value
                                for key, value in gradient_norms.items()
                            },
                            **{
                                f"train/{key}": lr for key, lr in learning_rates.items()
                            },
                            "train/context_weight": epoch_loss["context_weight"],
                            "train/context_rejection_weight": epoch_loss[
                                "context_rejection_weight"
                            ],
                            "train/warmup": in_warmup,
                        }
                    )
                del batch, loss, parts, prepared_visual
                progress.next_batch = batch_index + 1
                last_batch = progress.next_batch == len(batches)
                if (
                    last_batch
                    or progress.global_step % every_steps == 0
                    or control.stopping
                ):
                    progress.sampling_rng = generator.get_state()
                    progress.identity_rng = identity_generator.get_state()
                    progress.state_pairs_epoch = (
                        int(state_pairs_epoch) if state_pairs_epoch is not None else 0
                    )
                    progress.phase = "validation" if last_batch else "train"
                    save_last(reason="interrupted" if control.stopping else "running")
                if control.stopping:
                    return output / (
                        "best.pt" if progress.best["epoch"] is not None else "last.pt"
                    )

            progress.state_pairs_epoch = (
                int(state_pairs_epoch) if state_pairs_epoch is not None else 0
            )
            fine_metrics = _fine_epoch_metrics(progress.fine_case_totals)
            epoch_log = {
                "epoch": epoch,
                "phase": phase,
                "context_weight": epoch_loss["context_weight"],
                "context_rejection_weight": epoch_loss["context_rejection_weight"],
                **learning_rates,
                **{
                    f"train_{name}": value / len(train_samples)
                    for name, value in totals.items()
                },
                **{f"train_{name}": value for name, value in crop_totals.items()},
                **{f"train_{name}": value for name, value in candidate_totals.items()},
                **{f"train_{name}": value for name, value in fine_metrics.items()},
            }
            if (
                epoch_loss["context_weight"]
                and cfg["loss"]["context_reciprocal_weight"]
            ):
                eligible_by_case = Counter(
                    pair.case_type for pair in eligible_contrasts
                )
                for case in ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL"):
                    name = case.lower()
                    epoch_log[f"train_reciprocal_available_{name}"] = eligible_by_case[
                        case
                    ]
                    epoch_log[f"train_reciprocal_unique_{name}"] = scheduled_contrasts[
                        case
                    ]
            if progress.context_calibration is not None:
                epoch_log.update(context_scale_settings(progress.context_calibration))
            optimizer.zero_grad(set_to_none=True)
            is_best = False
            validation = None
            should_evaluate = evaluation.get("enabled", False) and (
                epoch % evaluation["every_epochs"] == 0
                or epoch == epochs
                or (model.body_head and epoch == warmup_epochs)
            )
            if should_evaluate:
                validation = _evaluate(
                    val_samples,
                    data,
                    cache,
                    tokenizer,
                    text_encoder,
                    text_cache,
                    model,
                    device,
                    cfg,
                    epoch,
                    output,
                    state_trained=bool(
                        cfg["loss"]["state_weight"]
                        and (progress.state_pairs_seen + progress.state_pairs_epoch)
                    ),
                )
                result = validation.metrics
                metrics = {
                    **selection_metrics(result),
                    **{key: validation.best[key] for key in CALIBRATED_RETRIEVAL_KEYS},
                    "calibration_reference_score": validation.rows[0][
                        "checkpoint_score"
                    ],
                    "id_map": float(result["overall"]["id_map"]),
                    "candidate_recall": float(
                        result["overall"][
                            f"candidate_recall_{cfg['retrieval']['top_m']}"
                        ]
                    ),
                    **{
                        f"full_map_{case.lower()}": float(row["full_map"])
                        for case, row in result["by_case"].items()
                        if row["num_queries"]
                    },
                }
                if bounded:
                    metrics.update(
                        validation_diagnostics(
                            val_samples, data, cache, validation.output, cfg
                        )
                    )
                epoch_log.update(
                    {f"val_{key}": value for key, value in metrics.items()}
                )
                if (
                    progress.best["score"] is None
                    or metrics["checkpoint_score"] > progress.best["score"]
                ):
                    progress.best = {
                        "epoch": epoch,
                        "full_map": metrics["full_map"],
                        "macro_full_map": metrics["macro_full_map"],
                        "score": metrics["checkpoint_score"],
                        **{key: metrics[key] for key in CALIBRATED_RETRIEVAL_KEYS},
                    }
                    is_best = True
                print(
                    f"epoch {epoch}: calibrated val "
                    f"Full-mAP={metrics['full_map']:.4f}, "
                    f"macro={metrics['macro_full_map']:.4f}, "
                    f"a={metrics['coverage_weight']:g}, "
                    f"b={metrics['context_weight']:g}, "
                    f"eta={metrics['fine_coarse_weight']:g}, "
                    f"score={metrics['checkpoint_score']:.4f}",
                    flush=True,
                )

            progress.state_pairs_seen += progress.state_pairs_epoch
            progress.state_pairs_epoch = 0
            progress.phase = "epoch_end"
            progress.history.append(epoch_log)
            if is_best:
                best_path = output / "best.pt"
                checkpoint = make_checkpoint(validation.best)
                save_torch(checkpoint, best_path)
                selected_cfg = {
                    **cfg,
                    "split": "val",
                    "retrieval": {
                        **cfg["retrieval"],
                        "tau_bg": validation.output["score_config"]["tau_bg"],
                        **{
                            key: progress.best[key] for key in CALIBRATED_RETRIEVAL_KEYS
                        },
                    },
                }
                validation.output["provenance"] = retrieval_metadata(
                    data,
                    selected_cfg,
                    validation.output,
                    checkpoint,
                    checkpoint_sha256=sha256_file(best_path),
                    device=device,
                    elapsed_seconds=validation.output["provenance"]["elapsed_seconds"],
                )
                save_selection(
                    output,
                    validation,
                    selected_cfg,
                    epoch=epoch,
                )
            restore_history(output, progress)

            if run is not None:
                tracked_epoch = {
                    "epoch": epoch,
                    "epoch/context_weight": epoch_loss["context_weight"],
                    "epoch/context_rejection_weight": epoch_loss[
                        "context_rejection_weight"
                    ],
                    "epoch/warmup": in_warmup,
                    **{f"epoch/{key}": lr for key, lr in learning_rates.items()},
                    **{f"epoch/{name}": epoch_log[f"train_{name}"] for name in totals},
                    **{f"epoch/{name}": value for name, value in crop_totals.items()},
                    **{
                        f"epoch/{name}": value
                        for name, value in candidate_totals.items()
                    },
                    **{f"epoch/{name}": value for name, value in fine_metrics.items()},
                }
                if should_evaluate:
                    tracked_epoch.update(
                        {f"val/{name}": value for name, value in metrics.items()}
                    )
                run.log(tracked_epoch)
                if is_best:
                    run.summary["best_epoch"] = progress.best["epoch"]
                    run.summary["best_val_full_map"] = progress.best["full_map"]
                    run.summary["best_val_macro_full_map"] = progress.best[
                        "macro_full_map"
                    ]
                    run.summary["best_val_checkpoint_score"] = progress.best["score"]
                    for key in CALIBRATED_RETRIEVAL_KEYS:
                        run.summary[f"best_{key}"] = progress.best[key]
            save_last(
                None if validation is None else validation.best,
                reason="interrupted" if control.stopping else "running",
            )
            cleanup_validation_caches(output, progress)
            if control.stopping:
                break

        return output / ("best.pt" if progress.best["epoch"] is not None else "last.pt")
