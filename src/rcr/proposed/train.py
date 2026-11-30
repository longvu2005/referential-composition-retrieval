"""Train the proposed model from frozen CLIP and FAFA caches."""

import json
import math
import uuid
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
from rcr.evaluation.provenance import retrieval_metadata
from rcr.proposed.batch import (
    build_batch,
    prepare_matching_batch,
    prepare_visual_batch,
)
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
from rcr.proposed.contracts import (
    CALIBRATED_RETRIEVAL_KEYS,
    SELECTED_RETRIEVAL_KEYS,
    validate_checkpoint_contract,
)
from rcr.proposed.identity import IdentityCropSampler, identity_sampling_settings
from rcr.proposed.losses import (
    FINE_COUNT_FIELDS,
    compute_loss,
    compute_matching_loss,
    loss_settings,
)
from rcr.proposed.matching import matching_settings
from rcr.proposed.nn.encoders import (
    QueryTextCache,
    check_clip_config,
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
    verify_matching_seed,
    verify_resume,
)
from rcr.proposed.sampling import (
    CandidateIndex,
    annotation_candidate_pools,
    sample_candidates,
    sampling_settings,
    training_batches,
)
from rcr.proposed.scores import MINING_CONTEXT_WEIGHT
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
    lora_params = [
        param
        for _, param in text_encoder.named_lora_parameters()
        if param.requires_grad
    ]
    if lora_params:
        groups.append(
            {
                "params": lora_params,
                "lr": config.get("text_lora_lr", DEFAULT_TEXT_LORA_LR),
            }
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
        metrics[f"fine_active_fraction{suffix}"] = (
            row["fine_active_queries"] / row["fine_queries"]
        )
        for stage in ("recovered", "effective"):
            metrics[f"fine_{stage}_fraction{suffix}"] = (
                row[f"fine_{stage}_queries"] / row["fine_queries"]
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
            **cfg["retrieval"],
        )
        save_torch(
            {"checkpoint_sha256": checkpoint_sha256, "rankings": rankings}, pending
        )
        print("RCR_VALIDATION_CACHE " + str(pending), flush=True)
    selection = calibrate_rankings(rankings, data, samples, cfg)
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
                "fine_matching": dict(model.fine_matching),
                "context_person_tokens": model.context_person_tokens,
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
    check_clip_config(cfg)
    lora = text_lora_settings(cfg["model"].get("text_lora"))
    optimizer = cfg["optimizer"]
    if lora["enabled"]:
        lr = optimizer.get("text_lora_lr", DEFAULT_TEXT_LORA_LR)
        if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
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
    ):
        cfg.pop(key, None)
    if not cfg["loss"]["state_weight"] and cfg["retrieval"]["coarse_beta"] != 0:
        raise ValueError("loss.state_weight=0 requires retrieval.coarse_beta=0")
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


def train(
    cfg: dict,
    *,
    resume: str | Path | None = None,
    init_checkpoint: str | Path | None = None,
) -> Path:
    """Train the single architecture, then refine its identity-or-null matcher.

    A fresh run first learns the base in ``output.dir/base``. Refinement starts
    from its best post-warmup checkpoint, while ``base/best.pt`` retains the
    global validation winner. With evaluation disabled, completed ``last.pt``
    checkpoints pass between stages without claiming validation selection.
    Each stage has its own optimizer and exact-resume state.
    """
    if resume is not None and init_checkpoint is not None:
        raise ValueError("--resume and --init-checkpoint are mutually exclusive")
    validate_training_schedule(cfg)
    cfg = _training_config(deepcopy(cfg))
    output = Path(cfg["output"]["dir"])
    with training_lock(output):
        resumed = None
        if resume is not None and (output / "last.pt").is_file():
            path = output / "last.pt" if resume == "auto" else Path(resume)
            resumed = load_resume(path, output)
            if resumed["config"]["train"].get("stage") != "matching":
                raise ValueError("the main run must contain matching-stage progress")
            initial = resumed
            initial_path = path
        else:
            require_new_run(output)
            if init_checkpoint is not None:
                initial_path = Path(init_checkpoint)
            else:
                base_cfg = deepcopy(cfg)
                base_cfg["output"]["dir"] = str(output / "base")
                base_cfg["train"]["stage"] = "base"
                base_resume = resume
                if resume is not None and resume != "auto":
                    expected = output / "base" / "last.pt"
                    if Path(resume).resolve() != expected.resolve():
                        raise ValueError("resume requires the base or matching last.pt")
                initial_path = _train_base(base_cfg, resume=base_resume)
                status_path = output / "base" / "training_status.json"
                status = json.loads(status_path.read_text(encoding="utf-8"))
                if not status["complete"] or status["reason"] == "interrupted":
                    return initial_path
                if cfg.get("evaluation", {}).get("enabled", False):
                    initial_path = output / "base" / "matching_seed.pt"
                    if not initial_path.is_file():
                        raise RuntimeError(
                            "base training did not produce a post-warmup matching seed"
                        )
            initial = torch.load(initial_path, map_location="cpu", weights_only=True)
        matching_cfg = _matching_config(
            cfg,
            initial,
            initial_path,
            resuming=resumed is not None,
            allow_unselected=init_checkpoint is not None
            or not cfg.get("evaluation", {}).get("enabled", False),
        )
        return _train_matching(matching_cfg, output, resumed, initial, initial_path)


def _matching_config(
    cfg, initial, initial_path, resuming=False, *, allow_unselected=False
):
    """Inherit the source model/scoring contract; retain the current data paths."""
    architecture = validate_checkpoint_contract(initial)
    if initial.get("binding_shared") is not False:
        raise ValueError("matching initialization requires a base after context warmup")
    source = initial["config"]
    check_clip_config(source)
    if source["image_encoder"]["revision"] != cfg["image_encoder"]["revision"]:
        raise ValueError("initial checkpoint and configured CLIP revisions differ")
    result = deepcopy(cfg)
    result["model"] = deepcopy(source["model"])
    result["model"]["fine_matching"] = matching_settings(
        source["model"].get("fine_matching")
    )
    if result["model"].get("context_person_tokens") is not True:
        raise ValueError(
            "matching initialization requires native person context tokens"
        )
    source_retrieval = retrieval_settings(
        source["retrieval"], source["model"].get("coarse_beta", DEFAULT_COARSE_BETA)
    )
    for key in SELECTED_RETRIEVAL_KEYS:
        result["retrieval"][key] = source_retrieval[key]
    # Training config keeps the source coefficients; calibration never feeds back
    # into training. Only use best_* when they describe these exact initial weights.
    # A matching resume already stores its initial reference in its config.
    if not resuming:
        selected = initial.get("best_epoch") == initial.get("epoch") and all(
            initial.get(f"best_{key}") is not None for key in CALIBRATED_RETRIEVAL_KEYS
        )
        if selected:
            for key in CALIBRATED_RETRIEVAL_KEYS:
                result["retrieval"][key] = initial[f"best_{key}"]
        elif not allow_unselected:
            raise ValueError("initial checkpoint lacks selection for its own epoch")
    result["retrieval"] = retrieval_settings(
        result["retrieval"], result["model"].get("coarse_beta", DEFAULT_COARSE_BETA)
    )
    if (
        initial.get("state_supervised_pairs", 0) <= 0
        and result["retrieval"]["coarse_beta"] != 0
    ):
        raise ValueError("initial checkpoint has no supervised state branch")
    result["train"].update(
        stage="matching",
        epochs=result["train"].get("matching_epochs", 5),
        context_warmup_epochs=0,
        amp=False,
    )
    # Keep the user's validation cadence and full grid for epoch zero and every
    # evaluated matching epoch. Coefficients and model weights are selected jointly.
    result["matching_initialization"] = (
        deepcopy(source["matching_initialization"])
        if resuming
        else {
            "checkpoint": str(initial_path.resolve()),
            "sha256": sha256_file(initial_path),
            "architecture_version": architecture,
            "epoch": initial["epoch"],
        }
    )
    validate_training_schedule(result)
    return result


def _check_initial_cache(initial, cache):
    """Reject shape/provenance drift before a warm-start can update weights."""
    from rcr.proposed.cache.native import checkpoint_native_metadata

    for key in ("cache_id", "scene_cache_id", "detection_cache_id"):
        if initial.get(key) != getattr(cache, key):
            raise ValueError(f"initial checkpoint {key} differs from the current cache")
    if cache.encoder_metadata != initial.get("encoder_metadata"):
        raise ValueError("initial checkpoint encoder metadata differs from the cache")
    if cache.native.metadata != checkpoint_native_metadata(initial.get("native_cache")):
        raise ValueError("initial checkpoint native FAFA cache differs")
    expected = (
        initial["input_dim"],
        initial["person_input_dim"],
        initial["global_dim"],
        initial["native_input_dim"],
    )
    actual = (cache.scene_dim, cache.person_dim, cache.global_dim, cache.native.dim)
    if actual != expected:
        raise ValueError("initial checkpoint feature dimensions differ from the cache")


def _train_matching(cfg, output, resumed, initial, initial_path):
    """Optimize only the copied matcher, keeping every baseline module fixed."""
    seed = cfg["train"]["seed"]
    seed_everything(seed, deterministic=cfg["runtime"].get("deterministic", True))
    device = resolve_device(cfg)
    cache_paths(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"], cfg["data"]["image_root"])
    train_samples, val_samples = (
        split_samples(data, "train"),
        split_samples(data, "val"),
    )
    evaluation = cfg.get("evaluation", {"enabled": False})
    evaluate = evaluation.get("enabled", False)
    if not train_samples or (evaluate and not val_samples):
        raise ValueError(
            "matching requires a nonempty train split and, when enabled, val split"
        )
    cache = GalleryCache(**gallery_cache_options(cfg))
    check_cache_config(cache, cfg)
    cache.validate_gallery(data.gallery_ids)
    if evaluate:
        cache.validate_samples(inference_samples(val_samples))
    check_query_text_config(cache, cfg)
    _check_initial_cache(initial, cache)
    signature = resume_signature(cfg, data, cache, device, False)
    progress = TrainingProgress(state_pairs_seen=initial["state_supervised_pairs"])
    if resumed is not None:
        progress = verify_resume(resumed, signature)
        verify_best(output, progress)
        cleanup_validation_caches(output, progress)
        if progress.phase == "epoch_end" and progress.epoch == cfg["train"]["epochs"]:
            restore_rng(resumed["training_state"]["rng"])
            write_json(
                output / "training_status.json",
                {
                    "stage": "matching",
                    "epoch": progress.epoch,
                    "phase": progress.phase,
                    "next_batch": progress.next_batch,
                    "global_step": progress.global_step,
                    "complete": True,
                    "reason": "completed",
                },
            )
            return output / (
                "best.pt" if progress.best["epoch"] is not None else "last.pt"
            )

    model_cfg, cache_cfg = cfg["model"], cfg.get("cache", {})
    tokenizer_source = (
        output / "tokenizer"
        if resumed is not None
        else initial_path.parent / "tokenizer"
    )
    tokenizer, text_encoder = load_text_modules(
        model_cfg["text_model"],
        initial["dim"],
        device,
        revision=initial.get("text_model_revision"),
        tokenizer_source=tokenizer_source,
        cache_mib=cache_cfg.get("text_lru_mib", 0),
        lora=text_lora_settings(model_cfg.get("text_lora")),
        train_amp=False,
    )
    load_text_encoder_state(text_encoder, tokenizer, initial["text_encoder"])
    if text_encoder.global_dim != cache.global_dim:
        raise ValueError("CLIP image/text global dimensions differ")
    model = RCRModel.from_config(
        model_cfg,
        input_dim=initial["input_dim"],
        person_input_dim=initial["person_input_dim"],
        native_input_dim=initial["native_input_dim"],
        global_dim=initial["global_dim"],
        max_subjects=initial["model"]["composition.role.weight"].shape[0],
        shared_binding=False,
    ).to(device)
    model.load_initial_weights(initial["model"], initial["architecture_version"])
    model.requires_grad_(False).eval()
    model.matching_head.requires_grad_(True).train()
    text_encoder.requires_grad_(False).eval()
    text_cache = QueryTextCache(tokenizer)
    text_cache.prepare(val_samples if evaluate else [])
    cfg = {**cfg, "clip_text_stats": dict(text_cache.stats)}
    optimizer = torch.optim.AdamW(
        model.matching_head.parameters(),
        lr=cfg["optimizer"].get("matching_lr", 1e-4),
        weight_decay=cfg["optimizer"]["weight_decay"],
    )
    scaler = _grad_scaler(False)
    if resumed is not None:
        optimizer.load_state_dict(resumed["training_state"]["optimizer"])
        scaler.load_state_dict(resumed["training_state"]["scaler"])
    else:
        atomic_write_text(output / "history.jsonl", "")
        tokenizer.save_pretrained(output / "tokenizer")
    write_json(
        output / "runtime.json",
        {**signature["runtime"], "seed": seed, "stage": "matching"},
    )
    supervision = TrainSupervision(
        data, cache, cache_file=cache_cfg.get("supervision_cache")
    )
    supervision.prepare(train_samples, all_train=True, supplemental=True)
    sampling = cfg["train"]["sampling"]
    gallery = split_image_ids(data, "train")
    identity_pools, partial_pools = annotation_candidate_pools(
        data, train_samples, gallery, include_partial=True
    )
    candidate_index = CandidateIndex(
        train_samples,
        gallery,
        identity_pools,
        negative_exclusions(train_samples),
        partial_pools=partial_pools,
    )
    write_json(
        output / "training_data.json",
        {
            "stage": "matching",
            "queries": len(train_samples),
            "gallery": len(gallery),
            "sampling": {
                key: sampling[key]
                for key in (
                    "positives_per_query",
                    "identity_fraction",
                    "partial_id_quota",
                )
            },
            "mining": "none; train-only annotation pools for identity correspondence",
            "supervision": "train-only conservative identity-or-null correspondence",
            "initialization": cfg["matching_initialization"],
        },
    )
    run = _wandb_run(cfg, output, cache, len(train_samples), len(val_samples), progress)
    epochs = cfg["train"]["epochs"]
    every_steps = cfg["checkpointing"]["every_steps"]
    base_lr = cfg["optimizer"].get("matching_lr", 1e-4)
    minimum = cfg["optimizer"].get("min_lr_ratio", 0.1)

    def checkpoint(validation=None):
        return _make_checkpoint(
            epoch=progress.epoch,
            model=model,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            cfg=cfg,
            cache=cache,
            dim=initial["dim"],
            scene_dim=cache.scene_dim,
            person_dim=cache.person_dim,
            best=progress.best,
            state_pairs=progress.state_pairs_seen,
            validation=validation,
        )

    def save_last(*, reason="running"):
        saved = checkpoint()
        saved["training_state"] = training_state(progress, optimizer, scaler, signature)
        save_torch(saved, output / "last.pt")
        status = {
            "stage": "matching",
            "epoch": progress.epoch,
            "phase": progress.phase,
            "next_batch": progress.next_batch,
            "global_step": progress.global_step,
            "complete": progress.phase == "epoch_end" and progress.epoch == epochs,
            "reason": reason,
        }
        write_json(output / "training_status.json", status)
        print("RCR_CHECKPOINT " + json.dumps(status), flush=True)

    def evaluate_and_select():
        selection = _evaluate(
            val_samples,
            data,
            cache,
            tokenizer,
            text_encoder,
            text_cache,
            model,
            device,
            cfg,
            progress.epoch,
            output,
            state_trained=bool(progress.state_pairs_seen),
        )
        metrics = {
            **selection_metrics(selection.metrics),
            **{key: selection.best[key] for key in CALIBRATED_RETRIEVAL_KEYS},
            "calibration_reference_score": selection.rows[0]["checkpoint_score"],
            "calibration_candidates": len(selection.rows),
            "id_map": float(selection.metrics["overall"]["id_map"]),
            **{
                f"full_map_{case.lower()}": float(row["full_map"])
                for case, row in selection.metrics["by_case"].items()
                if row["num_queries"]
            },
        }
        if (
            progress.best["score"] is None
            or metrics["checkpoint_score"] > progress.best["score"]
        ):
            progress.best = {
                "epoch": progress.epoch,
                "full_map": metrics["full_map"],
                "macro_full_map": metrics["macro_full_map"],
                "score": metrics["checkpoint_score"],
                **{key: selection.best[key] for key in CALIBRATED_RETRIEVAL_KEYS},
            }
            saved = checkpoint(selection.best)
            best_path = output / "best.pt"
            save_torch(saved, best_path)
            selected_cfg = {
                **cfg,
                "split": "val",
                "retrieval": {
                    **cfg["retrieval"],
                    **{key: selection.best[key] for key in CALIBRATED_RETRIEVAL_KEYS},
                },
            }
            selection.output["provenance"] = retrieval_metadata(
                data,
                selected_cfg,
                selection.output,
                saved,
                checkpoint_sha256=sha256_file(best_path),
                device=device,
                elapsed_seconds=selection.output["provenance"]["elapsed_seconds"],
            )
            save_selection(output, selection, selected_cfg, epoch=progress.epoch)
        return metrics

    with TrainingControl(run) as control:
        if resumed is not None:
            restore_history(output, progress)
            restore_rng(resumed["training_state"]["rng"])
        else:
            save_last()
        save_config(output / "config.yaml", cfg)
        # Keep epoch zero eligible: refinement never silently replaces a better
        # source model with a worse trained matcher on the current validation set.
        if evaluate and progress.best["epoch"] is None:
            baseline = evaluate_and_select()
            write_json(output / "matching_baseline.json", baseline)
            save_last()
            (output / "evaluation" / "epoch_000" / "pending_validation.pt").unlink(
                missing_ok=True
            )
        first_epoch = progress.epoch + (progress.phase == "epoch_end")
        for epoch in range(first_epoch, epochs + 1):
            resuming_epoch = progress.epoch == epoch and progress.phase != "epoch_end"
            generator = derived_generator(seed, "matching_sampling", epoch)
            batches = training_batches(
                train_samples,
                cfg["train"]["batch_size"],
                generator,
                case_balanced=cfg["train"].get("case_balanced", True),
            )
            plan = [[row["sample_id"] for row in rows] for rows in batches]
            if resuming_epoch:
                if progress.batches != plan:
                    raise ValueError("matching resume batch plan differs")
                generator.set_state(progress.sampling_rng)
            else:
                progress.epoch, progress.phase, progress.next_batch = epoch, "train", 0
                progress.batches, progress.totals = plan, {}
                progress.sampling_rng = generator.get_state()
            fraction = (epoch - 1) / max(1, epochs - 1)
            optimizer.param_groups[0]["lr"] = base_lr * (
                minimum + (1 - minimum) * (1 + math.cos(math.pi * fraction)) / 2
            )
            # eval() is essential: frozen grounding/context dropout must stay off.
            model.eval()
            model.matching_head.train()
            text_encoder.eval()
            if control.stopping:
                save_last(reason="interrupted")
                return output / (
                    "best.pt" if progress.best["epoch"] is not None else "last.pt"
                )
            for batch_index in tqdm(
                range(progress.next_batch, len(batches)),
                desc=f"matching {epoch}/{epochs}",
            ):
                rows = batches[batch_index]
                sampled = sample_candidates(
                    rows,
                    cfg["train"]["candidates"],
                    generator,
                    index=candidate_index,
                    positives_per_query=sampling["positives_per_query"],
                    identity_fraction=sampling["identity_fraction"],
                    partial_id_quota=sampling["partial_id_quota"],
                )
                batch = prepare_matching_batch(
                    rows,
                    sampled.images,
                    cache,
                    supervision=supervision,
                    duplicate_iou=model.fine_matching["duplicate_iou"],
                )
                optimizer.zero_grad(set_to_none=True)
                loss, parts = compute_matching_loss(
                    model, batch, margin=cfg["train"].get("matching_margin", 0.1)
                )
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("non-finite matching loss")
                values = {
                    key: float(value.detach().cpu())
                    if isinstance(value, torch.Tensor)
                    else float(value)
                    for key, value in parts.items()
                }
                if values["matching_trainable_rows"] > 0:
                    loss.backward()
                    if any(
                        parameter.grad is not None
                        and not torch.isfinite(parameter.grad).all().item()
                        for parameter in model.matching_head.parameters()
                    ):
                        raise FloatingPointError("non-finite matching gradient")
                    optimizer.step()
                    progress.global_step += 1
                for key, value in values.items():
                    increment = value * len(rows) if key == "matching" else value
                    progress.totals[key] = progress.totals.get(key, 0.0) + increment
                progress.next_batch = batch_index + 1
                progress.sampling_rng = generator.get_state()
                last_batch = progress.next_batch == len(batches)
                if last_batch:
                    progress.phase = "validation"
                if (
                    last_batch
                    or progress.next_batch % every_steps == 0
                    or control.stopping
                ):
                    save_last(reason="interrupted" if control.stopping else "running")
                if control.stopping:
                    return output / (
                        "best.pt" if progress.best["epoch"] is not None else "last.pt"
                    )
            if progress.totals.get("matching_trainable_rows", 0) == 0:
                raise RuntimeError(
                    "no trainable matching rows; inspect crop supervision"
                )
            should_evaluate = evaluate and (
                epoch % evaluation["every_epochs"] == 0 or epoch == epochs
            )
            metrics = evaluate_and_select() if should_evaluate else {}
            epoch_log = {
                "epoch": epoch,
                "phase": "matching",
                "matching_lr": optimizer.param_groups[0]["lr"],
                **{
                    f"train_{key}": value / len(train_samples)
                    if key == "matching"
                    else value
                    for key, value in progress.totals.items()
                },
                **{f"val_{key}": value for key, value in metrics.items()},
            }
            progress.history.append(epoch_log)
            progress.phase = "epoch_end"
            restore_history(output, progress)
            if run is not None:
                run.log(
                    {
                        "epoch": epoch,
                        "global_step": progress.global_step,
                        **{
                            f"epoch/{key}": value
                            for key, value in epoch_log.items()
                            if key != "phase"
                        },
                    }
                )
                if progress.best["epoch"] is not None:
                    run.summary["best_epoch"] = progress.best["epoch"]
                    run.summary["best_val_full_map"] = progress.best["full_map"]
                    run.summary["best_val_macro_full_map"] = progress.best[
                        "macro_full_map"
                    ]
                    run.summary["best_val_checkpoint_score"] = progress.best["score"]
                    for key in CALIBRATED_RETRIEVAL_KEYS:
                        run.summary[f"best_{key}"] = progress.best[key]
            save_last(reason="interrupted" if control.stopping else "running")
            cleanup_validation_caches(output, progress)
            if control.stopping:
                break
    return output / ("best.pt" if progress.best["epoch"] is not None else "last.pt")


def _train_base(cfg: dict, *, resume: str | Path | None = None) -> Path:
    """Train on ``train`` and select ``best.pt`` by calibrated validation mAP."""
    validate_training_schedule(cfg)
    cfg = _training_config(cfg)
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
        return _train(cfg, output, checkpoint)


def _train(cfg, output, resumed):
    warmup_epochs = cfg["train"].get("context_warmup_epochs", 0)
    evaluation = cfg.get("evaluation", {"enabled": False})
    sampling = cfg["train"]["sampling"]
    max_negatives = cfg["train"]["candidates"] - 1
    semantic_hard = (
        sampling["semantic_hard_fraction"] > 0
        and int(max_negatives * sampling["identity_fraction"]) > 0
    )
    identity_rejection = (
        cfg["loss"]["context_weight"] > 0
        and cfg["loss"]["context_rejection_weight"] > 0
        and int(max_negatives * sampling["hard_fraction"]) > 0
    )
    fine_mining = semantic_hard or identity_rejection
    context_enabled = cfg["loss"]["context_weight"] > 0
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

    cache = GalleryCache(**gallery_cache_options(cfg))
    check_cache_config(cache, cfg)
    cache.validate_gallery(data.gallery_ids)
    if evaluation.get("enabled", False):
        cache.validate_samples(inference_samples(val_samples))
    if fine_mining or context_enabled:
        # Fail before label preparation or epoch 1, not at the first refresh.
        cache.validate_samples(inference_samples(train_samples))
    check_query_text_config(cache, cfg)
    amp = bool(cfg["train"].get("amp", False)) and device.type == "cuda"
    signature = resume_signature(cfg, data, cache, device, amp)
    progress = TrainingProgress()
    if resumed is not None:
        progress = verify_resume(resumed, signature)
        verify_best(output, progress)
        verify_matching_seed(output, progress)
        cleanup_validation_caches(output, progress)
        if progress.phase == "epoch_end" and progress.epoch == cfg["train"]["epochs"]:
            restore_rng(resumed["training_state"]["rng"])
            write_json(
                output / "training_status.json",
                {
                    "stage": "base",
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
    )
    identity_settings = cfg["train"]["identity_sampling"]
    use_extra_identities = (
        identity_settings["max_crops"] > 0 and cfg["loss"]["identity_weight"] != 0
    )
    supervision.prepare(
        train_samples,
        all_train=use_extra_identities or context_enabled,
        supplemental=context_enabled
        or (use_extra_identities and identity_settings["hard_negative_fraction"] > 0),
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
        include_partial=sampling["partial_id_quota"] > 0,
    )
    excluded = negative_exclusions(train_samples)
    candidate_index = CandidateIndex(
        train_samples,
        train_gallery,
        identity_pools,
        excluded,
        partial_pools=partial_pools,
    )
    # Raw H can replace a slot only when the base draw leaves random mined slots.
    semantic_context_queries = set()
    if semantic_hard and sampling["semantic_context_quota"]:
        size = cfg["train"]["candidates"]
        for sid, (positives, _, negatives) in candidate_index.rows.items():
            npos = min(sampling["positives_per_query"], len(positives), size - 1)
            quota = int((size - npos) * sampling["identity_fraction"])
            mined_quota = math.ceil(quota * sampling["semantic_hard_fraction"])
            if quota < len(negatives) and mined_quota > sampling["semantic_top_quota"]:
                semantic_context_queries.add(sid)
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
        raise ValueError("CLIP image/text global dimensions differ")
    text_cache = QueryTextCache(tokenizer)
    text_cache.prepare(
        [*train_samples, *(val_samples if evaluation.get("enabled", False) else [])]
    )
    cfg = {**cfg, "clip_text_stats": dict(text_cache.stats)}
    print(f"CLIP text policy (77 tokens): {text_cache.stats}", flush=True)
    model = RCRModel.from_config(
        model_cfg,
        input_dim=scene_dim,
        global_dim=cache.global_dim,
        person_input_dim=person_dim,
        native_input_dim=(
            cache.native.dim if model_cfg.get("context_person_tokens", False) else None
        ),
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
        atomic_write_text(output / "history.jsonl", "")
        tokenizer.save_pretrained(output / "tokenizer")
    write_json(
        output / "runtime.json",
        {
            **signature["runtime"],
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

    def make_checkpoint(validation=None, *, best=None):
        return _make_checkpoint(
            epoch=progress.epoch,
            model=model,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            cfg=cfg,
            cache=cache,
            dim=dim,
            scene_dim=scene_dim,
            person_dim=person_dim,
            best=progress.best if best is None else best,
            state_pairs=progress.state_pairs_seen + progress.state_pairs_epoch,
            validation=validation,
        )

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
            if epoch > warmup_epochs:
                split_reasoning_binding(model, optimizer)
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
            in_warmup = epoch <= warmup_epochs and cfg["loss"]["context_weight"] > 0
            phase = "warmup" if in_warmup else "joint"
            epoch_loss = {
                **cfg["loss"],
                "context_weight": 0.0 if in_warmup else cfg["loss"]["context_weight"],
                "context_rejection_weight": (
                    cfg["loss"]["context_rejection_weight"]
                    if identity_rejection and epoch - 1 >= sampling["warmup_epochs"]
                    else 0.0
                ),
            }
            # Warmup skips context and its native tokens.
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
                and identity_settings["hard_negative_fraction"] > 0
                and epoch_index >= sampling["warmup_epochs"]
            )
            hard_quota = int(
                (cfg["train"]["candidates"] - 1) * sampling["hard_fraction"]
            )
            rejection_mining_weight = (
                sampling["rejection_mining_context_weight"]
                if epoch_loss["context_weight"]
                and epoch_loss["context_rejection_weight"]
                else 0.0
            )
            if (
                not resuming_epoch
                and (hard_quota or semantic_hard)
                and epoch_index >= sampling["warmup_epochs"]
                and (epoch_index - sampling["warmup_epochs"])
                % sampling["refresh_every_epochs"]
                == 0
            ):
                progress.hard_pools = mine_hard_negatives(
                    train_samples,
                    cache,
                    tokenizer,
                    text_encoder,
                    model,
                    device,
                    gallery_ids=train_gallery,
                    retrieval=cfg["retrieval"],
                    pool_size=sampling["pool_size"],
                    excluded=excluded,
                    query_batch_size=cfg["train"].get("mining_batch_size", 1),
                    text_cache=text_cache,
                    identity_image_ids=identity_images,
                    semantic_hard=semantic_hard,
                    semantic_context_queries=semantic_context_queries
                    if epoch_loss["context_weight"]
                    else (),
                    identity_rejection=identity_rejection,
                    rejection_mining_context_weight=rejection_mining_weight,
                )
                write_json(
                    output / "hard_negatives.json",
                    {
                        "epoch": epoch,
                        "mining": "coarse_then_fine" if fine_mining else "coarse",
                        "normalization": (
                            "per_query_screened_union_population"
                            if fine_mining
                            else "split_gallery_population"
                        ),
                        "retrieval": {
                            **cfg["retrieval"],
                            "context_weight": MINING_CONTEXT_WEIGHT,
                        },
                        "screen_pool_size": sampling["pool_size"],
                        "semantic_top_quota": sampling["semantic_top_quota"],
                        "semantic_context_quota": sampling["semantic_context_quota"],
                        "rejection_mining_context_weight": rejection_mining_weight,
                        "rejection_normalization": (
                            "per_query_screened_wrong_id_population"
                        ),
                        "pools": progress.hard_pools,
                    },
                )
            batches = training_batches(
                train_samples,
                cfg["train"]["batch_size"],
                generator,
                case_balanced=cfg["train"].get("case_balanced", True),
            )
            if resuming_epoch:
                if progress.batches != [
                    [row["sample_id"] for row in batch] for batch in batches
                ]:
                    raise ValueError(
                        "resume batch plan differs from the seeded training order"
                    )
                batches = [
                    [data.samples_by_id[key] for key in row] for row in progress.batches
                ]
                generator.set_state(progress.sampling_rng)
                identity_generator.set_state(progress.identity_rng)
            else:
                progress.batches = [
                    [row["sample_id"] for row in batch] for batch in batches
                ]
            model.train()
            text_encoder.train()
            totals = dict.fromkeys(
                (
                    "loss",
                    "grounding",
                    "identity",
                    "coarse",
                    "context",
                    "context_semantic",
                    "context_rejection",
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
                if cfg["loss"]["state_weight"]
                else None
            )
            candidate_totals = {
                "candidate_semantic_hard": 0,
                "candidate_semantic_context": 0,
                "candidate_semantic_context_used": 0,
                "candidate_identity_hard": 0,
                "candidate_partial_id": 0,
                "candidate_rejection_context": 0,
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
                "identity_sampling": identity_settings if crop_mining else None,
                "fafa_pooling": fafa_pooling,
                "defer_native_targets": True,
                "load_target_context": fafa_pooling is not None,
                "audit_context_members": fafa_pooling is not None,
                "defer_target_scenes": fafa_pooling is not None,
                "preserve_storage": device.type == "cuda",
                "pack_target_persons": True,
            }

            def prepare_training_batch(
                index_rows,
                sampling_worker=sampling_worker,
                identity_worker=identity_worker,
                visual_options=visual_options,
                hard_pools=progress.hard_pools,
                rejection_enabled=bool(epoch_loss["context_rejection_weight"]),
                rejection_mining_weight=rejection_mining_weight,
            ):
                batch_index, rows = index_rows
                sampled = sample_candidates(
                    rows,
                    cfg["train"]["candidates"],
                    sampling_worker,
                    index=candidate_index,
                    positives_per_query=sampling["positives_per_query"],
                    identity_fraction=sampling["identity_fraction"],
                    hard_pools=hard_pools,
                    hard_fraction=sampling["hard_fraction"],
                    semantic_hard_fraction=sampling["semantic_hard_fraction"],
                    semantic_top_quota=sampling["semantic_top_quota"],
                    semantic_context_quota=sampling["semantic_context_quota"],
                    identity_rejection=identity_rejection,
                    partial_id_quota=sampling["partial_id_quota"],
                    rejection_mining_context_weight=rejection_mining_weight,
                )
                identity_crops = (
                    identity_sampler.sample(rows, sampled.images, identity_worker)
                    if identity_sampler is not None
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
                    enumerate(batches[progress.next_batch :], progress.next_batch),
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
                candidate_totals["candidate_semantic_hard"] += (
                    sampled.semantic_hard_count
                )
                candidate_totals["candidate_identity_hard"] += (
                    sampled.identity_hard_count
                )
                candidate_totals["candidate_partial_id"] += sampled.partial_id_count
                candidate_totals["candidate_rejection_context"] += (
                    sampled.rejection_context_count
                )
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
                    text_cache=text_cache,
                    prepared_visual=prepared_visual,
                    **visual_options,
                )
                if any(sampled.semantic_context_ids):
                    candidate_totals["candidate_semantic_context"] += sum(
                        map(len, sampled.semantic_context_ids)
                    )
                    batch["semantic_context_mask"] = torch.tensor(
                        [
                            [image in chosen for image in images]
                            for images, chosen in zip(
                                candidates, sampled.semantic_context_ids, strict=True
                            )
                        ],
                        dtype=torch.bool,
                        device=device,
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
                    used = host_metrics.pop("semantic_context_used", None)
                    if used is not None:
                        candidate_totals["candidate_semantic_context_used"] += int(used)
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
                # Base training preserves the original identity matching exactly.
                # The independent head is optimized only in the refinement stage.
                model.initialize_matching_head()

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
                            "train/model_lr": optimizer.param_groups[0]["lr"],
                            "train/text_lr": optimizer.param_groups[1]["lr"],
                            **(
                                {"train/text_lora_lr": optimizer.param_groups[2]["lr"]}
                                if use_text_lora
                                else {}
                            ),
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
                "model_lr": optimizer.param_groups[0]["lr"],
                "text_lr": optimizer.param_groups[1]["lr"],
                **(
                    {"text_lora_lr": optimizer.param_groups[2]["lr"]}
                    if use_text_lora
                    else {}
                ),
                **{
                    f"train_{name}": value / len(train_samples)
                    for name, value in totals.items()
                },
                **{f"train_{name}": value for name, value in crop_totals.items()},
                **{f"train_{name}": value for name, value in candidate_totals.items()},
                **{f"train_{name}": value for name, value in fine_metrics.items()},
            }
            optimizer.zero_grad(set_to_none=True)
            is_best = False
            is_matching_seed = False
            validation = None
            should_evaluate = evaluation.get("enabled", False) and (
                epoch % evaluation["every_epochs"] == 0 or epoch == epochs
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
                epoch_log.update(
                    {f"val_{key}": value for key, value in metrics.items()}
                )
                candidate = {
                    "epoch": epoch,
                    "full_map": metrics["full_map"],
                    "macro_full_map": metrics["macro_full_map"],
                    "score": metrics["checkpoint_score"],
                    **{key: metrics[key] for key in CALIBRATED_RETRIEVAL_KEYS},
                }
                if (
                    progress.best["score"] is None
                    or metrics["checkpoint_score"] > progress.best["score"]
                ):
                    progress.best = dict(candidate)
                    is_best = True
                if epoch > warmup_epochs and (
                    progress.matching_seed is None
                    or metrics["checkpoint_score"] > progress.matching_seed["score"]
                ):
                    progress.matching_seed = dict(candidate)
                    is_matching_seed = True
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
            if is_matching_seed:
                seed_path = output / "matching_seed.pt"
                save_torch(
                    make_checkpoint(validation.best, best=progress.matching_seed),
                    seed_path,
                )
                write_json(
                    output / "matching_seed.json",
                    {
                        **progress.matching_seed,
                        "checkpoint_sha256": sha256_file(seed_path),
                        "selection": "best calibrated validation after context warmup",
                    },
                )
            if is_best:
                best_path = output / "best.pt"
                checkpoint = make_checkpoint(validation.best)
                save_torch(checkpoint, best_path)
                selected_cfg = {
                    **cfg,
                    "split": "val",
                    "retrieval": {
                        **cfg["retrieval"],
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
                    "epoch/model_lr": epoch_log["model_lr"],
                    "epoch/text_lr": epoch_log["text_lr"],
                    **(
                        {"epoch/text_lora_lr": epoch_log["text_lora_lr"]}
                        if use_text_lora
                        else {}
                    ),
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
