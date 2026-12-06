"""Two-stage RCR training over frozen features and fixed TRAIN assignments."""

import json
import math
import uuid
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from tqdm import tqdm

from rcr.common.config import (
    calibration_settings,
    checkpoint_settings,
    save_config,
    validate_training_schedule,
)
from rcr.common.data import load_rcr_data, split_image_ids, split_samples
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import (
    derived_generator,
    evaluating,
    resolve_device,
    seed_everything,
)
from rcr.common.torch_io import save_torch
from rcr.dataset.audit import negative_exclusions
from rcr.evaluation.provenance import digest_json, retrieval_metadata
from rcr.proposed.batch import (
    build_batch,
    build_context_batch,
    build_supervision,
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
    fit_context_calibration,
    fit_coverage_weight,
    fit_grounding_gate,
    save_selection,
)
from rcr.proposed.contracts import (
    CALIBRATED_RETRIEVAL_KEYS,
    validate_checkpoint_contract,
)
from rcr.proposed.diagnostics import validation_diagnostics
from rcr.proposed.identity import IdentityCropSampler, identity_sampling_settings
from rcr.proposed.losses import (
    _context_scores,
    compute_context_loss,
    compute_loss,
    loss_settings,
)
from rcr.proposed.matching import matching_settings
from rcr.proposed.nn.encoders import QueryTextCache, check_encoder_config
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.prefetch import OrderedPrefetch
from rcr.proposed.ranking import (
    mine_hard_negatives,
    prepare_shortlists,
    retrieval_settings,
    retrieve_rankings,
)
from rcr.proposed.resume import (
    TrainingControl,
    TrainingProgress,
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
    CandidateIndex,
    annotation_candidate_pools,
    reviewed_candidate_pools,
    sample_candidates,
    sample_context_candidates,
    sampling_settings,
    training_batches,
)
from rcr.proposed.supervision import TrainSupervision, verified_text_negatives


def _grad_scaler(enabled):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def build_optimizer(model, config):
    return torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )


def _training_config(cfg):
    cfg = deepcopy(cfg)
    check_encoder_config(cfg)
    validate_training_schedule(cfg)
    cfg["loss"] = loss_settings(cfg["loss"])
    cfg["checkpointing"] = checkpoint_settings(cfg.get("checkpointing", {}))
    cfg["model"]["fine_matching"] = matching_settings(cfg["model"].get("fine_matching"))
    cfg["retrieval"] = retrieval_settings(cfg["retrieval"])
    cfg["train"]["identity_sampling"] = identity_sampling_settings(
        cfg["train"].get("identity_sampling", {})
    )
    cfg["train"]["sampling"] = sampling_settings(cfg["train"].get("sampling", {}))
    cfg["train"]["calibration"] = calibration_settings(
        cfg["train"].get("calibration", {})
    )
    if not (
        cfg["loss"]["grounding_weight"]
        and cfg["loss"]["identity_weight"]
        and cfg["loss"]["context_weight"]
    ):
        raise ValueError(
            "RCR training requires grounding, identity and context supervision"
        )
    cfg.setdefault("evaluation", {"enabled": False})
    cfg["checkpoint"] = str(
        Path(cfg["output"]["dir"])
        / ("best.pt" if cfg["evaluation"]["enabled"] else "last.pt")
    )
    cfg["split"] = "val"
    for key in list(cfg):
        if key.startswith("selected_"):
            del cfg[key]
    return cfg


def _checkpoint(
    epoch, model, cfg, cache, text_cache, signature, progress, *, context, validation
):
    return {
        "epoch": epoch,
        "model": model.state_dict(),
        "config": cfg,
        "input_dim": cache.scene_dim,
        "person_input_dim": cache.person_dim,
        "text_input_dim": text_cache.dim,
        "global_dim": cache.global_dim,
        "encoder_metadata": cache.encoder_metadata,
        "cache_id": cache.cache_id,
        "scene_cache_id": cache.scene_cache_id,
        "detection_cache_id": cache.detection_cache_id,
        "native_cache": cache.native.metadata,
        "text_cache": text_cache.signature,
        "train_sha256": signature["inputs"]["train"],
        "architecture_version": model.architecture_version,
        "person_views": "body_head",
        "context_trained": context,
        "best_epoch": progress.best["epoch"],
        "best_full_map": progress.best["full_map"],
        "best_macro_full_map": progress.best["macro_full_map"],
        "best_score": progress.best["score"],
        **{f"best_{key}": progress.best[key] for key in CALIBRATED_RETRIEVAL_KEYS},
        "validation": validation,
    }


def _load_warmup_base(path, model, cache, text_cache, signature):
    source = torch.load(path, map_location="cpu", weights_only=True)
    validate_checkpoint_contract(source)
    for key in ("cache_id", "scene_cache_id", "detection_cache_id", "encoder_metadata"):
        if source[key] != getattr(cache, key):
            raise ValueError(f"warm-up checkpoint differs from current {key}")
    if (
        source["train_sha256"] != signature["inputs"]["train"]
        or source["text_cache"] != text_cache.signature
    ):
        raise ValueError(
            "warm-up checkpoint has a different TRAIN split or text feature policy"
        )
    if source["config"]["model"]["fine_matching"] != model.fine_matching:
        raise ValueError("warm-up checkpoint uses different identity matching settings")
    for name in model.matching_base_modules:
        prefix = name + "."
        module = {
            key.removeprefix(prefix): value
            for key, value in source["model"].items()
            if key.startswith(prefix)
        }
        model.get_submodule(name).load_state_dict(module)


@torch.inference_mode()
def _fit_gate(model, samples, cache, text_cache, supervision, device, settings):
    values, foreground, correct = [], [], []
    size = settings["query_batch_size"]
    with evaluating(model):
        for start in range(0, len(samples), size):
            batch = samples[start : start + size]
            images = [row["query_image_id"] for row in batch]
            evidence = cache.load_evidence(
                torch.tensor([cache.by_id[key] for key in images])
            ).to(device)
            text = {
                key: value.to(device)
                for key, value in text_cache.batch(batch, conditions=False).items()
            }
            logits = model.grounding(
                evidence, text["selections"], text["selection_mask"]
            )
            targets, labels = build_supervision(
                supervision.load_ids(images, logits.shape[-1]),
                [row["subjects"] for row in batch],
            )
            owner_score, owner = (
                logits.float()
                .masked_fill(~text["subject_mask"][..., None], -torch.inf)
                .max(1)
            )
            known = (labels >= 0) & evidence.roi_mask.any(-1).cpu()
            values.append(owner_score.cpu()[known])
            foreground.append(targets.bool().any(1)[known])
            correct.append(
                targets.gather(1, owner.cpu()[:, None]).squeeze(1).bool()[known]
            )
    return fit_grounding_gate(
        torch.cat(values), torch.cat(foreground), torch.cat(correct), settings["tau_bg"]
    )


def _verified_assignments(samples, cache, fixed, verified, identities):
    result = {}
    for sample in samples:
        key = sample["sample_id"]
        if key not in verified or sample["target_image_id"] not in identities[key]:
            continue
        row = fixed["rows"][key]
        target = cache.by_id[sample["target_image_id"]]
        position = (row["targets"] == target).nonzero().flatten()
        if len(position) != 1:
            raise ValueError(
                f"{key}: verified TRAIN pair is missing its frozen assignment"
            )
        slot = int(position[0])
        if row["coverage"][slot] > 0:
            result[key] = (slot, verified[key])
    return result


@torch.inference_mode()
def _fit_context(
    model, samples, pools, fixed, verified, cache, text_cache, device, cfg, settings
):
    train = cfg["train"]
    generator = derived_generator(train["seed"], "calibration")
    order = torch.randperm(len(samples), generator=generator)[
        : train.get("calibration_queries", 256)
    ]
    subset = [samples[i] for i in order.tolist()]
    scores, base, coverages, pos, neg = [], [], [], [], []
    offset = 0
    with evaluating(model):
        for start in range(0, len(subset), train["batch_size"]):
            rows = subset[start : start + train["batch_size"]]
            plans = sample_context_candidates(
                rows, pools, fixed, verified, generator, settings["coverage_weight"]
            )
            batch = build_context_batch(rows, plans, fixed, cache, text_cache)
            if batch is None:
                continue
            logits = _context_scores(
                model, batch, device, train["context_batch_size"]
            ).cpu()
            z, coverage = batch["score_base"].unbind(-1)
            p, n, kinds = batch["pairs"].unbind(-1)
            pos.append(p[kinds == 0] + offset)
            neg.append(n[kinds == 0] + offset)
            scores.append(logits)
            base.append(z + settings["coverage_weight"] * coverage)
            coverages.append(coverage)
            offset += len(logits)
    if scores:
        tensors = [torch.cat(rows) for rows in (scores, base, coverages, pos, neg)]
        return fit_context_calibration(
            *tensors, settings, train["calibration"]["context_weights"]
        )
    return {
        key: settings[key]
        for key in ("context_center", "context_scale", "context_weight")
    }


def _start_wandb(cfg, progress):
    if not cfg.get("wandb", {}).get("enabled", False):
        return None
    import wandb

    settings = cfg["wandb"]
    project = settings["project"]
    if progress.wandb_project not in (None, project):
        raise ValueError("resume must retain the W&B project or disable tracking")
    progress.wandb_project = project
    progress.wandb_id = progress.wandb_id or uuid.uuid4().hex[:8]
    return wandb.init(
        project=project,
        name=settings.get("name"),
        mode=settings.get("mode"),
        id=progress.wandb_id,
        resume="allow",
        dir=cfg["output"]["dir"],
        config={
            key: cfg[key]
            for key in ("model", "train", "loss", "optimizer", "retrieval")
        },
    )


def train(cfg, *, resume=None, warmup_base=None):
    cfg = _training_config(cfg)
    output = Path(cfg["output"]["dir"])
    if resume and warmup_base:
        raise ValueError("choose resume or a warm-up base")
    with training_lock(output):
        if resume:
            path = output / "last.pt" if resume in ("auto", True) else Path(resume)
            state = load_resume(path, output)
        else:
            require_new_run(output)
            state = None
        return _train(cfg, output, state, warmup_base)


def _train(cfg, output, resumed, warmup_base):
    train_cfg, evaluation = cfg["train"], cfg["evaluation"]
    warmup = train_cfg["context_warmup_epochs"]
    seed = train_cfg["seed"]
    seed_everything(seed, deterministic=cfg["runtime"].get("deterministic", True))
    device = resolve_device(cfg)
    amp = train_cfg.get("amp", False) and device.type == "cuda"
    amp_dtype = torch.float16
    if amp and torch.cuda.get_device_capability(device)[0] >= 8:
        amp_dtype = torch.bfloat16
    cache_paths(cfg)
    paths = cfg["data"]
    data = load_rcr_data(paths["final_dir"], paths["image_root"])
    samples = split_samples(data, "train")
    train_gallery = split_image_ids(data, "train")
    val = split_samples(data, "val") if evaluation["enabled"] else []
    if not samples or (evaluation["enabled"] and not val):
        raise ValueError(
            "training requires TRAIN queries and a non-empty enabled VAL split"
        )
    required = verified_text_negatives(data, samples)
    reviewed = (
        reviewed_candidate_pools(paths["positive_catalog"], samples)
        if paths.get("positive_catalog")
        else None
    )
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    check_cache_config(cache, cfg, current_detections=True)
    check_query_text_config(cache, cfg)
    cache.validate_samples(samples + val)
    text_cache = QueryTextCache(
        paths["text_cache"], lru_mib=cfg.get("cache", {}).get("text_lru_mib", 256)
    )
    text_cache.validate_samples(samples + val)
    text_cache.validate_samples(list(required.values()), selections=False)
    signature = resume_signature(cfg, data, cache, device, amp)
    signature["runtime"]["amp_dtype"] = str(amp_dtype) if amp else None
    signature["inputs"].update(
        text_cache=text_cache.signature,
        verified_train_sha256=digest_json(required),
        reviewed_train_sha256=digest_json(
            {key: sorted(ids) for key, ids in (reviewed or {}).items()}
        ),
    )
    model = RCRModel.from_config(
        cfg["model"],
        input_dim=cache.scene_dim,
        person_input_dim=cache.person_dim,
        text_input_dim=text_cache.dim,
    ).to(device)
    optimizer = build_optimizer(model, cfg["optimizer"])
    scaler = _grad_scaler(amp and amp_dtype == torch.float16)

    optimizer_steps = 0

    def count_update(*_):
        nonlocal optimizer_steps
        optimizer_steps += 1

    optimizer.register_step_post_hook(count_update)

    progress = TrainingProgress()
    fixed_path = output / "frozen_candidates.pt"
    fixed = None
    if resumed is not None:
        progress = verify_resume(resumed, signature)
        verify_best(output, progress)
        model.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["training_state"]["optimizer"])
        scaler.load_state_dict(resumed["training_state"]["scaler"])
        if progress.frozen_candidates_sha256 is not None:
            if (
                not fixed_path.is_file()
                or sha256_file(fixed_path) != progress.frozen_candidates_sha256
            ):
                raise ValueError("TRAIN frozen assignments changed after checkpoint")
            fixed = torch.load(
                str(fixed_path), weights_only=True, map_location="cpu", mmap=True
            )
    elif warmup_base is not None:
        _load_warmup_base(warmup_base, model, cache, text_cache, signature)
        progress.epoch = warmup
        progress.warmup_base_sha256 = sha256_file(warmup_base)

    def checkpoint_config():
        return {**cfg, "retrieval": {**cfg["retrieval"], **progress.score_calibration}}

    def save_last(reason="running", validation=None):
        context = progress.epoch > warmup
        checkpoint = _checkpoint(
            progress.epoch,
            model,
            checkpoint_config(),
            cache,
            text_cache,
            signature,
            progress,
            context=context,
            validation=validation,
        )
        checkpoint["training_state"] = training_state(
            progress, optimizer, scaler, signature
        )
        save_torch(checkpoint, output / "last.pt")
        write_json(
            output / "training_status.json",
            {
                "epoch": progress.epoch,
                "phase": progress.phase,
                "next_batch": progress.next_batch,
                "global_step": progress.global_step,
                "reason": reason,
                "complete": reason == "completed",
            },
        )

    save_config(output / "config.yaml", cfg)
    restore_history(output, progress)
    write_json(output / "runtime.json", signature["runtime"])
    remaining = progress.epoch + int(progress.phase == "epoch_end")
    if remaining > train_cfg["epochs"]:
        return output / ("best.pt" if progress.best["epoch"] is not None else "last.pt")

    supervision = TrainSupervision(
        data,
        cache,
        cache_file=cfg.get("cache", {}).get("supervision_cache"),
        settings=cfg.get("supervision", {}),
    )
    id_cfg, sampling = train_cfg["identity_sampling"], train_cfg["sampling"]
    extra = id_cfg["max_crops"] > 0 and remaining <= warmup
    supervision.prepare(
        samples,
        all_train=extra,
        supplemental=extra and id_cfg["hard_negative_fraction"] > 0,
    )
    identity_sampler = IdentityCropSampler(supervision, id_cfg) if extra else None
    identities, partial = annotation_candidate_pools(
        data,
        samples,
        train_gallery,
        include_partial=remaining <= warmup and sampling["partial_id_quota"] > 0,
    )
    excluded = negative_exclusions(samples)
    candidate_index = CandidateIndex(
        samples, train_gallery, identities, excluded, partial_pools=partial
    )
    write_json(
        output / "training_data.json",
        {
            "split": "train",
            "queries": len(samples),
            "gallery": len(train_gallery),
            "verified_text_pairs": len(required),
            "train_sha256": signature["inputs"]["train"],
            "verified_text_sha256": signature["inputs"]["verified_train_sha256"],
        },
    )
    run = _start_wandb(cfg, progress)
    if resumed is not None:
        restore_rng(resumed["training_state"]["rng"])
    val_fixed, pools, eligible_text = None, None, None
    val_gallery = split_image_ids(data, "val") if val else []
    epochs = train_cfg["epochs"]
    train_by_id = {row["sample_id"]: row for row in samples}
    performance_path = output / "performance.json"
    performance = (
        [
            row
            for row in json.loads(performance_path.read_text())
            if row["epoch"] < remaining
        ]
        if resumed is not None and performance_path.is_file()
        else []
    )
    with TrainingControl(run) as control:
        for epoch in range(remaining, epochs + 1):
            started = perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            context = epoch > warmup
            model.set_stage(context=context)
            model.train()
            if context and pools is None:
                settings = checkpoint_config()["retrieval"]
                if fixed is None:
                    tau = _fit_gate(
                        model, samples, cache, text_cache, supervision, device, settings
                    )
                    progress.score_calibration["tau_bg"] = tau
                    settings = {**settings, "tau_bg": tau}
                    fixed = prepare_shortlists(
                        samples,
                        cache,
                        text_cache,
                        model,
                        device,
                        train_gallery,
                        settings,
                        description="TRAIN mining",
                        retain_rankings=False,
                        extra_targets={
                            row["sample_id"]: [row["target_image_id"]]
                            for row in samples
                            if row["sample_id"] in required
                        },
                    )
                    progress.score_calibration["coverage_weight"] = fit_coverage_weight(
                        fixed,
                        identities,
                        train_cfg["calibration"]["coverage_weights"],
                        settings["coverage_weight"],
                    )
                    save_torch(fixed, fixed_path)
                    progress.frozen_candidates_sha256 = sha256_file(fixed_path)
                pools = mine_hard_negatives(
                    samples, fixed, identities, excluded, reviewed
                )
                eligible_text = _verified_assignments(
                    samples, cache, fixed, required, identities
                )
                if required and not eligible_text:
                    raise ValueError(
                        "no verified TRAIN text pair has positive identity coverage"
                    )
                if (
                    not any(
                        row["positives"] and row["semantic"] for row in pools.values()
                    )
                    and not eligible_text
                ):
                    raise ValueError(
                        "no TRAIN context pairs have positive identity coverage"
                    )
                write_json(
                    output / "hard_negatives.json",
                    {
                        "split": "train",
                        "frozen_candidates_sha256": progress.frozen_candidates_sha256,
                        "image_queries": sum(
                            bool(p["positives"] and p["semantic"])
                            for p in pools.values()
                        ),
                        "text_queries": len(eligible_text),
                        "pools": pools,
                    },
                )
            current = [
                row
                for row in samples
                if not context
                or (
                    pools[row["sample_id"]]["positives"]
                    and pools[row["sample_id"]]["semantic"]
                )
                or row["sample_id"] in eligible_text
            ]
            stages = warmup if not context else epochs - warmup
            index = epoch - 1 if not context else epoch - warmup - 1
            minimum = cfg["optimizer"].get("min_lr_ratio", 0.1)
            lr = cfg["optimizer"]["lr"] * (
                minimum
                + (1 - minimum) * (1 + math.cos(math.pi * index / max(1, stages))) / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            if progress.phase == "epoch_end":
                batches = training_batches(
                    current,
                    train_cfg["batch_size"],
                    derived_generator(seed, "query_batches", epoch),
                    case_balanced=train_cfg.get("case_balanced", True),
                )
                progress.epoch, progress.phase, progress.next_batch = epoch, "train", 0
                progress.batches = [
                    [row["sample_id"] for row in batch] for batch in batches
                ]
                progress.totals, progress.updates = {}, 0
            coverage_weight = checkpoint_config()["retrieval"]["coverage_weight"]

            def prepare(
                input_row,
                *,
                epoch=epoch,
                context=context,
                pools=pools,
                fixed=fixed,
                eligible_text=eligible_text,
                coverage_weight=coverage_weight,
            ):
                batch_index, ids = input_row
                batch = [train_by_id[key] for key in ids]
                step_seed = (epoch << 32) | batch_index
                generator = derived_generator(seed, "candidates", step_seed)
                if context:
                    plans = sample_context_candidates(
                        batch, pools, fixed, eligible_text, generator, coverage_weight
                    )
                    return (
                        batch,
                        None,
                        build_context_batch(batch, plans, fixed, cache, text_cache),
                        0,
                    )
                drawn = sample_candidates(
                    batch,
                    train_cfg["candidates"],
                    generator,
                    index=candidate_index,
                    **{
                        key: value
                        for key, value in sampling.items()
                        if key != "warmup_epochs"
                    },
                )
                observations = (
                    identity_sampler.sample(
                        batch,
                        drawn.images,
                        derived_generator(seed, "identity", step_seed),
                    )
                    if identity_sampler is not None
                    else ()
                )
                amp_mining = (
                    id_cfg
                    if identity_sampler is not None
                    and epoch - 1 >= sampling["warmup_epochs"]
                    else None
                )
                visual = prepare_visual_batch(
                    batch,
                    drawn.images,
                    cache,
                    supervision=supervision,
                    identity_crops=observations,
                    identity_sampling=amp_mining,
                )
                return batch, drawn.images, visual, drawn.partial_id_count

            pending = list(enumerate(progress.batches))[progress.next_batch :]
            with OrderedPrefetch(
                pending, prepare, enabled=bool(train_cfg.get("prefetch_batches", 0))
            ) as prepared:
                for i, (batch, images, visual, partial_count) in enumerate(
                    tqdm(
                        prepared,
                        desc=f"epoch {epoch} {'context' if context else 'warm-up'}",
                        total=len(pending),
                        leave=False,
                    ),
                    start=progress.next_batch,
                ):
                    if visual is not None:
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
                            if context:
                                loss, counters = compute_context_loss(
                                    model,
                                    visual,
                                    cfg["loss"],
                                    device,
                                    train_cfg["context_batch_size"],
                                )
                            else:
                                inputs = build_batch(
                                    batch,
                                    images,
                                    cache,
                                    text_cache,
                                    device,
                                    visual_batch=visual,
                                )
                                loss, counters = compute_loss(
                                    model, inputs, cfg["loss"]
                                )
                        if not torch.isfinite(loss).item():
                            raise FloatingPointError("non-finite RCR training loss")
                        scaler.scale(loss).backward()
                        before = optimizer_steps
                        scaler.step(optimizer)
                        scaler.update()
                        counters["optimizer_steps"] = optimizer_steps - before
                        counters["amp_skipped_steps"] = int(optimizer_steps == before)
                        counters["candidate_partial_id"] = partial_count
                        for key, value in counters.items():
                            progress.totals[key] = progress.totals.get(
                                key, 0.0
                            ) + float(value)
                        progress.updates += 1
                        progress.global_step += 1
                        if (
                            run is not None
                            and progress.global_step
                            % cfg["wandb"].get("log_every_steps", 20)
                            == 0
                        ):
                            run.log(
                                {
                                    "step": progress.global_step,
                                    "train/loss": float(loss.detach()),
                                    "train/context_stage": int(context),
                                }
                            )
                    progress.next_batch = i + 1
                    if progress.next_batch == len(progress.batches):
                        progress.phase = "validation"
                    if (
                        control.stopping
                        or progress.phase == "validation"
                        or progress.next_batch % cfg["checkpointing"]["every_steps"]
                        == 0
                    ):
                        save_last("interrupted" if control.stopping else "running")
                    if control.stopping:
                        return output / "last.pt"
            if progress.updates == 0:
                raise ValueError("no supervised batches for this stage")
            log = {
                "epoch": epoch,
                "stage": "context" if context else "warmup",
                "learning_rate": lr,
                **{
                    f"train_{key}": value
                    if key.endswith(("_pairs", "_crops", "_id", "_steps"))
                    else value / progress.updates
                    for key, value in progress.totals.items()
                },
            }
            selection = None
            if context:
                settings = checkpoint_config()["retrieval"]
                progress.score_calibration.update(
                    _fit_context(
                        model,
                        current,
                        pools,
                        fixed,
                        eligible_text,
                        cache,
                        text_cache,
                        device,
                        cfg,
                        settings,
                    )
                )
                calibration = {**progress.score_calibration, "split": "train"}
                write_json(output / "context_scale.json", calibration)
                log.update(progress.score_calibration)
                if val and (epoch % evaluation["every_epochs"] == 0 or epoch == epochs):
                    effective = checkpoint_config()
                    if val_fixed is None:
                        val_fixed = prepare_shortlists(
                            val,
                            cache,
                            text_cache,
                            model,
                            device,
                            val_gallery,
                            effective["retrieval"],
                            description="VAL",
                        )
                    result = retrieve_rankings(
                        val,
                        cache,
                        text_cache,
                        model,
                        device,
                        gallery_ids=val_gallery,
                        description="VAL",
                        fixed=val_fixed,
                        **effective["retrieval"],
                    )
                    selection = calibrate_rankings(result, data, val, effective)
                    log.update(
                        {
                            f"val_{key}": selection.best[key]
                            for key in (
                                "full_map",
                                "macro_full_map",
                                "checkpoint_score",
                            )
                        }
                    )
                    log.update(
                        {
                            f"val_{key}": value
                            for key, value in validation_diagnostics(
                                val, data, cache, result, effective
                            ).items()
                        }
                    )
                    if (
                        progress.best["score"] is None
                        or selection.best["checkpoint_score"] > progress.best["score"]
                    ):
                        best = selection.best
                        progress.best = {
                            "epoch": epoch,
                            "full_map": best["full_map"],
                            "macro_full_map": best["macro_full_map"],
                            "score": best["checkpoint_score"],
                            **{key: best[key] for key in CALIBRATED_RETRIEVAL_KEYS},
                        }
                        checkpoint = _checkpoint(
                            epoch,
                            model,
                            effective,
                            cache,
                            text_cache,
                            signature,
                            progress,
                            context=True,
                            validation=best,
                        )
                        save_torch(checkpoint, output / "best.pt")
                        result["provenance"] = retrieval_metadata(
                            data,
                            effective,
                            result,
                            checkpoint,
                            checkpoint_sha256=sha256_file(output / "best.pt"),
                            device=device,
                            elapsed_seconds=sum(result["timings_seconds"].values()),
                        )
                        save_selection(output, selection, effective, epoch=epoch)
            progress.phase = "epoch_end"
            progress.history.append(log)
            save_last(
                "completed" if epoch == epochs else "running",
                validation=selection.best if selection else None,
            )
            restore_history(output, progress)
            performance.append(
                {
                    "epoch": epoch,
                    "stage": log["stage"],
                    "elapsed_seconds": perf_counter() - started,
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                    "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
                    if device.type == "cuda"
                    else None,
                }
            )
            write_json(output / "performance.json", performance)
            print(json.dumps(log, sort_keys=True), flush=True)
            if run is not None:
                run.log(log)
            if control.stopping:
                break
    return output / ("best.pt" if progress.best["epoch"] is not None else "last.pt")
