"""Fit identity correspondence on TRAIN; select by VAL recall, base mAP, epoch."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor

from rcr.common.config import (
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
from rcr.common.io import write_json
from rcr.common.protocol import pipeline_seed
from rcr.common.provenance import (
    artifact_provenance,
    config_digest,
    record_artifact,
    source_digest,
)
from rcr.common.runtime import numerical_runtime, resolve_device, seed_everything
from rcr.common.torch_io import save_torch
from rcr.common.tracking import Tracker
from rcr.whoweave.coarse.contracts import (
    contracts_record,
    scoring_values,
)
from rcr.whoweave.coarse.identity import (
    identity_training_pools,
    train_identity_projections,
)
from rcr.whoweave.coarse.membership import (
    ReferenceMembershipPredictions,
    load_reference_membership,
)
from rcr.whoweave.coarse.model import build_checkpoint
from rcr.whoweave.coarse.ranking import retrieval_settings
from rcr.whoweave.coarse.selection import ensure_selection, validate_candidate
from rcr.whoweave.coarse.supervision import TrainIdentityLabels, identity_codes
from rcr.whoweave.coarse.training_run import (
    TrainingInterrupted,
    TrainingRun,
    require_new_run,
    training_lock,
)
from rcr.whoweave.features.build import cache_coverage, cache_paths, split_prompts
from rcr.whoweave.features.encoders import (
    PooledTextCache,
    check_encoder_config,
    image_encoder_record,
)
from rcr.whoweave.features.store import GalleryCache, gallery_cache_options


def _training_config(cfg):
    cfg = deepcopy(cfg)
    check_encoder_config(cfg)
    validate_training_schedule(cfg)
    cfg["coarse"].update(
        {k: v for k, v in training_operation_settings(cfg).items() if k != "wandb"}
    )
    cfg["wandb"] = training_operation_settings(cfg)["wandb"]
    cfg["coarse"]["retrieve"] = retrieval_settings(cfg["coarse"]["retrieve"])
    name = "best.pt" if cfg["coarse"]["validation"]["enabled"] else "last.pt"
    cfg["coarse"]["checkpoint"] = str(Path(cfg["coarse"]["output_dir"]) / name)
    cfg["split"] = "val"
    for key in list(cfg):
        if key.startswith("selected_"):
            del cfg[key]
    return cfg


def train_slot_labels(
    cache: GalleryCache,
    labels: TrainIdentityLabels,
    codes: dict[str, int],
    train_images: list,
) -> Tensor:
    """TRAIN identity codes per packed detection slot [N], -1 if unaligned."""
    values = torch.full((int(cache.offsets[-1]),), -1, dtype=torch.long)
    for image in train_images:
        first, last = cache.offsets[image : image + 2].tolist()
        values[first:last] = torch.tensor(
            [codes.get(identity, 0) if identity else -1 for identity in labels(image)],
            dtype=torch.long,
        )
    return values


def train(cfg: dict, *, resume: bool = False) -> Path:
    """Fit identity projections on TRAIN and publish the VAL-selected checkpoint."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    cfg = _training_config(cfg)
    output = Path(cfg["coarse"]["output_dir"])
    if resume == "auto" and not (output / "last.pt").exists():
        resume = False
    with training_lock(output):
        if not resume:
            require_new_run(output)
        try:
            return _train(cfg, output, resume)
        except TrainingInterrupted:
            return output / "last.pt"


def _train(cfg, output, resume):
    from rcr.common.protocol import require_training

    require_training(cfg)
    cache_paths(cfg)
    seed = pipeline_seed(cfg)
    seed_everything(seed, deterministic=cfg["runtime"]["deterministic"])
    device = resolve_device(cfg)
    data_cfg = cfg["data"]
    data = load_rcr_data(data_cfg["final_dir"], data_cfg["image_root"])
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    cache.detections.check_config(cfg["detector"])
    if cache.encoder != image_encoder_record(cfg):
        raise ValueError("crop/scene cache image encoder differs from config")
    prompts = PooledTextCache(data_cfg["pooled_text_cache"])
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    train_samples = split_samples(data, "train")
    train_images = [cache.by_id[image] for image in split_image_ids(data, "train")]
    if not train_samples or len(train_images) < 2:
        raise ValueError("training needs TRAIN queries and at least two gallery images")
    val_samples = []
    splits = ["train"]
    if cfg["coarse"]["validation"]["enabled"]:
        val_samples = split_samples(data, "val")
        if not val_samples:
            raise ValueError("validation requires a nonempty VAL split")
        splits.append("val")
    gallery, references = cache_coverage(data, cache.detections, splits)
    cache.require(gallery, references)
    samples, texts = split_prompts(data, splits)
    load_reference_membership(samples, cache, memberships)
    if missing := prompts.missing(texts):
        raise ValueError(
            f"{len(missing)} native prompts missing; run build-features --part text"
        )

    labels = TrainIdentityLabels(
        data,
        cache.detections,
        settings=cfg["supervision"],
        cache_file=cfg["supervision"]["cache_path"],
    )
    signature = {
        "source": source_digest(),
        "train_split_sha256": split_fingerprint(data, "train"),
        "val_split_sha256": split_fingerprint(data, "val") if val_samples else None,
        "cache": cache.signature(),
        "native_text": prompts.signature,
        "membership_sha256": memberships.sha256,
        "train": cfg["coarse"]["train"],
        "supervision": labels.key,
        "runtime": numerical_runtime(device),
        "scoring": scoring_values(cfg["coarse"]["scoring"]),
        "retrieval": cfg["coarse"]["retrieve"],
        "evaluation": cfg["coarse"]["validation"],
    }

    run = TrainingRun(cfg, output, signature, device, resume=resume)
    if run.finished_checkpoint is not None:
        run.restore_logs()
        with Tracker(cfg, output, "coarse") as tracker:
            tracker.check_resume(run.progress.get("tracking"))
            run.tracker = tracker
            if ensure_selection(run, data, cache, prompts, memberships, val_samples):
                run.save(reason="completed", checkpoint=run.finished_checkpoint)
            if run.progress["best"] is not None:
                run.track_best(run.progress["best"])
        return Path(cfg["coarse"]["checkpoint"])

    save_config(output / "config.yaml", cfg)
    write_json(output / "runtime.json", {**signature["runtime"], "seed": seed})
    write_json(
        output / "provenance.json",
        artifact_provenance(
            cfg, device, seeds={"coarse": seed}, membership_sha256=memberships.sha256
        ),
    )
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
        run.tracker.provenance(
            {
                **signature,
                "artifact": json.loads((output / "provenance.json").read_text()),
            }
        )
        run.check_interrupt()
        return _fit_stages(
            run,
            data,
            cache,
            prompts,
            memberships,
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
    memberships,
    labels,
    train_samples,
    train_images,
    val_samples,
    signature,
):
    cfg, device = run.cfg, run.device
    settings = cfg["coarse"]["train"]
    seed = pipeline_seed(cfg)
    codes = identity_codes(data)

    def candidate(epoch, weights):
        common = {
            "seed": seed,
            "encoder": {"image": cfg["image_encoder"], "text": cfg["text_encoder"]},
            "detector": cfg["detector"],
            "contracts": contracts_record(),
            "identity_projections": weights,
            "scoring": signature["scoring"],
        }
        checkpoint = build_checkpoint(
            **common,
            training={
                "mode": "trained",
                "initialization": "random",
                "epoch": epoch,
                "train_split_sha256": signature["train_split_sha256"],
                "cache": signature["cache"],
                "native_text": prompts.signature,
                "membership_sha256": memberships.sha256,
                "train_images": len(train_images),
                "train_queries": len(train_samples),
            },
            provenance={
                "source_sha256": signature["source"],
                "config_digest": config_digest(cfg),
                "upstream_sha256": {
                    "train_split": signature["train_split_sha256"],
                    "membership": memberships.sha256,
                    "feature_caches": signature["cache"],
                    "native_text": prompts.signature,
                },
                "runtime": signature["runtime"],
                "membership_sha256": memberships.sha256,
            },
        )
        path = run.output / f"epoch-{epoch}.pt"
        checkpoint["resume_state"] = deepcopy(run.progress["fit"])
        save_torch(checkpoint, path)
        metrics = (
            validate_candidate(
                run,
                checkpoint,
                data,
                cache,
                prompts,
                memberships,
                val_samples,
                epoch=epoch,
            )
            if val_samples
            else {}
        )
        return metrics

    def fit_identity_stage():
        slot_labels = train_slot_labels(cache, labels, codes, train_images)
        tables = identity_training_pools(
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
            validate=candidate,
        )
        labels.save()
        return {"weights": weights, "report": report}

    identity = run.stage("identity", signature, fit_identity_stage)
    print("Identity representation", identity["report"], flush=True)
    ensure_selection(run, data, cache, prompts, memberships, val_samples)
    checkpoint = run.progress["best"]["checkpoint"]
    run.save(reason="completed", checkpoint=checkpoint)
    provenance = artifact_provenance(
        cfg, device, seeds={"pipeline": seed}, membership_sha256=memberships.sha256
    )
    for path in (
        run.output / "best.pt",
        run.output / "last.pt",
        run.output / "selected.yaml",
        run.output / "validation.json",
        run.output / "selection.json",
        *sorted(run.output.glob("epoch-*.pt")),
    ):
        if path.is_file():
            record_artifact(path, provenance)
    if run.tracker is not None:
        run.track_best(run.progress["best"])
        run.tracker.provenance(provenance)
    return Path(cfg["coarse"]["checkpoint"])
