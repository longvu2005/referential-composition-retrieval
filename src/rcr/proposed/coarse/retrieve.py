"""Rank split galleries with frozen coarse checkpoints and optionally evaluate the
results."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch

from rcr.common.config import save_config
from rcr.common.data import (
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_inputs,
)
from rcr.common.io import output_directory, save_results, write_summary
from rcr.common.runtime import configure_determinism, resolve_device
from rcr.evaluation.provenance import retrieval_metadata
from rcr.proposed.coarse.contracts import RECIPE_KEYS
from rcr.proposed.coarse.model import RCRModel
from rcr.proposed.coarse.ranking import retrieval_settings, retrieve_rankings
from rcr.proposed.features.build import cache_paths
from rcr.proposed.features.encoders import (
    NativeTextCache,
    QueryTextCache,
    check_encoder_config,
)
from rcr.proposed.features.store import GalleryCache, gallery_cache_options


def load_checkpoint(path):
    path = Path(path)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
    return checkpoint, digest


def check_checkpoint_inputs(checkpoint, cfg, cache, text_cache, prompts):
    """Reject a checkpoint whose encoders, detector or feature contracts differ."""
    from rcr.proposed.coarse.contracts import contracts_record

    if checkpoint["encoder"] != {
        "image": cfg["image_encoder"],
        "text": cfg["text_encoder"],
    }:
        raise ValueError("checkpoint SigLIP 2 encoders differ from the configuration")
    if (
        checkpoint["detector"] != cfg["detector"]
        or cfg["detector"] != cache.detections.detector
    ):
        raise ValueError("checkpoint detector provenance differs from the caches")
    if checkpoint["contracts"] != contracts_record():
        raise ValueError("checkpoint feature contracts differ from this source")
    if cache.encoder != cfg["image_encoder"]:
        raise ValueError("crop/scene image encoder differs from the checkpoint")
    if text_cache.signature["policy"] != checkpoint["contracts"]["token_text_policy"]:
        raise ValueError("token text policy differs from the checkpoint")
    if prompts.signature["policy"] != checkpoint["contracts"]["native_text_policy"]:
        raise ValueError("native text policy differs from the checkpoint")


def check_validation_selection(cfg, checkpoint_sha256, recipe, data):
    """Bind TEST retrieval and evidence to the same VAL-selected checkpoint."""
    if (
        cfg.get("selected_checkpoint_sha256") != checkpoint_sha256
        or cfg.get("selected_validation_sha256") != split_fingerprint(data, "val")
        or cfg.get("selected_retrieval") != {key: recipe[key] for key in RECIPE_KEYS}
    ):
        raise ValueError(
            "test retrieval requires the unchanged validation-selected "
            "checkpoint, recipe and validation fingerprint"
        )


def retrieve(cfg):
    started = perf_counter()
    configure_determinism(cfg["runtime"].get("deterministic", True))
    device = resolve_device(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cache_paths(cfg)
    check_encoder_config(cfg)
    checkpoint, checkpoint_sha256 = load_checkpoint(cfg["checkpoint"])
    model = RCRModel.from_checkpoint(checkpoint, device)
    data_cfg = cfg["data"]
    data = load_rcr_data(data_cfg["final_dir"], data_cfg["image_root"])
    split = cfg["split"]
    if split == "test" or "selected_checkpoint_sha256" in cfg:
        check_validation_selection(cfg, checkpoint_sha256, model.recipe, data)
    samples = split_inputs(data, split)
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    cache.detections.check_config(cfg["detector"])
    text_cache = QueryTextCache(
        data_cfg["text_cache"], lru_mib=cfg.get("cache", {}).get("text_lru_mib", 256)
    )
    text_cache.validate_samples(samples)
    prompts = NativeTextCache(data_cfg["native_text_cache"])
    check_checkpoint_inputs(checkpoint, cfg, cache, text_cache, prompts)
    settings = retrieval_settings(cfg.get("retrieval", {}))
    output = retrieve_rankings(
        samples,
        cache,
        model,
        prompts,
        text_cache,
        device,
        gallery_ids=split_image_ids(data, split),
        description=split,
        settings=settings,
    )
    metadata = retrieval_metadata(
        data,
        cfg,
        output,
        checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        device=device,
        elapsed_seconds=perf_counter() - started,
        caches={
            **cache.signature(),
            "token_text": text_cache.signature,
            "native_text": prompts.signature,
        },
    )
    if device.type == "cuda":
        metadata.update(
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    output["provenance"] = metadata
    directory = output_directory(cfg)
    save_results(directory, output, metadata)
    print(f"Saved {directory}/rankings.pt", flush=True)
    return output


def run_experiment(cfg, entrypoint):
    root = Path(cfg["output"]["dir"])
    path = root / "run_config.yaml"
    save_config(path, cfg)

    def stage(command, *options):
        print(f"Running {command}", flush=True)
        subprocess.run(
            [sys.executable, str(entrypoint), command, "--config", str(path), *options],
            check=True,
        )

    stage("retrieve")
    stage("evaluate")
    directory = output_directory(cfg)
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    rows = [
        {
            "method": "proposed",
            "split": cfg["split"],
            "checkpoint": cfg["checkpoint"],
            **metrics["overall"],
        }
    ]
    write_summary(root, rows)
    return rows
