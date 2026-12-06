"""Retrieve one split from frozen caches with a validated D + A4 checkpoint."""

import hashlib
from pathlib import Path
from time import perf_counter

import torch

from rcr.common.data import (
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_inputs,
)
from rcr.common.io import output_directory, save_results
from rcr.common.runtime import configure_determinism, resolve_device
from rcr.evaluation.provenance import retrieval_metadata
from rcr.proposed.cache.build import cache_paths
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.contracts import SELECTED_RETRIEVAL_KEYS
from rcr.proposed.nn.encoders import (
    NativeTextCache,
    QueryTextCache,
    check_encoder_config,
)
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.ranking import retrieval_settings, retrieve_rankings


def load_checkpoint(path):
    path = Path(path)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
    return checkpoint, digest


def check_checkpoint_inputs(checkpoint, cfg, cache, text_cache, prompts):
    """Reject a checkpoint whose encoders, detector or feature contracts differ."""
    from rcr.proposed.train import contracts_record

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


def retrieve(cfg, *, max_queries=None):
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
    selected = {key: model.recipe[key] for key in SELECTED_RETRIEVAL_KEYS}
    if split == "test" or "selected_checkpoint_sha256" in cfg:
        if (
            cfg.get("selected_checkpoint_sha256") != checkpoint_sha256
            or cfg.get("selected_validation_sha256") != split_fingerprint(data, "val")
            or cfg.get("selected_retrieval") != selected
        ):
            raise ValueError(
                "test retrieval requires the unchanged validation-selected "
                "checkpoint, recipe and validation fingerprint"
            )
    samples = split_inputs(data, split)
    if max_queries is not None:
        samples = samples[:max_queries]
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    cache.detections.check_config(cfg["detector"], current=True)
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
