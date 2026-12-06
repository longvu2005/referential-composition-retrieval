"""Retrieve from the shared cache using a trained RCR checkpoint."""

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
from rcr.proposed.cache.build import (
    cache_paths,
    check_cache_config,
    check_query_text_config,
)
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.contracts import (
    OWNERSHIP_BACKGROUND_LOGIT,
    selected_retrieval_values,
    validate_checkpoint_contract,
)
from rcr.proposed.nn.encoders import QueryTextCache, check_encoder_config
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.ranking import retrieval_settings, retrieve_rankings


def retrieve(cfg, *, max_queries=None):
    started = perf_counter()
    configure_determinism(cfg["runtime"].get("deterministic", True))
    device = resolve_device(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cache_paths(cfg)
    check_encoder_config(cfg)
    path = Path(cfg["checkpoint"])
    with path.open("rb") as handle:
        checkpoint_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
    validate_checkpoint_contract(checkpoint)
    saved = checkpoint["config"]
    model_cfg = saved["model"]
    trained = selected_retrieval_values(saved["retrieval"])
    settings = retrieval_settings({**cfg["retrieval"], **trained})
    data_cfg = cfg["data"]
    data = load_rcr_data(data_cfg["final_dir"], data_cfg["image_root"])
    split = cfg["split"]
    if split == "test" or "selected_checkpoint_sha256" in cfg:
        if (
            cfg.get("selected_checkpoint_sha256") != checkpoint_sha256
            or cfg.get("selected_validation_sha256") != split_fingerprint(data, "val")
            or cfg.get("selected_retrieval") != trained
            or selected_retrieval_values(cfg["retrieval"]) != trained
            or cfg.get("selected_ownership_background_logit")
            != OWNERSHIP_BACKGROUND_LOGIT
            or cfg["model"] != model_cfg
        ):
            raise ValueError(
                "test retrieval requires the unchanged validation-selected "
                "checkpoint and scoring settings"
            )
    if cfg["image_encoder"] != saved["image_encoder"]:
        raise ValueError("SigLIP configuration differs from training")
    samples = split_inputs(data, split)
    if max_queries is not None:
        samples = samples[:max_queries]
    cache = GalleryCache(**gallery_cache_options(cfg))
    check_cache_config(cache, cfg, current_detections=True)
    cache.validate_gallery(data.gallery_ids)
    cache.validate_samples(samples)
    check_query_text_config(cache, cfg)
    text_cache = QueryTextCache(
        data_cfg["text_cache"], lru_mib=cfg.get("cache", {}).get("text_lru_mib", 256)
    )
    text_cache.validate_samples(samples)
    for field in (
        "cache_id",
        "scene_cache_id",
        "detection_cache_id",
        "global_dim",
        "encoder_metadata",
    ):
        if checkpoint.get(field) != getattr(cache, field):
            raise ValueError(f"retrieval {field} differs from training")
    if (
        checkpoint["native_cache"] != cache.native.metadata
        or checkpoint["text_cache"] != text_cache.signature
        or checkpoint["input_dim"] != cache.scene_dim
        or checkpoint["person_input_dim"] != cache.person_dim
        or checkpoint["text_input_dim"] != text_cache.dim
    ):
        raise ValueError("retrieval feature contract differs from training")
    model = RCRModel.from_config(
        model_cfg,
        input_dim=cache.scene_dim,
        person_input_dim=cache.person_dim,
        text_input_dim=text_cache.dim,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    if not checkpoint["context_trained"]:
        settings = {**settings, "context_weight": 0.0}
    output = retrieve_rankings(
        samples,
        cache,
        text_cache,
        model,
        device,
        gallery_ids=split_image_ids(data, split),
        description=split,
        compute_context=checkpoint["context_trained"],
        **settings,
    )
    metadata = retrieval_metadata(
        data,
        {**cfg, "model": model_cfg, "retrieval": settings},
        output,
        checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        device=device,
        elapsed_seconds=perf_counter() - started,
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
