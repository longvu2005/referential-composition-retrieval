"""Build or reuse the frozen BPJDet, SigLIP 2 crop, scene and text caches."""

from pathlib import Path

from rcr.common.data import load_rcr_inputs, split_image_ids, split_inputs
from rcr.common.detection import DetectionCache, build_detection_cache
from rcr.common.runtime import resolve_device, seed_feature_extraction
from rcr.proposed.cache.crops import build_crop_cache
from rcr.proposed.cache.scene import _prepare_scene
from rcr.proposed.conditions import query_prompts, selectors
from rcr.proposed.nn.encoders import (
    check_encoder_config,
    prepare_native_text_cache,
    prepare_text_cache,
)

CACHE_KEYS = (
    "detection_cache",
    "crop_cache",
    "scene_cache",
    "text_cache",
    "native_text_cache",
)
STAGES = ("all", "detections", "crops", "scene", "text")


def cache_paths(cfg: dict) -> tuple[Path, ...]:
    """Keep every cache in its own directory, including through symlinks."""
    data = cfg["data"]
    obsolete = [
        key
        for key in ("fafa_image_cache", "fafa_query_cache", "dino_cache", "cache")
        if key in data
    ]
    if obsolete:
        raise ValueError(
            f"data.{obsolete[0]} belongs to the archived FAFA architecture; "
            f"configure {', '.join(CACHE_KEYS)}"
        )
    missing = [key for key in CACHE_KEYS if key not in data]
    if missing:
        raise ValueError(
            f"cache configuration requires data keys: {', '.join(missing)}"
        )
    paths = tuple(Path(data[key]) for key in CACHE_KEYS)
    resolved = [path.resolve() for path in paths]
    for i, first in enumerate(resolved):
        for second in resolved[i + 1 :]:
            if first == second or first in second.parents or second in first.parents:
                raise ValueError("detection, crop, scene and text caches must differ")
    return paths


def cache_coverage(cfg: dict, data, detections):
    """Gallery images of the configured splits, and their reference images."""
    splits = cfg.get("cache", {}).get("splits", ["train", "val", "test"])
    needed, references = set(), set()
    for split in splits:
        needed.update(detections.by_id[image] for image in split_image_ids(data, split))
        references.update(
            detections.by_id[row["query_image_id"]] for row in split_inputs(data, split)
        )
    return sorted(needed), sorted(references)


def split_prompts(data, splits):
    """Native prompts and selection texts of public queries in the given splits."""
    samples = [row for split in splits for row in split_inputs(data, split)]
    texts = [text for row in samples for text in query_prompts(row)]
    if "train" in splits:
        # Selector supervision also fits single-selector TRAIN queries.
        for row in split_inputs(data, "train"):
            parsed = selectors(row)
            if parsed is not None:
                texts.extend(prompt for prompts, _ in parsed for prompt in prompts)
    return samples, texts


def prepare_cache(cfg: dict, *, stage: str = "all") -> None:
    """Build each cache independently; reuse compatible caches by provenance."""
    if stage not in STAGES:
        raise ValueError(f"invalid cache stage {stage!r}")
    detection_root, crop_root, scene_root, text_root, native_root = cache_paths(cfg)
    if stage != "detections":
        check_encoder_config(cfg)
    data_cfg = cfg["data"]
    data = load_rcr_inputs(data_cfg["final_dir"], data_cfg["image_root"])
    device = resolve_device(cfg)
    if stage in ("all", "detections"):
        seed_feature_extraction(cfg)
        build_detection_cache(
            data.gallery_ids,
            [data.image_path(i) for i in data.gallery_ids],
            detection_root,
            cfg["detector"],
            device=device,
        )
        if stage == "detections":
            return
    detections = DetectionCache(detection_root)
    detections.validate_gallery(data.gallery_ids)
    detections.check_config(cfg["detector"], current=True)
    needed, references = cache_coverage(cfg, data, detections)
    if stage in ("all", "crops"):
        seed_feature_extraction(cfg)
        build_crop_cache(cfg, data, detections, crop_root, needed, device=device)
    if stage in ("all", "scene"):
        seed_feature_extraction(cfg)
        _prepare_scene(cfg, data, scene_root, detections, needed, references)
    if stage in ("all", "text"):
        seed_feature_extraction(cfg)
        splits = cfg.get("cache", {}).get("splits", ["train", "val", "test"])
        samples, texts = split_prompts(data, splits)
        prepare_text_cache(cfg, samples, text_root, device)
        prepare_native_text_cache(
            texts,
            native_root,
            device,
            batch_size=cfg.get("cache", {}).get("text_batch_size", 48),
        )


def prepare_encoders(cfg: dict) -> None:
    """Download the pinned SigLIP 2 towers and processors into the HF cache."""
    from transformers import (
        AutoImageProcessor,
        AutoTokenizer,
        SiglipTextModel,
        SiglipVisionModel,
    )

    check_encoder_config(cfg)
    image, text = cfg["image_encoder"], cfg["text_encoder"]
    AutoImageProcessor.from_pretrained(
        image["model"], revision=image["revision"], use_fast=False
    )
    SiglipVisionModel.from_pretrained(image["model"], revision=image["revision"])
    AutoTokenizer.from_pretrained(
        text["model"], revision=text["revision"], use_fast=True
    )
    SiglipTextModel.from_pretrained(text["model"], revision=text["revision"])
    print("Prepared BPJDet-S and pinned SigLIP 2 encoders", flush=True)
