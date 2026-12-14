"""Build or reuse the frozen BPJDet, SigLIP 2 crop, scene and text caches."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rcr.common.data import load_rcr_inputs, split_image_ids, split_inputs
from rcr.common.detection import DetectionCache, build_detection_cache
from rcr.common.provenance import artifact_provenance, record_artifact
from rcr.common.runtime import resolve_device, seed_feature_extraction
from rcr.whoweave.coarse.conditions import query_prompts
from rcr.whoweave.features.crops import build_crop_cache
from rcr.whoweave.features.encoders import (
    CAPTION_TEXT_POLICY,
    build_pooled_text_cache,
    check_encoder_config,
)
from rcr.whoweave.features.image_features import _prepare_scene

if TYPE_CHECKING:
    from rcr.common.data import RCRData

CACHE_KEYS = (
    "detection_cache",
    "crop_cache",
    "image_feature_cache",
    "pooled_text_cache",
)
STAGES = ("all", "detections", "crops", "image-features", "text")


def cache_paths(cfg: dict) -> tuple[Path, ...]:
    """Keep every cache in its own directory, including through symlinks."""
    data = cfg["data"]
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


def cache_coverage(
    data: RCRData, detections: DetectionCache, splits: tuple[str, ...] | list[str]
) -> tuple[list[int], list[int]]:
    """Gallery images and reference images of the requested splits."""
    needed, references = set(), set()
    for split in splits:
        needed.update(detections.by_id[image] for image in split_image_ids(data, split))
        references.update(
            detections.by_id[row["query_image_id"]] for row in split_inputs(data, split)
        )
    return sorted(needed), sorted(references)


def split_prompts(
    data: RCRData, splits: tuple[str, ...] | list[str]
) -> tuple[list[dict], list[str]]:
    """Native prompts of public queries in the given splits."""
    samples = [row for split in splits for row in split_inputs(data, split)]
    texts = [text for row in samples for text in query_prompts(row)]
    return samples, texts


def build_feature_caches(cfg: dict, *, part: str = "all") -> None:
    """Build each cache independently; reuse compatible caches by provenance."""
    if part not in STAGES:
        raise ValueError(f"invalid cache part {part!r}")
    detection_root, crop_root, scene_root, native_root = cache_paths(cfg)
    if part != "detections":
        check_encoder_config(cfg)
    data_cfg = cfg["data"]
    from rcr.common.protocol import require_test_access, require_training

    splits = cfg["cache"]["splits"]
    if "test" in splits:
        require_test_access(cfg)
        from rcr.whoweave.features.test_inputs import InferenceConfig

        if not isinstance(cfg, InferenceConfig) or splits != ["test"]:
            raise PermissionError(
                "TEST public features require the separate extend-test-features stage"
            )
    else:
        require_training(cfg)
    data = load_rcr_inputs(
        data_cfg["final_dir"], data_cfg["image_root"], splits=splits, cfg=cfg
    )
    if cfg["runtime"]["shared_features_read_only"]:
        from rcr.whoweave.features.encoders import PooledTextCache
        from rcr.whoweave.features.store import GalleryCache, gallery_cache_options

        cache = GalleryCache(**gallery_cache_options(cfg))
        cache.detections.check_config(cfg["detector"])
        needed, references = cache_coverage(data, cache.detections, splits)
        cache.require(needed, references)
        cache.scene.require(
            __import__("torch").tensor(references, dtype=__import__("torch").long),
            roi=True,
        )
        _, texts = split_prompts(data, splits)
        prompts = PooledTextCache(native_root)
        if prompts.missing(texts):
            raise ValueError("read-only feature cache lacks public text")
        return
    covered_images = {g for split in splits for g in split_image_ids(data, split)}
    gallery = [i for i in data.gallery_ids if i in covered_images]
    device = resolve_device(cfg)
    if part in ("all", "detections"):
        seed_feature_extraction(cfg)
        build_detection_cache(
            gallery,
            [data.image_path(i) for i in gallery],
            detection_root,
            cfg["detector"],
            device=device,
        )
        record_artifact(
            detection_root / "index.pt",
            artifact_provenance(cfg, device, seeds={"features": 0}),
        )
        if part == "detections":
            return
    detections = DetectionCache(detection_root)
    if not set(gallery) <= set(detections.image_ids):
        raise ValueError("configured public split images are missing from detections")
    detections.check_config(cfg["detector"])
    splits = cfg["cache"]["splits"]
    needed, references = cache_coverage(data, detections, splits)
    if part in ("all", "crops"):
        seed_feature_extraction(cfg)
        build_crop_cache(cfg, data, detections, crop_root, needed, device=device)
    if part in ("all", "image-features"):
        seed_feature_extraction(cfg)
        _prepare_scene(cfg, data, scene_root, detections, needed, references)
    if part in ("all", "text"):
        seed_feature_extraction(cfg)
        samples, texts = split_prompts(data, splits)
        build_pooled_text_cache(
            texts,
            native_root,
            device,
            batch_size=cfg["cache"]["text_batch_size"],
        )

    provenance = artifact_provenance(cfg, device, seeds={"features": 0})
    for name, root in (
        ("crops", crop_root),
        ("image-features", scene_root),
        ("text", native_root),
    ):
        if part in ("all", name):
            metadata = {"caption_policy": CAPTION_TEXT_POLICY} if name == "text" else {}
            record_artifact(root / "index.pt", {**provenance, **metadata})


def prepare_encoders(cfg: dict) -> None:
    """Download the pinned SigLIP 2 towers and processors into the HF cache."""
    if cfg["runtime"]["shared_features_read_only"]:
        return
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
