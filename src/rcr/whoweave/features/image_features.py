"""Encode image globals and reference ROI tokens into detection-aligned scene
caches."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torch.nn import Module
from tqdm import tqdm

from rcr.common.geometry import boxes_to_letterbox, letterbox_geometry
from rcr.common.runtime import numerical_runtime, resolve_device
from rcr.common.torch_io import save_torch
from rcr.whoweave.features.encoders import FrozenImageEncoder, image_encoder_record

if TYPE_CHECKING:
    from rcr.common.detection import DetectionCache

SCENE_LAYOUT = "siglip2-roi-scene-v1"
PATCH_HW = (16, 16)
SCENE_HW = (8, 8)
ROI_HW = (2, 3)
SCENE_DIM = 768


def scene_regions(patches: Tensor, geometry: dict) -> dict[str, Tensor]:
    """RoIAlign the original patches and pool the scene with valid-area weights."""
    from torchvision.ops import roi_align

    scene_size = (256, 256)
    width, height = geometry["image_size"]
    boxes = boxes_to_letterbox(geometry["boxes_pixel"], (width, height), scene_size)
    heads = boxes_to_letterbox(
        geometry["head_boxes_pixel"], (width, height), scene_size
    )
    person_valid = (boxes[:, 2:] > boxes[:, :2]).all(-1)
    head_valid = geometry["head_valid"] & (heads[:, 2:] > heads[:, :2]).all(-1)
    head_valid &= person_valid
    (rw, rh), (left, top) = letterbox_geometry((width, height), scene_size)
    hp, wp = PATCH_HW
    # Work in patch coordinates. Boundary patches contribute only their
    # overlap with the resized image. Use the same weights for RoIAlign.
    x = torch.arange(wp, device=patches.device, dtype=torch.float32)
    y = torch.arange(hp, device=patches.device, dtype=torch.float32)
    sx, sy = wp / scene_size[0], hp / scene_size[1]
    wx = ((x + 1).clamp(max=(left + rw) * sx) - x.clamp(min=left * sx)).clamp_min(0)
    wy = ((y + 1).clamp(max=(top + rh) * sy) - y.clamp(min=top * sy)).clamp_min(0)
    weights = wy[:, None] * wx[None, :]
    grid = patches.float().T.reshape(-1, hp, wp)
    weighted = torch.cat((grid.masked_fill(weights == 0, 0) * weights, weights[None]))
    roi = grid.new_zeros((len(boxes), ROI_HW[0] * ROI_HW[1], grid.shape[0]))
    roi_mask = torch.zeros_like(roi[..., 0], dtype=torch.bool)
    if person_valid.any():
        # Cache extraction uses CPU RoIAlign to keep deterministic CUDA runs.
        coords = boxes[person_valid].to(patches.device)
        coords = coords * coords.new_tensor([wp, hp, wp, hp])
        regions = (
            roi_align(weighted[None], [coords], ROI_HW, sampling_ratio=2, aligned=True)
            .flatten(2)
            .transpose(1, 2)
        )
        mask = regions[..., -1] > 0
        roi[person_valid] = (
            regions[..., :-1] / regions[..., -1:].clamp_min(1e-8)
        ).masked_fill(~mask[..., None], 0)
        roi_mask[person_valid] = mask
    pooled = F.avg_pool2d(weighted, kernel_size=2).flatten(1).T
    scene_mask = pooled[:, -1] > 0
    scene = (pooled[:, :-1] / pooled[:, -1:].clamp_min(1e-8)).masked_fill(
        ~scene_mask[:, None], 0
    )
    return {
        "scene": scene.contiguous(),
        "scene_mask": scene_mask,
        "roi": roi,
        "roi_mask": roi_mask,
        "boxes": boxes.masked_fill(~person_valid[:, None], 0),
        "heads": heads.masked_fill(~head_valid[:, None], 0),
        "head_valid": head_valid,
    }


class ImageFeatureCache:
    """Versioned frozen SigLIP regions, pooled patches and native image globals."""

    def __init__(self, root):
        self.root = Path(root)
        if (self.root / ".building").exists():
            raise RuntimeError("scene cache incomplete; resume --part image-features")
        if not (self.root / "index.pt").is_file():
            raise FileNotFoundError(
                f"missing scene cache at {self.root}; run --part image-features"
            )
        index = torch.load(
            str(self.root / "index.pt"),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if (
            index.get("layout") != SCENE_LAYOUT
            or index.get("format_version") != 5
            or tuple(index.get("raw_patch_hw", ())) != PATCH_HW
            or tuple(index.get("patch_hw", ())) != SCENE_HW
            or tuple(index.get("roi_hw", ())) != ROI_HW
            or index.get("scene_dim") != SCENE_DIM
            or index.get("global_dim") != SCENE_DIM
        ):
            raise ValueError(
                "scene cache layout differs; rebuild scene and ROI features"
            )
        self.image_ids = index["image_ids"]
        self.cache_id = index["cache_id"]
        self.detection_cache_id = index["detection_cache_id"]
        self.counts = index["counts"]
        self.scene_dim = self.global_dim = SCENE_DIM
        self.encoder_metadata = {"image_encoder": index["image_encoder"]}
        self._global_features = index["global_features"]
        self.dtype = getattr(torch, index["storage_dtype"])
        everything = torch.ones(len(self.image_ids), dtype=torch.bool)
        self.available = index["available"].bool()
        self.roi_available = index["roi_available"].bool()
        if self.available.shape != everything.shape or not bool(
            (self.available | ~self.roi_available).all()
        ):
            raise ValueError("scene ROI coverage must be a subset of global coverage")
        if self._global_features.shape != (len(self.image_ids), self.global_dim) or len(
            self.counts
        ) != len(self.image_ids):
            raise ValueError("scene cache is missing image globals or detection counts")

    def validate_gallery(self, image_ids: list[str]) -> None:
        """Require the exact cached gallery image order."""
        if self.image_ids != image_ids:
            raise ValueError("scene gallery IDs/order differ from finalized data")

    def validate_detections(self, detections: DetectionCache) -> None:
        """Require the same detection IDs, slot order and geometry contract."""
        self.validate_gallery(detections.image_ids)
        if self.detection_cache_id != detections.cache_id or not torch.equal(
            self.counts, detections.mask.sum(1)
        ):
            raise ValueError("SigLIP regions differ from the shared detection slots")

    def load_global_features(self, indices: Tensor) -> Tensor:
        """Read native image vectors [images, 768]."""
        return self._global_features[indices]

    def require(
        self, indices: Tensor, *, roi: bool = False, label: str = "images"
    ) -> None:
        """Refuse requested images missing cached vectors or required ROI coverage."""
        coverage = self.roi_available if roi else self.available
        missing = int((~coverage[indices]).sum())
        if missing:
            kind = "scene ROIs" if roi else "image globals"
            raise ValueError(
                f"scene cache lacks {kind} for {missing} {label}; "
                "run build-features --part image-features"
            )


@torch.inference_mode()
def build_image_feature_cache(
    image_ids: list[str],
    image_paths: list[str | Path],
    root: str | Path,
    image_encoder: Module,
    scene_processor: Callable,
    device: str | torch.device,
    image_storage_dtype: str,
    image_config: dict,
    *,
    detections: DetectionCache,
    batch_size: int = 16,
    needed: list,
    roi: list[int],
) -> None:
    """Encode covered images and reference ROIs, resuming completed image shards."""
    if image_storage_dtype not in ("float32", "float16"):
        raise ValueError("image_storage_dtype must be float32 or float16")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("cache.image_batch_size must be positive")
    dtype = getattr(torch, image_storage_dtype)
    detections.validate_gallery(image_ids)
    root = Path(root)
    features = root / "features"
    features.mkdir(parents=True, exist_ok=True)
    needed = sorted(set(needed))
    roi = set(roi)
    if not roi <= set(needed):
        raise ValueError("scene ROI images must be covered images")
    signature = {
        "needed": needed,
        "roi": sorted(roi),
        "image_ids": image_ids,
        "image_paths": [str(Path(path).resolve()) for path in image_paths],
        "image_encoder": image_config,
        "detection_cache_id": detections.cache_id,
        "storage_dtype": image_storage_dtype,
        "layout": SCENE_LAYOUT,
        "batch_size": batch_size,
        "runtime": numerical_runtime(device),
    }
    manifest_path = root / ".build.pt"
    if manifest_path.is_file():
        manifest = torch.load(manifest_path, map_location="cpu", weights_only=True)
        if manifest["signature"] != signature:
            raise ValueError("unfinished scene settings differ; use a new directory")
    else:
        manifest = {"signature": signature, "cache_id": uuid4().hex}
        save_torch(manifest, manifest_path)
    cache_id = manifest["cache_id"]
    (root / ".building").write_text(cache_id, encoding="utf-8")
    image_encoder.eval()
    globals_ = [None] * len(image_ids)
    for start in tqdm(range(0, len(needed), batch_size), desc="SigLIP scene/ROI"):
        work, images = [], []
        for i in needed[start : start + batch_size]:
            shard = features / f"{i}.pt"
            if shard.is_file():
                row = torch.load(
                    str(shard), weights_only=True, map_location="cpu", mmap=True
                )
                if (
                    row.get("cache_id") == cache_id
                    and row.get("image_id") == image_ids[i]
                ):
                    globals_[i] = row["global"].clone()
                    continue
            work.append(i)
            with Image.open(image_paths[i]) as source:
                image = source.convert("RGB")
            if image.size != detections.load_geometry(i)["image_size"]:
                raise ValueError(f"image size changed for {image_ids[i]}")
            images.append(image)
        if not work:
            continue
        pixels = scene_processor(images=images, return_tensors="pt")["pixel_values"]
        patches, global_embeddings, hw = image_encoder(pixels.to(device))
        if hw != PATCH_HW or patches.shape[-1] != SCENE_DIM:
            raise ValueError("expected SigLIP 2 Base/16-256 patch features")
        patches, global_embeddings = (
            patches.float().cpu(),
            global_embeddings.float().cpu(),
        )
        for i, patch, global_embedding in zip(
            work, patches, global_embeddings, strict=True
        ):
            row = {}
            if i in roi:
                row = scene_regions(patch, detections.load_geometry(i))
                for key in ("roi", "scene"):
                    row[key] = row[key].to(dtype)
            globals_[i] = global_embedding.clone()
            save_torch(
                {
                    "cache_id": cache_id,
                    "image_id": image_ids[i],
                    "global": globals_[i],
                    **row,
                },
                features / f"{i}.pt",
            )
    if not needed:
        raise ValueError("scene gallery is empty")
    available = torch.zeros(len(image_ids), dtype=torch.bool)
    available[needed] = True
    roi_available = torch.zeros_like(available)
    roi_available[sorted(roi)] = True
    globals_ = [
        torch.zeros(SCENE_DIM) if value is None else value for value in globals_
    ]
    save_torch(
        {
            "layout": SCENE_LAYOUT,
            "format_version": 5,
            "available": available,
            "roi_available": roi_available,
            "cache_id": cache_id,
            "detection_cache_id": detections.cache_id,
            "counts": detections.mask.sum(1),
            "image_ids": image_ids,
            "scene_dim": SCENE_DIM,
            "global_dim": SCENE_DIM,
            "raw_patch_hw": PATCH_HW,
            "patch_hw": SCENE_HW,
            "roi_hw": ROI_HW,
            "image_encoder": image_config,
            "storage_dtype": image_storage_dtype,
            "global_features": torch.stack(globals_),
        },
        root / "index.pt",
    )
    (root / ".building").unlink()
    manifest_path.unlink()


class _LetterboxProcessor:
    def __init__(self, processor, size):
        self.processor = processor
        self.size = (int(size[1]), int(size[0]))

    def __call__(self, images, return_tensors):
        rows = []
        for image in images:
            size, offset = letterbox_geometry(image.size, self.size)
            canvas = Image.new("RGB", self.size)
            canvas.paste(image.resize(size, Image.Resampling.BICUBIC), offset)
            rows.append(canvas)
        return self.processor(
            images=rows, do_resize=False, return_tensors=return_tensors
        )


def _prepare_scene(cfg, data, root, detections, needed, roi):
    image_cfg = image_encoder_record(cfg)
    if (root / "index.pt").is_file() and not (root / ".building").exists():
        cache = ImageFeatureCache(root)
        cache.validate_detections(detections)
        if cache.encoder_metadata["image_encoder"] != image_cfg:
            raise ValueError("cache image encoder/preprocessing differs from config")
        cache.require(needed)
        cache.require(roi, roi=True, label="reference images")
        print(f"Using existing scene cache: {root}", flush=True)
        return

    from transformers import AutoImageProcessor, SiglipVisionModel

    device = resolve_device(cfg)
    processor = AutoImageProcessor.from_pretrained(
        image_cfg["model"], revision=image_cfg["revision"], use_fast=False
    )
    backbone = SiglipVisionModel.from_pretrained(
        image_cfg["model"], revision=image_cfg["revision"]
    )
    cache_cfg = cfg["cache"]
    build_image_feature_cache(
        detections.image_ids,
        [data.image_path(i) for i in detections.image_ids],
        root,
        FrozenImageEncoder(backbone).to(device),
        _LetterboxProcessor(processor, image_cfg["scene_size"]),
        device,
        cache_cfg["image_storage_dtype"],
        image_cfg,
        detections=detections,
        batch_size=cache_cfg["image_batch_size"],
        needed=needed,
        roi=roi,
    )
