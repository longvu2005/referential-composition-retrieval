"""Native SigLIP 2 body/head crop vectors in the shared BPJDet slot order."""

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from rcr.common.io import sha256_file
from rcr.common.runtime import numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.proposed.contracts import NATIVE_DIM

CROP_LAYOUT = "siglip2-person-crops-v1"
CROP_POLICY = {
    "version": "bpjdet-pixel-crops-v1",
    "source": "original RGB image (PIL convert)",
    "crop": "PIL crop on BPJDet body/head pixel boxes",
    "resize": "aspect-preserving BICUBIC letterbox to 256x256",
    "processor": "SigLIP 2 slow image processor with do_resize=False",
    "compute_dtype": "float32",
    "storage_dtype": "float16",
    "vector": "vision pooler_output",
    "absent_head": "zero vector",
}
# The verified pilot cache (crops.py pack/encode) uses this exact policy.
LEGACY_PILOT_KEYS = {
    "image_ids",
    "offsets",
    "head_valid",
    "body",
    "head",
    "encoder",
    "detection_cache_id",
    "source_manifest_sha256",
}


def _geometry_key(geometry):
    """Exact per-image detection signature: size, slot order, boxes and heads."""
    digest = hashlib.sha256(json.dumps(list(geometry["image_size"])).encode())
    for key in ("boxes_pixel", "head_boxes_pixel", "head_valid"):
        tensor = geometry[key].contiguous()
        digest.update(f"{key}{tensor.dtype}{tuple(tensor.shape)}".encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class CropCache:
    """Read a format-1 crop cache or the verified legacy pilot crop index."""

    def __init__(self, root):
        self.root = Path(root)
        path = self.root / "index.pt"
        if (self.root / ".building").exists():
            raise RuntimeError("crop cache incomplete; resume --cache-stage crops")
        if not path.is_file():
            raise FileNotFoundError(
                f"missing crop cache at {self.root}; run --cache-stage crops"
            )
        index = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
        if index.get("layout") == CROP_LAYOUT and index.get("format_version") == 1:
            self.cache_id = index["cache_id"]
            self.covered = index["covered"].bool()
            self.policy = index["preprocessing"]
            self.sources = index.get("sources", [])
        elif LEGACY_PILOT_KEYS <= index.keys() and "layout" not in index:
            # Pilot crops cover every image of their detection cache.
            self.cache_id = "pilot-" + sha256_file(path)
            self.covered = torch.ones(len(index["image_ids"]), dtype=torch.bool)
            self.policy = CROP_POLICY
            self.sources = [
                {
                    "kind": "legacy-pilot",
                    "index_sha256": self.cache_id.removeprefix("pilot-"),
                    "source_manifest_sha256": index["source_manifest_sha256"],
                }
            ]
        else:
            raise ValueError("unsupported crop cache layout; rebuild crops")
        self.encoder = index["encoder"]
        self.image_ids = index["image_ids"]
        self.offsets = index["offsets"]
        self.head_valid = index["head_valid"].bool()
        self.body, self.head = index["body"], index["head"]
        self.detection_cache_id = index["detection_cache_id"]
        count = int(self.offsets[-1])
        if (
            self.body.shape != (count, NATIVE_DIM)
            or self.head.shape != (count, NATIVE_DIM)
            or self.body.dtype != torch.float16
            or self.head.dtype != torch.float16
            or self.head_valid.shape != (count,)
            or self.covered.shape != (len(self.image_ids),)
            or self.policy != CROP_POLICY
        ):
            raise ValueError("crop cache tensors or preprocessing differ from contract")
        self.signature = {
            "cache_id": self.cache_id,
            "encoder": self.encoder,
            "preprocessing": self.policy,
            "detection_cache_id": self.detection_cache_id,
        }

    def validate_detections(self, detections):
        if (
            self.image_ids != detections.image_ids
            or self.detection_cache_id != detections.cache_id
            or not torch.equal(self.offsets, detections.offsets)
            or not torch.equal(self.head_valid, detections.head_valid)
        ):
            raise ValueError("crop cache differs from the shared detection slots")

    def require(self, indices, label="images"):
        missing = (~self.covered[indices]).nonzero().flatten()
        if len(missing):
            raise ValueError(
                f"crop cache does not cover {len(missing)} {label}; "
                "run build-cache --cache-stage crops"
            )


def _source_vectors(source, detections, needed, current_keys):
    """Copy crops of images with identical IDs and detection geometry."""
    cache = CropCache(source["index"])
    from rcr.common.detection import DetectionCache

    source_detections = DetectionCache(source["detections"])
    cache.validate_detections(source_detections)
    if cache.encoder != current_keys["encoder"] or cache.policy != CROP_POLICY:
        raise ValueError(f"crop source {source['index']} uses another encoder/policy")
    rows = {}
    for image in needed:
        j = source_detections.by_id.get(detections.image_ids[image])
        if j is None or not cache.covered[j]:
            continue
        if _geometry_key(source_detections.load_geometry(j)) != _geometry_key(
            detections.load_geometry(image)
        ):
            continue
        first, last = source_detections.offsets[j : j + 2].tolist()
        rows[image] = (cache.body[first:last], cache.head[first:last])
    record = {
        "kind": "reused",
        "index_sha256": sha256_file(Path(source["index"]) / "index.pt"),
        "cache_id": cache.cache_id,
        "detection_cache_id": source_detections.cache_id,
        "images": len(rows),
        "upstream": cache.sources,
    }
    return rows, record


@torch.inference_mode()
def _encode(images, data, detections, encoder, processor, device, batch_size):
    """Crop original pixels, letterbox and pool with the frozen vision tower."""
    result = {}
    pending, owners = [], []

    def flush():
        if not pending:
            return
        pixels = processor(pending, return_tensors="pt")["pixel_values"]
        _, pooled, grid = encoder(pixels.to(device))
        if grid != (16, 16) or pooled.shape != (len(pending), NATIVE_DIM):
            raise ValueError("expected SigLIP 2 Base/16-256 pooled crop vectors")
        values = pooled.float().cpu().half()
        for (image, view, slot), value in zip(owners, values, strict=True):
            result[image][view][slot] = value
        pending.clear()
        owners.clear()

    for image in tqdm(images, desc="SigLIP crops"):
        geometry = detections.load_geometry(image)
        count = len(geometry["boxes_pixel"])
        result[image] = (
            torch.zeros(count, NATIVE_DIM, dtype=torch.float16),
            torch.zeros(count, NATIVE_DIM, dtype=torch.float16),
        )
        with Image.open(data.image_path(detections.image_ids[image])) as opened:
            rgb = opened.convert("RGB")
        if rgb.size != geometry["image_size"]:
            raise ValueError(f"image size changed for {detections.image_ids[image]}")
        for view, boxes, mask in (
            (0, geometry["boxes_pixel"], torch.ones(count, dtype=torch.bool)),
            (1, geometry["head_boxes_pixel"], geometry["head_valid"]),
        ):
            for slot in mask.nonzero().flatten().tolist():
                pending.append(rgb.crop(tuple(boxes[slot].tolist())))
                owners.append((image, view, slot))
                if len(pending) == batch_size:
                    flush()
    flush()
    return result


def _load_encoder(image_cfg, device):
    """Frozen SigLIP 2 vision tower and the letterbox processor of the pilot."""
    from transformers import AutoImageProcessor, SiglipVisionModel

    from rcr.proposed.cache.scene import _LetterboxProcessor
    from rcr.proposed.nn.encoders import ImageEncoder

    processor = _LetterboxProcessor(
        AutoImageProcessor.from_pretrained(
            image_cfg["model"], revision=image_cfg["revision"], use_fast=False
        ),
        image_cfg["scene_size"],
    )
    backbone = SiglipVisionModel.from_pretrained(
        image_cfg["model"], revision=image_cfg["revision"]
    )
    return ImageEncoder(backbone).to(device).eval(), processor


def build_crop_cache(cfg, data, detections, root, needed, *, device):
    """Reuse compatible crops by provenance, then encode the remaining images."""
    root = Path(root)
    image_cfg = cfg["image_encoder"]
    keys = {"encoder": image_cfg}
    count = int(detections.offsets[-1])
    body = torch.zeros(count, NATIVE_DIM, dtype=torch.float16)
    head = torch.zeros_like(body)
    covered = torch.zeros(len(detections.image_ids), dtype=torch.bool)
    sources = []
    needed = sorted(set(needed))
    if (root / "index.pt").is_file():
        existing = CropCache(root)
        existing.validate_detections(detections)
        if existing.encoder != image_cfg:
            raise ValueError("existing crop cache encoder differs from config")
        if bool(existing.covered[needed].all()):
            print(f"Using existing crop cache: {root}", flush=True)
            return existing
        body.copy_(existing.body)
        head.copy_(existing.head)
        covered |= existing.covered
        sources.extend(existing.sources)
    for source in cfg.get("cache", {}).get("crop_sources", []) or []:
        pending = [i for i in needed if not covered[i]]
        rows, record = _source_vectors(source, detections, pending, keys)
        for image, (b, h) in rows.items():
            first, last = detections.offsets[image : image + 2].tolist()
            body[first:last], head[first:last] = b, h
            covered[image] = True
        sources.append(record)
        print(f"Reused {len(rows)} images from {source['index']}", flush=True)
    pending = [i for i in needed if not covered[i]]
    if pending:
        encoder, processor = _load_encoder(image_cfg, device)
        rows = _encode(
            pending,
            data,
            detections,
            encoder,
            processor,
            device,
            cfg.get("cache", {}).get("crop_batch_size", 48),
        )
        for image, (b, h) in rows.items():
            first, last = detections.offsets[image : image + 2].tolist()
            body[first:last], head[first:last] = b, h
            covered[image] = True
        sources.append(
            {
                "kind": "encoded",
                "images": len(rows),
                "runtime": numerical_runtime(device),
            }
        )
    if not torch.isfinite(body).all() or not torch.isfinite(head).all():
        raise ValueError("non-finite crop vectors")
    if torch.count_nonzero(head[~detections.head_valid]):
        raise ValueError("absent heads must keep zero vectors")
    root.mkdir(parents=True, exist_ok=True)
    content = {
        "image_ids": detections.image_ids,
        "offsets": detections.offsets,
        "head_valid": detections.head_valid,
        "covered": covered,
        "body": body,
        "head": head,
        "encoder": image_cfg,
        "preprocessing": CROP_POLICY,
        "detection_cache_id": detections.cache_id,
    }
    from rcr.proposed.contracts import tensor_digest

    save_torch(
        {
            "layout": CROP_LAYOUT,
            "format_version": 1,
            "cache_id": tensor_digest(content),
            **content,
            "sources": sources,
        },
        root / "index.pt",
    )
    return CropCache(root)
