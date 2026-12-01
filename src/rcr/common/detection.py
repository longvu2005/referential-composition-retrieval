"""Shared, immutable pixel boxes; no scene encoder, text, or training labels."""

import fcntl
import gc
import hashlib
import json
import pickle
from pathlib import Path
from uuid import uuid4

import torch
from PIL import Image
from tqdm import tqdm

from rcr.common import bpjdet
from rcr.common.runtime import numerical_runtime
from rcr.common.torch_io import remove_shards, save_torch

DETECTION_LAYOUT = "person-detections-v1"
LEGACY_HEAD_LAYOUT = "bpjdet-body-head-v2"
HEAD_LAYOUT = "bpjdet-body-head-v3"
_HEAD_LAYOUTS = (LEGACY_HEAD_LAYOUT, HEAD_LAYOUT)


def _validate_boxes(boxes):
    if (
        not isinstance(boxes, torch.Tensor)
        or boxes.dtype != torch.float32
        or boxes.ndim != 2
        or boxes.shape[1] != 4
        or not torch.isfinite(boxes).all()
        or (boxes[:, 2:] <= boxes[:, :2]).any()
    ):
        raise ValueError("invalid detection pixel boxes; crop order must be preserved")


def _cache_id(index):
    """Content identity survives path relocation and identical re-extraction."""
    digest = hashlib.sha256(
        json.dumps(
            {key: index[key] for key in ("layout", "image_ids", "detector", "prompt")},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    keys = ["image_sizes", "offsets", "boxes_pixel"]
    if index["layout"] in _HEAD_LAYOUTS:
        keys.extend(("head_boxes_pixel", "head_valid"))
        digest.update(json.dumps(index["source"], sort_keys=True).encode())
    for key in keys:
        value = index[key].contiguous()
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _source():
    return {"commit": bpjdet.REVISION, "weights_sha256": bpjdet.SHA256}


def _validate_heads(boxes, heads, valid):
    if (
        not isinstance(heads, torch.Tensor)
        or heads.shape != boxes.shape
        or heads.dtype != torch.float32
        or not isinstance(valid, torch.Tensor)
        or valid.shape != (len(boxes),)
        or valid.dtype != torch.bool
        or heads[~valid].ne(0).any()
    ):
        raise ValueError("invalid detection head boxes/mask")
    _validate_boxes(heads[valid])


class DetectionCache:
    """Packed CPU index for person features, supervision and diagnostics."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if (self.root / ".building").exists():
            raise RuntimeError(
                "detection cache incomplete; resume --cache-stage detections"
            )
        if not (self.root / "index.pt").is_file():
            raise FileNotFoundError(
                f"missing detection cache at {self.root}; "
                "run --cache-stage detections first"
            )
        index = torch.load(
            str(self.root / "index.pt"),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        self.layout = index.get("layout")
        if (
            self.layout not in (DETECTION_LAYOUT, *_HEAD_LAYOUTS)
            or index.get("prompt") != "person"
        ):
            raise ValueError("unsupported detection cache layout; rebuild detections")
        self.image_ids = index["image_ids"]
        self.by_id = {name: i for i, name in enumerate(self.image_ids)}
        self.detector = index["detector"]
        self.encoder_metadata = {"detector": self.detector}
        self.image_sizes = index["image_sizes"]
        self.offsets = index["offsets"]
        self.boxes = index["boxes_pixel"]
        self.body_head = self.layout in _HEAD_LAYOUTS
        self.head_boxes = index.get("head_boxes_pixel")
        self.head_valid = index.get("head_valid")
        if self.body_head:
            if index.get("source") != _source():
                raise ValueError("unexpected BPJDet source or weights")
            _validate_heads(self.boxes, self.head_boxes, self.head_valid)
        self.cache_id = index["cache_id"]
        count = len(self.image_ids)
        if (
            len(self.by_id) != count
            or self.image_sizes.dtype != torch.int64
            or self.image_sizes.shape != (count, 2)
            or (self.image_sizes <= 0).any()
            or self.offsets.dtype != torch.int64
            or self.offsets.shape != (count + 1,)
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.boxes)
            or (self.offsets.diff() < 0).any()
        ):
            raise ValueError("invalid detection image sizes/offsets")
        if self.cache_id != _cache_id(index):
            raise ValueError("detection cache content differs from its cache_id")
        counts = self.offsets.diff()
        self.mask = (
            torch.arange(int(counts.max()) if count else 0)[None] < counts[:, None]
        )
        # Preserve out-of-frame boxes: cropping handles padding and scene
        # conversion clips coordinates.
        _validate_boxes(self.boxes)

    def validate_gallery(self, image_ids):
        if self.image_ids != image_ids:
            raise ValueError("detection gallery IDs/order differ from finalized data")

    def check_config(self, detector, *, current=False):
        if current and self.layout == LEGACY_HEAD_LAYOUT:
            raise ValueError(
                "BPJDet cache uses the previous body–head association. Use a new "
                "data.detection_cache directory and build its FAFA caches."
            )
        if self.detector != detector:
            raise ValueError(
                "detection cache detector provenance differs from configuration"
            )

    def load_geometry(self, index):
        start, stop = self.offsets[index : index + 2].tolist()
        return {
            **(
                {
                    "head_boxes_pixel": self.head_boxes[start:stop],
                    "head_valid": self.head_valid[start:stop],
                }
                if self.body_head
                else {}
            ),
            "boxes_pixel": self.boxes[start:stop],
            "image_size": tuple(self.image_sizes[index].tolist()),
        }


def build_detection_cache(
    image_ids,
    image_paths,
    root,
    detector_config,
    *,
    model=None,
    device="cpu",
):
    """Resume per-image shards, then publish only validated boxes and image sizes."""
    root = Path(root)
    index, building = root / "index.pt", root / ".building"
    if not index.is_file() or building.exists():
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".detection.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not index.is_file() or building.exists():
                return _build(
                    image_ids, image_paths, root, detector_config, model, device
                )
    cache = DetectionCache(root)
    cache.validate_gallery(image_ids)
    cache.check_config(detector_config, current=True)
    print(f"Using existing detection cache: {root}", flush=True)


def _build(image_ids, image_paths, root, detector_config, model, device):
    signature = {
        "image_ids": image_ids,
        "image_paths": [str(Path(p).resolve()) for p in image_paths],
        "detector": detector_config,
        "prompt": "person",
        "runtime": numerical_runtime(device),
    }
    bpjdet.validate_config(detector_config)
    signature.update(layout=HEAD_LAYOUT, source=_source())
    manifest_path = root / ".build.pt"
    if manifest_path.is_file():
        manifest = torch.load(manifest_path, map_location="cpu", weights_only=True)
        if manifest["signature"] != signature:
            raise ValueError(
                "unfinished detection settings differ; use a new directory"
            )
    else:
        manifest = {"signature": signature, "build_id": uuid4().hex}
        save_torch(manifest, manifest_path)
    (root / ".building").write_text(manifest["build_id"], encoding="utf-8")
    shards = root / "features"
    shards.mkdir(exist_ok=True)
    if model is None:
        model = bpjdet.load_model(device)
    model.eval()
    rows, head_rows, head_masks, sizes = [], [], [], []
    for i, (image_id, path) in enumerate(
        tqdm(
            zip(image_ids, image_paths, strict=True),
            total=len(image_ids),
            desc="person detections",
        )
    ):
        shard = shards / f"{i}.pt"
        saved = None
        if shard.is_file():
            try:
                saved = torch.load(shard, map_location="cpu", weights_only=True)
            except (OSError, EOFError, RuntimeError, pickle.UnpicklingError):
                pass
        if (
            saved is not None
            and saved.get("build_id") == manifest["build_id"]
            and saved.get("image_id") == image_id
        ):
            boxes, size = saved["boxes_pixel"], saved["image_size"]
            heads, valid = saved["head_boxes_pixel"], saved["head_valid"]
        else:
            with Image.open(path) as source:
                size = source.size
                boxes, heads, valid = bpjdet.detect_persons(
                    model, source.convert("RGB"), device, detector_config
                )
            _validate_boxes(boxes)
            _validate_heads(boxes, heads, valid)
            save_torch(
                {
                    "build_id": manifest["build_id"],
                    "image_id": image_id,
                    "boxes_pixel": boxes,
                    "head_boxes_pixel": heads,
                    "head_valid": valid,
                    "image_size": size,
                },
                shard,
            )
        _validate_boxes(boxes)
        _validate_heads(boxes, heads, valid)
        head_rows.append(heads)
        head_masks.append(valid)
        rows.append(boxes)
        sizes.append(size)
    if not rows:
        raise ValueError("detection gallery is empty")
    counts = torch.tensor([len(row) for row in rows], dtype=torch.int64)
    index = {
        "layout": HEAD_LAYOUT,
        "source": _source(),
        "head_boxes_pixel": torch.cat(head_rows),
        "head_valid": torch.cat(head_masks),
        "image_ids": image_ids,
        "detector": detector_config,
        "prompt": "person",
        "image_sizes": torch.tensor(sizes, dtype=torch.int64),
        "offsets": torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0))),
        "boxes_pixel": torch.cat(rows),
    }
    index["cache_id"] = _cache_id(index)
    save_torch(index, root / "index.pt")
    (root / ".building").unlink()
    manifest_path.unlink()
    remove_shards(shards)
    del model
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
