"""Join BPJDet detections, native crops and SigLIP 2 image evidence."""

from collections import OrderedDict
from pathlib import Path
from threading import Lock

import torch

from rcr.common.detection import DetectionCache
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.cache.scene import SceneCache, SceneEvidence
from rcr.proposed.nn.selector import image_positions


def gallery_cache_options(cfg: dict) -> dict:
    data, cache = cfg["data"], cfg.get("cache", {})
    return {
        "detection_root": data["detection_cache"],
        "crop_root": data["crop_cache"],
        "scene_root": data["scene_cache"],
        "lru_mib": cache.get("lru_mib", 256),
        "mmap_shards": cache.get("mmap_shards", False),
    }


class GalleryCache:
    """Frozen per-detection crops, image globals and reference ROI evidence."""

    def __init__(
        self,
        *,
        detection_root: str | Path,
        crop_root: str | Path,
        scene_root: str | Path,
        lru_mib: int = 256,
        mmap_shards: bool = False,
    ) -> None:
        if type(lru_mib) is not int or lru_mib < 0:
            raise ValueError("cache.lru_mib must be a nonnegative integer")
        self.detections = DetectionCache(detection_root)
        self.crops = CropCache(crop_root)
        self.crops.validate_detections(self.detections)
        self.scene = SceneCache(scene_root, mmap_shards=mmap_shards)
        self.scene.validate_detections(self.detections)
        if self.scene.encoder_metadata["image_encoder"] != self.crops.encoder:
            raise ValueError("crop and scene caches use different image encoders")
        self.image_ids = self.detections.image_ids
        self.by_id = self.detections.by_id
        self.offsets = self.detections.offsets
        self.counts = self.offsets.diff()
        self.head_valid = self.detections.head_valid
        self.detection_cache_id = self.detections.cache_id
        self.crop_cache_id = self.crops.cache_id
        self.scene_cache_id = self.scene.cache_id
        self.encoder = self.crops.encoder
        self._limit = lru_mib * 1024**2
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = Lock()
        self._positions = {}

    def signature(self):
        return {
            "detection_cache_id": self.detection_cache_id,
            "detector": self.detections.detector,
            "crop": self.crops.signature,
            "scene_cache_id": self.scene_cache_id,
            "image_encoder": self.encoder,
        }

    def validate_gallery(self, image_ids):
        self.detections.validate_gallery(image_ids)

    def require(self, gallery, references):
        """Every gallery image needs crops/globals; references also need ROIs."""
        gallery = torch.as_tensor(gallery, dtype=torch.long)
        references = torch.as_tensor(sorted(set(references)), dtype=torch.long)
        self.crops.require(gallery, "gallery images")
        self.scene.require(gallery, label="gallery images")
        if len(references):
            self.crops.require(references, "reference images")
            self.scene.require(references, roi=True, label="reference images")

    def slots(self, images):
        """Concatenated detection slots of the given images, in gallery order."""
        return torch.cat(
            [torch.arange(*self.offsets[i : i + 2].tolist()) for i in images]
            or [torch.zeros(0, dtype=torch.long)]
        )

    def crop_views(self, slots):
        return self.crops.body[slots], self.crops.head[slots], self.head_valid[slots]

    def global_features(self, images):
        return self.scene.load_global_features(images)

    def geometry(self, image):
        return self.detections.load_geometry(image)

    def positions(self, image):
        """Whole-image normalized selector/context geometry and rank columns."""
        if image not in self._positions:
            self._positions[image] = image_positions(self.geometry(image))
        return self._positions[image]

    def load_evidence(self, indices) -> SceneEvidence:
        """Reference scene and ROI evidence for the frozen fallback grounding."""
        counts = self.counts[indices]
        width = int(counts.max()) if len(counts) else 0
        dtype, dim = self.scene.dtype, self.scene.scene_dim
        batch = len(indices)
        scene = torch.zeros(batch, 64, dim, dtype=dtype)
        scene_mask = torch.zeros(batch, 64, dtype=torch.bool)
        roi = torch.zeros(batch, width, 6, dim, dtype=dtype)
        roi_mask = torch.zeros(batch, width, 6, dtype=torch.bool)
        boxes = torch.zeros(batch, width, 4)
        heads = torch.zeros_like(boxes)
        head_valid = torch.zeros(batch, width, dtype=torch.bool)
        for position, index in enumerate(indices.tolist()):
            row = self._cached(index)
            count = int(counts[position])
            scene[position] = row["scene"]
            scene_mask[position] = row["scene_mask"]
            roi[position, :count] = row["roi"]
            roi_mask[position, :count] = row["roi_mask"]
            boxes[position, :count] = row["boxes"]
            heads[position, :count] = row["heads"]
            head_valid[position, :count] = row["head_valid"]
        return SceneEvidence(scene, scene_mask, roi, roi_mask, boxes, heads, head_valid)

    def _cached(self, index):
        with self._lock:
            if index in self._items:
                self._items.move_to_end(index)
                return self._items[index][0]
        item = self.scene._load_item(index)
        size = sum(value.nbytes for value in item.values())
        with self._lock:
            if self._limit and size <= self._limit:
                while self._items and self._bytes + size > self._limit:
                    _, (_, removed) = self._items.popitem(last=False)
                    self._bytes -= removed
                self._items[index] = item, size
                self._bytes += size
        return item
