"""Join independent frozen features in the shared BPJDet detection order."""

from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from threading import Lock

import torch
from torch import Tensor

from rcr.common.detection import DetectionCache
from rcr.common.geometry import boxes_to_scene
from rcr.proposed.cache.native import NativeFAFACache
from rcr.proposed.cache.scene import SceneCache, SceneEvidence


def gallery_cache_options(cfg: dict) -> dict:
    data, cache = cfg["data"], cfg.get("cache", {})
    return {
        "root": data["fafa_image_cache"],
        "scene_root": data["scene_cache"],
        "detection_root": data["detection_cache"],
        "query_root": data["fafa_query_cache"],
        "lru_mib": cache.get("lru_mib", 0),
        "native_lru_mib": cache.get("native_lru_mib", 0),
        "mmap_shards": cache.get("mmap_shards", False),
    }


class GalleryCache:
    """Packed FAFA identities, native FDA tokens and separate SigLIP evidence."""

    def __init__(
        self,
        root: str | Path,
        *,
        detection_root: str | Path,
        scene_root: str | Path | None = None,
        query_root: str | Path | None = None,
        lru_mib: int = 0,
        native_lru_mib: int = 0,
        mmap_shards: bool = False,
    ) -> None:
        for name, value in (("lru_mib", lru_mib), ("native_lru_mib", native_lru_mib)):
            if type(value) is not int or value < 0:
                raise ValueError(f"cache.{name} must be a nonnegative integer")
        self._limits = (lru_mib * 1024**2, native_lru_mib * 1024**2)
        self._items = (OrderedDict(), OrderedDict())
        self._bytes = [0, 0]
        self._lock = Lock()
        self.mmap_shards = mmap_shards
        self.root = Path(root)
        if (self.root / ".building").exists():
            raise RuntimeError("FAFA image cache is incomplete; resume build-cache")
        index = torch.load(
            str(self.root / "index.pt"),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if index.get("layout") != "fafa" or index.get("format_version") != 8:
            raise ValueError("expected separated FAFA body/head image cache format 8")
        self.format_version = index["format_version"]
        self.image_ids = index["image_ids"]
        self.by_id = {image_id: i for i, image_id in enumerate(self.image_ids)}
        self.cache_id = index["cache_id"]
        self.detections = DetectionCache(detection_root)
        self.detections.validate_gallery(self.image_ids)
        self.detection_cache_id = self.detections.cache_id
        self.mask = index["mask"].bool()
        if (
            self.detection_cache_id != index["detection_cache_id"]
            or not torch.equal(self.mask, self.detections.mask)
            or index["detector"] != self.detections.detector
            or not self.detections.body_head
        ):
            raise ValueError("FAFA image cache differs from its shared detection slots")
        self.body_head = True
        person = index["person_encoder"]
        self.persons = index["persons"]
        self.person_dim = self.persons.shape[-1]
        self.person_offsets = index["person_offsets"]
        if (
            self.persons.ndim != 2
            or self.person_dim != 2 * person["hidden_dim"] + 1
            or self.person_offsets.dtype != torch.int64
            or self.person_offsets.shape != (len(self.image_ids) + 1,)
            or self.person_offsets[0] != 0
            or self.person_offsets[-1] != len(self.persons)
            or not torch.equal(self.person_offsets.diff(), self.mask.sum(1))
            or not torch.equal(self.persons[:, -1].bool(), self.detections.head_valid)
        ):
            raise ValueError(
                "FAFA body/head features differ from detection offsets or masks"
            )
        self._scene_cache = (
            SceneCache(scene_root, mmap_shards=mmap_shards)
            if scene_root is not None
            else None
        )
        if self._scene_cache is not None:
            self._scene_cache.validate_detections(self.detections)
        scene = self._scene_cache
        self.scene_cache_id = scene.cache_id if scene else None
        self.scene_dim = scene.scene_dim if scene else None
        self.global_dim = scene.global_dim if scene else None
        self.patch_hw = scene.patch_hw if scene else None
        self.encoder_metadata = {
            "image_encoder": scene.encoder_metadata["image_encoder"] if scene else None,
            "detector": self.detections.detector,
            "person_encoder": person,
        }
        self.feature_signature = {
            "detection_cache_id": self.detection_cache_id,
            "detector": self.detections.detector,
            **{
                key: person[key]
                for key in ("spec", "checkpoint_sha256", "encoder_precision")
            },
        }
        if index["signature"] != self.feature_signature:
            raise ValueError("FAFA image signature differs from encoder metadata")
        self.native = NativeFAFACache(index["native"], self, query_root)

    def native_queries(self, samples, max_people: int) -> Tensor:
        return self.native.load_queries(samples, max_people)

    def validate_samples(self, samples) -> None:
        self.native.validate_samples(samples)

    def native_targets(self, indices: Tensor, max_people: int) -> Tensor:
        return self.native.load_targets(indices, max_people)

    def validate_gallery(self, image_ids) -> None:
        if self.image_ids != image_ids:
            raise ValueError("cache gallery IDs/order differ from finalized data")

    def person_row(self, index: int) -> Tensor:
        start, stop = self.person_offsets[index : index + 2].tolist()
        return self.persons[start:stop]

    def load_packed_persons(self, indices: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mask = self.mask[indices]
        width = int(mask.sum(1).max()) if len(mask) else 0
        mask = mask[:, :width]
        rows, slots = mask.nonzero(as_tuple=True)
        positions = rows * width + slots
        source = self.person_offsets[indices[rows]] + slots
        return self.persons[source], positions, mask

    def load_persons(self, indices: Tensor) -> tuple[Tensor, Tensor]:
        values, positions, mask = self.load_packed_persons(indices)
        padded = values.new_zeros(mask.numel(), self.person_dim)
        return padded.index_copy_(0, positions, values).unflatten(0, mask.shape), mask

    def load_person_geometry(self, indices: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        persons, mask = self.load_persons(indices)
        boxes = torch.zeros(*mask.shape, 4)
        for row, index in enumerate(indices.tolist()):
            geometry = self.load_geometry(index)
            coords = boxes_to_scene(
                geometry["boxes_pixel"], geometry["image_size"], (256, 256)
            )
            boxes[row, : len(coords)] = coords
        return persons, boxes, mask

    def load_geometry(self, index: int) -> dict:
        return self.detections.load_geometry(index)

    def load_global_features(self, indices: Tensor) -> Tensor:
        return self._scene_cache.load_global_features(indices)

    def load_evidence(
        self, indices: Tensor, *, slots: Tensor | None = None
    ) -> SceneEvidence:
        """Read each image once and gather supplied assignment slots."""
        if self._scene_cache is None:
            raise ValueError("loading SigLIP evidence requires data.scene_cache")
        counts = self.mask[indices].sum(1)
        if slots is None:
            width = int(counts.max()) if len(counts) else 0
            slots = torch.arange(width)[None].expand(len(indices), -1)
            slots = slots.masked_fill(slots >= counts[:, None], -1)
        if slots.device.type != "cpu" or slots.shape[0] != len(indices):
            raise ValueError(
                "scene ROI gather needs CPU indices matching the image rows"
            )
        if (slots >= counts[:, None]).any() or (slots < -1).any():
            raise ValueError("scene ROI assignment is outside the detection slots")
        batch, width = slots.shape
        dtype, dim = self._scene_cache.dtype, self.scene_dim
        scene = torch.zeros(batch, 64, dim, dtype=dtype)
        scene_mask = torch.zeros(batch, 64, dtype=torch.bool)
        roi = torch.zeros(batch, width, 6, dim, dtype=dtype)
        roi_mask = torch.zeros(batch, width, 6, dtype=torch.bool)
        boxes = torch.zeros(batch, width, 4)
        heads = torch.zeros_like(boxes)
        head_valid = torch.zeros(batch, width, dtype=torch.bool)
        repeated = {}
        for position, index in enumerate(indices.tolist()):
            repeated.setdefault(index, []).append(position)
        for index, positions in repeated.items():
            row = self._cached(
                index, lambda index=index: self._scene_cache._load_item(index)
            )
            for position in positions:
                scene[position] = row["scene"]
                scene_mask[position] = row["scene_mask"]
                valid = slots[position] >= 0
                selected = slots[position, valid]
                roi[position, valid] = row["roi"][selected]
                roi_mask[position, valid] = row["roi_mask"][selected]
                boxes[position, valid] = row["boxes"][selected]
                heads[position, valid] = row["heads"][selected]
                head_valid[position, valid] = row["head_valid"][selected]
        return SceneEvidence(scene, scene_mask, roi, roi_mask, boxes, heads, head_valid)

    def _cached(self, key, load: Callable):
        native = int(isinstance(key, tuple))
        items, limit = self._items[native], self._limits[native]
        with self._lock:
            if key in items:
                items.move_to_end(key)
                return items[key][0]
        item = load()
        if not limit:
            return item
        values = (item,) if isinstance(item, Tensor) else item.values()
        storages = {
            value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
            for value in values
        }
        size = sum(storages.values())
        with self._lock:
            if key in items:
                items.move_to_end(key)
                return items[key][0]
            if size <= limit:
                while items and self._bytes[native] + size > limit:
                    _, (_, removed) = items.popitem(last=False)
                    self._bytes[native] -= removed
                items[key] = item, size
                self._bytes[native] += size
        return item
