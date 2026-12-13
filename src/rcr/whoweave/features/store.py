"""Join BPJDet detections, native crops and SigLIP 2 image evidence."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from rcr.common.detection import DetectionCache
from rcr.common.geometry import normalized_detection_geometry
from rcr.whoweave.features.crops import CropCache
from rcr.whoweave.features.image_features import ImageFeatureCache


def gallery_cache_options(cfg: dict) -> dict:
    """Resolve the detection, crop and scene paths from data config."""
    data = cfg["data"]
    return {
        "detection_root": data["detection_cache"],
        "crop_root": data["crop_cache"],
        "scene_root": data["image_feature_cache"],
    }


class GalleryCache:
    """Frozen per-detection crops, image globals and box geometry."""

    def __init__(
        self,
        *,
        detection_root: str | Path,
        crop_root: str | Path,
        scene_root: str | Path,
    ) -> None:
        self.detections = DetectionCache(detection_root)
        self.crops = CropCache(crop_root)
        self.crops.validate_detections(self.detections)
        self.scene = ImageFeatureCache(scene_root)
        self.scene.validate_detections(self.detections)
        if self.scene.encoder_metadata["image_encoder"] != self.crops.encoder:
            raise ValueError("crop and scene caches use different image encoders")
        self.image_ids = self.detections.image_ids
        self.by_id = self.detections.by_id
        self.offsets = self.detections.offsets
        self.counts = self.offsets.diff()
        self.head_valid = self.detections.head_valid
        self.detection_cache_id = self.detections.cache_id
        self.scene_cache_id = self.scene.cache_id
        self.encoder = self.crops.encoder
        self._positions = {}
        from rcr.common.io import sha256_file

        self.file_hashes = {
            name: sha256_file(Path(root) / "index.pt")
            for name, root in (
                ("detections", detection_root),
                ("crops", crop_root),
                ("images", scene_root),
            )
        }

    def signature(self) -> dict:
        """Content and policy identifiers of the frozen feature stores."""
        return {
            "files_sha256": self.file_hashes,
            "detection_cache_id": self.detection_cache_id,
            "detector": self.detections.detector,
            "crop": self.crops.signature,
            "scene_cache_id": self.scene_cache_id,
            "image_encoder": self.encoder,
        }

    def validate_gallery(self, image_ids: list[str]) -> None:
        """Require the exact cached gallery image order."""
        self.detections.validate_gallery([i for i in image_ids if i in self.by_id])

    def require(self, gallery: list, references: list[int]) -> None:
        """Gallery and reference images need crops and image globals."""
        gallery = torch.as_tensor(gallery, dtype=torch.long)
        references = torch.as_tensor(sorted(set(references)), dtype=torch.long)
        self.crops.require(gallery, "gallery images")
        self.scene.require(gallery, label="gallery images")
        if len(references):
            self.crops.require(references, "reference images")
            self.scene.require(references, label="reference images")

    def slots(self, images: Tensor) -> Tensor:
        """Concatenated detection slots of the given images, in gallery order."""
        return torch.cat(
            [torch.arange(*self.offsets[i : i + 2].tolist()) for i in images]
            or [torch.zeros(0, dtype=torch.long)]
        )

    def crop_vectors(self, slots: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Body/head vectors [N,768] and head-valid mask [N]."""
        return self.crops.body[slots], self.crops.head[slots], self.head_valid[slots]

    def global_features(self, images: Tensor) -> Tensor:
        """Native scene vectors [images, 768]."""
        return self.scene.load_global_features(images)

    def geometry(self, image: int) -> dict:
        """Detection boxes [N, 4] in native scene patch coordinates."""
        return self.detections.load_geometry(image)

    def positions(self, image: int) -> tuple[Tensor, Tensor]:
        """Whole-image normalized context geometry and rank columns."""
        if image not in self._positions:
            self._positions[image] = normalized_detection_geometry(self.geometry(image))
        return self._positions[image]
