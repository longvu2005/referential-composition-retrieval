"""Pool one person stream and one scene stream from the pinned SigLIP archive."""

import argparse
import io
import tarfile
from pathlib import Path

import torch

from rcr.common.data import load_rcr_inputs, split_image_ids, split_inputs
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file
from rcr.common.torch_io import save_torch
from rcr.evaluation.provenance import digest_json
from rcr.proposed.cache.scene import (
    PATCH_HW,
    ROI_HW,
    SCENE_DIM,
    SCENE_HW,
    SCENE_LAYOUT,
    scene_regions,
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--final", default="dataset/data/final")
    cli.add_argument("--detections", default="cache/detections")
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--archive-index", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--scene-rois", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    data = load_rcr_inputs(args.final)
    detections = DetectionCache(args.detections)
    detections.validate_gallery(data.gallery_ids)
    source = torch.load(str(args.archive_index), weights_only=True, mmap=True)
    if (source["format_version"] != 3 or source["image_ids"] != data.gallery_ids
            or tuple(source["patch_hw"]) != PATCH_HW):
        raise ValueError("unexpected canonical frozen scene archive")
    gallery = {detections.by_id[i] for split in ("train", "val")
               for i in split_image_ids(data, split)}
    references = {detections.by_id[q["query_image_id"]] for split in ("train", "val")
                  for q in split_inputs(data, split)}
    provenance = {
        "scene_archive_index_sha256": sha256_file(args.archive_index),
        "scene_archive_cache_id": source["cache_id"],
        "detection_cache_id": detections.cache_id,
        "roi_policy": "canonical scene_regions; mean over valid body ROI bins",
        "source_sha256": sha256_file(Path(__file__)),
    }
    cache_id = digest_json(provenance)[:32]
    global_features = source["global_features"]
    available = torch.zeros(len(data.gallery_ids), dtype=torch.bool)
    available[list(gallery)] = True
    roi_available = torch.zeros_like(available)
    roi_available[list(references)] = True
    body = torch.zeros(int(detections.offsets[-1]), SCENE_DIM, dtype=torch.float16)
    valid = torch.zeros(len(body), dtype=torch.bool)
    size = detections.image_sizes.repeat_interleave(detections.offsets.diff(), dim=0)
    coords = detections.boxes.float() / size.repeat(1, 2)
    seen = set()
    if args.scene_rois:
        (args.scene_rois / "features").mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive, mode="r:") as archive:
        for member in archive:
            path = Path(member.name)
            if path.parent.name != "features" or not member.isfile() or not path.stem.isdecimal():
                continue
            i = int(path.stem)
            if i not in gallery:
                continue
            raw = torch.load(io.BytesIO(archive.extractfile(member).read()), weights_only=True)
            if (raw["cache_id"] != source["cache_id"] or raw["image_id"] != data.gallery_ids[i]
                    or not torch.equal(raw["global"], global_features[i]) or i in seen):
                raise ValueError(f"scene archive disagrees with its index at {i}")
            pooled = scene_regions(raw["scene"], detections.load_geometry(i))
            start, end = detections.offsets[i : i + 2].tolist()
            mask = pooled["roi_mask"]
            body[start:end] = (pooled["roi"].sum(1) / mask.sum(1, keepdim=True).clamp_min(1)).half()
            valid[start:end] = mask.any(1)
            if args.scene_rois and i in references:
                for field in ("scene", "roi"):
                    pooled[field] = pooled[field].half()
                save_torch(
                    {"image_id": raw["image_id"], "cache_id": cache_id,
                     "global": raw["global"], **pooled},
                    args.scene_rois / "features" / f"{i}.pt",
                )
            seen.add(i)
            if len(seen) % 2000 == 0:
                print(f"{len(seen)}/{len(gallery)} images", flush=True)
    if seen != gallery:
        raise ValueError(f"missing {len(gallery - seen)} TRAIN/VAL images")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_torch({
        "cache_id": cache_id, "provenance": provenance, "image_ids": data.gallery_ids,
        "available": available, "offsets": detections.offsets, "scene": global_features,
        "person": body, "region_valid": valid, "coordinates": coords.half(),
    }, args.output)
    if args.scene_rois:
        save_torch({
            "layout": SCENE_LAYOUT, "format_version": 5, "cache_id": cache_id,
            "detection_cache_id": detections.cache_id, "image_ids": data.gallery_ids,
            "available": available, "roi_available": roi_available,
            "counts": detections.offsets.diff(), "scene_dim": SCENE_DIM,
            "global_dim": SCENE_DIM, "raw_patch_hw": PATCH_HW, "patch_hw": SCENE_HW,
            "roi_hw": ROI_HW, "image_encoder": source["image_encoder"],
            "storage_dtype": "float16", "global_features": global_features,
        }, args.scene_rois / "index.pt")
    print(f"{len(seen)} images, {int(valid.sum())} supported person regions, {cache_id}", flush=True)


if __name__ == "__main__":
    main()
