"""Rebuild crops and scene evidence of a few pilot images from original pixels."""

import argparse
import json
from pathlib import Path

import torch

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.runtime import configure_determinism
from rcr.proposed.cache import crops
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.cache.scene import PATCH_HW, SceneCache, scene_regions


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "final",
        "images",
        "detections",
        "pilot_crops",
        "pilot_scene",
        "output",
    ):
        cli.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    cli.add_argument("--image-ids", nargs="+", required=True)
    args = cli.parse_args()
    configure_determinism(True)
    data = load_rcr_data(args.final, args.images)
    detections = DetectionCache(args.detections)
    needed = [detections.by_id[image] for image in args.image_ids]
    cfg = {
        "image_encoder": {
            "model": "google/siglip2-base-patch16-256",
            "revision": "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab",
            "scene_size": [256, 256],
        },
        "cache": {"crop_batch_size": 48, "scene_batch_size": 16},
        "runtime": {"device": "cuda", "deterministic": True},
    }
    device = torch.device("cuda")
    encoder, processor = crops._load_encoder(cfg["image_encoder"], device)
    rows = crops._encode(needed, data, detections, encoder, processor, device, 48)
    pilot = CropCache(args.pilot_crops)
    slots = torch.cat(
        [torch.arange(*detections.offsets[i : i + 2].tolist()) for i in needed]
    )
    body = torch.cat([rows[i][0] for i in needed])
    head = torch.cat([rows[i][1] for i in needed])
    valid = detections.head_valid[slots]
    report = {
        "images": args.image_ids,
        "detections": len(slots),
        "valid_heads": int(valid.sum()),
        "body_bitwise_equal": bool(torch.equal(body, pilot.body[slots])),
        "head_bitwise_equal": bool(torch.equal(head, pilot.head[slots])),
        "body_max_abs": float((body.float() - pilot.body[slots].float()).abs().max()),
        "head_max_abs": float((head.float() - pilot.head[slots].float()).abs().max()),
        "body_min_cosine": float(
            torch.nn.functional.cosine_similarity(
                body.float(), pilot.body[slots].float()
            ).min()
        ),
    }
    # Scene globals and reference ROIs with the production scene processor.
    from PIL import Image

    images = []
    for image in needed:
        with Image.open(data.image_path(detections.image_ids[image])) as source:
            images.append(source.convert("RGB"))
    pixels = processor(images, return_tensors="pt")["pixel_values"].to(device)
    with torch.inference_mode():
        patches, pooled, grid = encoder(pixels)
    assert grid == PATCH_HW
    reference = SceneCache(args.pilot_scene)
    theirs = reference.load_global_features(torch.tensor(needed)).float()
    ours = pooled.float().cpu()
    report["scene_global_min_cosine_vs_converted_pilot"] = float(
        torch.nn.functional.cosine_similarity(ours, theirs).min()
    )
    report["scene_global_max_abs_vs_converted_pilot"] = float(
        (ours - theirs).abs().max()
    )
    roi_cos = []
    for image, patch in zip(needed, patches.float().cpu(), strict=True):
        ours_roi = scene_regions(patch, detections.load_geometry(image))["roi"]
        theirs_roi = reference._load_item(image)["roi"].float()
        mask = reference._load_item(image)["roi_mask"]
        roi_cos.append(
            torch.nn.functional.cosine_similarity(
                ours_roi[mask], theirs_roi[mask], dim=-1
            ).min()
        )
    report["roi_min_cosine_vs_converted_pilot"] = float(torch.stack(roi_cos).min())
    print(json.dumps(report, indent=1))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "crop-pixels.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
