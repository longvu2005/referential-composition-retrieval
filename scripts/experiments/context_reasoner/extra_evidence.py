"""Stream only missing canonical TRAIN crops to the locked frozen vision tower."""

import argparse
import io
import json
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.geometry import letterbox_geometry
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism, numerical_runtime
from rcr.proposed.cache.scene import _LetterboxProcessor
from rcr.proposed.nn.encoders import SIGLIP_MODEL, SIGLIP_REVISION, ImageEncoder
from rcr.proposed.nn.reasoning import pair_visual
from rcr.proposed.nn.selector import image_positions
from scripts.experiments.context_reasoner.evidence import apply_pool
from scripts.experiments.context_reasoner.pack_scores import read_pair
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_reasoner.scorer import FEATURES, Evidence


def pack(args):
    data = load_rcr_data(args.canonical)
    detector = DetectionCache(args.detections)
    detector.validate_gallery(data.gallery_ids)
    authorization = set(data.splits["train"])
    audit = json.loads(args.supervision.read_text())
    if audit["detection_cache_id"] != detector.cache_id:
        raise ValueError("canonical slot provenance differs")
    rows = [r for r in audit["examples"] if not r["pilot_cached_target"]]
    selections = defaultdict(set)
    for row in rows:
        if row["sample_id"] not in authorization:
            raise ValueError("only canonical TRAIN may contribute supervised crops")
        selections[row["target"]].update(row["canonical_slots"])

    def render(item):
        image, slots = item
        path = data.image_path(image)
        geometry = detector.load_geometry(detector.by_id[image])
        fields = {}
        with Image.open(path) as opened:
            full = opened.convert("RGB")
            if full.size != geometry["image_size"]:
                raise ValueError(f"image and boxes differ for {image}")
            patches = {"scene": full}
            for slot in sorted(slots):
                patches[f"body-{slot}"] = full.crop(
                    tuple(geometry["boxes_pixel"][slot].tolist())
                )
                if geometry["head_valid"][slot]:
                    patches[f"head-{slot}"] = full.crop(
                        tuple(geometry["head_boxes_pixel"][slot].tolist())
                    )
            for name, crop in patches.items():
                if max(crop.size) > 256:
                    shape, _ = letterbox_geometry(crop.size, (256, 256))
                    crop = crop.resize(shape, Image.Resampling.BICUBIC)
                buffer = io.BytesIO()
                crop.save(
                    buffer,
                    format="WEBP",
                    lossless=True,
                    quality=50,
                    method=2,
                    exact=True,
                )
                fields[f"{image}/{name}.webp"] = buffer.getvalue()
        return image, sha256_file(path), fields

    source_digests = {}
    with (
        ThreadPoolExecutor(max_workers=6) as pool,
        tarfile.open(args.bundle, mode="w", format=tarfile.USTAR_FORMAT) as archive,
    ):
        for image, digest, entries in pool.map(render, sorted(selections.items())):
            source_digests[image] = digest
            for name, payload in entries.items():
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
    write_json(
        args.manifest,
        {
            "annotation_sha256": sha256_file(args.supervision),
            "bundle_sha256": sha256_file(args.bundle),
            "examples": len(rows),
            "images": source_digests,
            "detections": detector.cache_id,
            "transport": "RGB lossless WebP, original pixel crop before resize",
        },
    )


@torch.inference_mode()
def encode(args):
    from transformers import AutoImageProcessor, SiglipVisionModel

    configure_determinism()
    device = torch.device("cuda")
    tower = SiglipVisionModel.from_pretrained(
        SIGLIP_MODEL,
        revision=SIGLIP_REVISION,
        local_files_only=True,
    )
    vision = ImageEncoder(tower).to(device).eval().requires_grad_(False)
    processor = _LetterboxProcessor(
        AutoImageProcessor.from_pretrained(
            SIGLIP_MODEL,
            revision=SIGLIP_REVISION,
            use_fast=False,
            local_files_only=True,
        ),
        (256, 256),
    )
    views, patches, names, images = {}, {}, [], []
    parts = (list(range(16)), list(range(8)), list(range(8, 16)), [5, 6, 9, 10])

    def flush():
        pixels = processor(images, return_tensors="pt")["pixel_values"].to(device)
        tokens, pooled, grid = vision(pixels)
        if grid != (16, 16):
            raise ValueError("unexpected SigLIP patch grid")
        features = pooled.cpu().half()
        for name, feature in zip(names, features, strict=True):
            views[name] = feature.clone()
        body = [i for i, name in enumerate(names) if "/body-" in name]
        if body:
            values = tokens[body].float().transpose(1, 2).reshape(-1, 768, 16, 16)
            values = F.avg_pool2d(values, 4).flatten(2).transpose(1, 2)
            values = (
                values.half().float()
            )  # Same FP16 storage as the pilot patch cache.
            region = torch.stack(
                [
                    apply_pool(tower.vision_model.head, values[:, index])
                    for index in parts
                ],
                1,
            )
            features = F.normalize(region, dim=-1).cpu().half()
            for i, feature in zip(body, features, strict=True):
                patches[names[i]] = feature.clone()
        names.clear()
        images.clear()

    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
        for member in archive:
            if not member.isfile():
                raise ValueError("input feature bundle must contain only RGB WebPs")
            with Image.open(io.BytesIO(archive.extractfile(member).read())) as opened:
                names.append(member.name.removesuffix(".webp"))
                images.append(opened.convert("RGB"))
            if len(images) == 36:
                flush()
    if images:
        flush()
    print(
        f"encoded {len(views)} pooled vectors and {len(patches)} patch groups",
        flush=True,
    )
    return {
        "views": views,
        "patches": patches,
        "bundle_sha256": args.bundle_sha256,
        "runtime": numerical_runtime(device),
    }


def merge(args):
    from rcr.proposed.cache.crops import CropCache
    from scripts.experiments.context_reasoner.scorer import FeatureBank

    packed = torch.load(args.fit_input, weights_only=True, map_location="cpu")
    bank_data = torch.load(args.extra, weights_only=True, map_location="cpu")
    gpu = torch.load(args.gpu, weights_only=True, map_location="cpu")
    visual = torch.load(args.scene, weights_only=True, map_location="cpu")["scene"]
    request = json.loads(args.request.read_text())
    audit = json.loads(args.supervision.read_text())
    manifest = json.loads(args.manifest.read_text())
    if bank_data["bundle_sha256"] != manifest["bundle_sha256"] or manifest[
        "annotation_sha256"
    ] != sha256_file(args.supervision):
        raise ValueError("extra TRAIN features differ from the annotation source")
    detector = DetectionCache(args.pilot_detections)
    base = FeatureBank(detector, CropCache(args.crops), visual, request, gpu)
    canonical = DetectionCache(args.detections)
    rows = [r for r in audit["examples"] if not r["pilot_cached_target"]]
    added = []
    for row in rows:
        image = row["target"]
        slots = row["canonical_slots"]
        views, parts = bank_data["views"], bank_data["patches"]
        body = torch.stack([views[f"{image}/body-{slot}"] for slot in slots])[None]
        head = torch.stack(
            [views.get(f"{image}/head-{slot}", torch.zeros(768)) for slot in slots]
        )[None]
        scene = views[f"{image}/scene"][None]
        geometry, ranks = image_positions(
            canonical.load_geometry(canonical.by_id[image])
        )
        pair = pair_visual(body, head, scene, geometry[slots][None], ranks[slots][None])
        patches = torch.stack([parts[f"{image}/body-{slot}"] for slot in slots])[
            None
        ].float()
        ev = Evidence(
            pair,
            patches,
            torch.zeros_like(pair.scene),
            torch.zeros(1, dtype=torch.bool),
        )
        added.append(
            {
                "visual": read_pair(base, row, ev),
                "visual_null": read_pair(base, row, base.controls(ev, "visual_null")),
                "text_only": read_pair(base, row, base.controls(ev, "text_only")),
                "sample_id": row["sample_id"],
                "target": image,
                "case": row["case"],
                "pure_swap": row["pure_swap"],
                "review": row["review"],
                "album_component": row["album_component"],
                "directed_predicate": any(
                    e.directed for e in relations(row["positive"])
                ),
            }
        )
    all_rows = packed["fit"] + added
    if len({r["sample_id"] for r in all_rows}) != len(all_rows):
        raise ValueError("duplicate supervised contrast")
    torch.save(
        {
            "fit": all_rows,
            "features": FEATURES,
            "extra_sha256": sha256_file(args.extra),
            "fit_input_sha256": sha256_file(args.fit_input),
        },
        args.output,
    )
    print("combined verified TRAIN pairs", len(all_rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    local = sub.add_parser("pack")
    for key in ("canonical", "detections", "supervision", "bundle", "manifest"):
        local.add_argument(f"--{key}", type=Path, required=True)
    gpu = sub.add_parser("encode")
    gpu.add_argument("--bundle-sha256", required=True)
    combine = sub.add_parser("merge")
    for key in (
        "supervision",
        "detections",
        "pilot-detections",
        "fit-input",
        "extra",
        "gpu",
        "scene",
        "crops",
        "request",
        "manifest",
        "output",
    ):
        combine.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage == "pack":
        pack(args)
    elif args.stage == "encode":
        with redirect_stdout(sys.stderr):
            artifact = encode(args)
        torch.save(artifact, sys.stdout.buffer)
    else:
        merge(args)


if __name__ == "__main__":
    main()
