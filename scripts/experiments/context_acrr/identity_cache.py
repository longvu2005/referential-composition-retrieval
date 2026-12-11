"""Extend the frozen D crop bank using lossless, production-letterboxed pixels."""

import argparse
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image

from rcr.common.config import load_config
from rcr.common.data import load_rcr_inputs, split_image_ids
from rcr.common.detection import DetectionCache
from rcr.common.geometry import letterbox_geometry
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.proposed.cache.crops import (
    CROP_LAYOUT,
    CROP_POLICY,
    _load_encoder,
    _source_vectors,
)
from rcr.proposed.contracts import NATIVE_DIM, tensor_digest


def required(data, detections, splits):
    return [detections.by_id[i] for split in splits for i in split_image_ids(data, split)]


def reuse(args, pending, config, detections):
    return _source_vectors(
        {"index": args.reuse_crops, "detections": args.reuse_detections},
        detections, pending, {"encoder": config},
    )


def plan(args, pending, config, detections):
    reused, provenance = reuse(args, pending, config, detections)
    missing = [i for i in pending if i not in reused]
    write_json(args.output, {"needed": pending, "missing": missing,
                             "detection_cache_id": detections.cache_id, "reused": provenance})
    print(f"{len(pending)} images, {len(reused)} reused, {len(missing)} to encode", flush=True)


def pack_one(canonical, index):
    data, detections = canonical
    with Image.open(data.image_path(detections.image_ids[index])) as file:
        rgb = file.convert("RGB")
    geometry = detections.load_geometry(index)
    if rgb.size != geometry["image_size"]:
        raise ValueError(f"changed source image size at {index}")
    items = []
    for view, boxes in enumerate((geometry["boxes_pixel"], geometry["head_boxes_pixel"])):
        for slot, box in enumerate(boxes.tolist()):
            if view == 1 and not geometry["head_valid"][slot]:
                continue
            crop = rgb.crop(tuple(box))
            size, offset = letterbox_geometry(crop.size, (256, 256))
            canvas = Image.new("RGB", (256, 256))
            canvas.paste(crop.resize(size, Image.Resampling.BICUBIC), offset)
            payload = io.BytesIO()
            canvas.save(payload, format="PNG", compress_level=1)
            items.append((f"{index}/{view}/{slot}.png", payload.getvalue()))
    return items


def pack(args, data, detections):
    request = json.loads(args.request.read_text())
    if request["detection_cache_id"] != detections.cache_id:
        raise ValueError("requested crops use another detection cache")
    args.output.mkdir(parents=True, exist_ok=True)
    todo = request["missing"]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(todo), args.chunk):
            filename = args.output / f"{start:05}.tar"
            if filename.exists():
                continue
            temp = filename.with_suffix(".partial")
            items = todo[start : start + args.chunk]
            with tarfile.open(temp, "w") as archive:
                header = json.dumps({"images": items, "detection_cache_id": detections.cache_id}).encode()
                member = tarfile.TarInfo("images.json")
                member.size = len(header)
                archive.addfile(member, io.BytesIO(header))
                for crops in pool.map(lambda i: pack_one((data, detections), i), items):
                    for name, payload in crops:
                        member = tarfile.TarInfo(name)
                        member.size = len(payload)
                        archive.addfile(member, io.BytesIO(payload))
            temp.replace(filename)
            print(f"{filename.name} {filename.stat().st_size} bytes", flush=True)
    (args.output / "ready").touch()


@torch.inference_mode()
def encode(args, config, detections):
    request = json.loads(args.request.read_text())
    if request["detection_cache_id"] != detections.cache_id:
        raise ValueError("request differs from canonical detection cache")
    device = torch.device(args.device)
    model, processor = _load_encoder(config, device)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stream:
        from time import sleep
    seen = set()
    while True:
        for path in sorted(args.packs.glob("*.tar")):
            result = args.output / f"{path.stem}.pt"
            if path.name in seen:
                continue
            if not result.exists():
                encode_pack(path, result, detections, model, processor, device, args.batch)
            seen.add(path.name)
            if args.discard_encoded_packs:
                path.unlink()
        if not args.stream or (args.packs / "ready").exists() and not any(
            path.name not in seen for path in args.packs.glob("*.tar")
        ):
            break
        sleep(3)


def encode_pack(path, output, detections, model, processor, device, batch_size):
    with tarfile.open(path, "r:") as archive:
        request = json.load(archive.extractfile("images.json"))
        if request["detection_cache_id"] != detections.cache_id:
            raise ValueError("pixel archive differs from detection cache")
        rows = {i: torch.zeros(2, int(detections.offsets[i + 1] - detections.offsets[i]), NATIVE_DIM,
                               dtype=torch.float16) for i in request["images"]}
        pending, owners = [], []

        def flush():
            if pending:
                pixels = processor(pending, return_tensors="pt")["pixel_values"].to(device)
                _, vector, _ = model(pixels)
                for vec, (i, view, slot) in zip(vector.cpu().half(), owners, strict=True):
                    rows[i][view, slot] = vec
                pending.clear()
                owners.clear()

        for item in archive:
            if item.name == "images.json":
                continue
            i, view, slot = map(int, item.name.removesuffix(".png").split("/"))
            with Image.open(archive.extractfile(item)) as image:
                pending.append(image.copy())
            owners.append((i, view, slot))
            if len(pending) == batch_size:
                flush()
        flush()
    save_torch({"rows": rows, "pixels_sha256": sha256_file(path),
                "runtime": numerical_runtime(device)}, output)
    print(f"Encoded {path.name}, {len(rows)} images", flush=True)


def merge(args, config, detections):
    request = json.loads(args.request.read_text())
    rows, previous = reuse(args, request["needed"], config, detections)
    sources = [previous]
    for shard in sorted(args.packs.glob("*.pt")):
        payload = torch.load(shard, weights_only=True)
        if rows.keys() & payload["rows"].keys():
            raise ValueError(f"overlapping frozen crop inputs at {shard}")
        rows.update(payload["rows"])
        sources.append({"kind": "encoded", "runtime": payload["runtime"],
                        "pixels_sha256": payload["pixels_sha256"]})
    if rows.keys() != set(request["needed"]):
        raise ValueError(f"missing {len(set(request['needed']) - rows.keys())} images")
    covered = torch.zeros(len(detections.image_ids), dtype=torch.bool)
    body = torch.zeros(int(detections.offsets[-1]), NATIVE_DIM, dtype=torch.float16)
    head = torch.zeros_like(body)
    for i, (b, h) in rows.items():
        first, last = detections.offsets[i : i + 2].tolist()
        body[first:last], head[first:last] = b, h
        covered[i] = True
    if not torch.isfinite(body).all() or not torch.isfinite(head).all():
        raise ValueError("non-finite crop vectors")
    content = {"image_ids": detections.image_ids, "offsets": detections.offsets,
               "head_valid": detections.head_valid, "covered": covered, "body": body, "head": head,
               "encoder": config, "preprocessing": CROP_POLICY, "detection_cache_id": detections.cache_id}
    args.output.mkdir(parents=True, exist_ok=True)
    save_torch({"layout": CROP_LAYOUT, "format_version": 1, "cache_id": tensor_digest(content),
                **content, "sources": sources}, args.output / "index.pt")
    print(f"Frozen identity bank published: {len(rows)} images", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("plan", "pack", "encode", "merge"))
    cli.add_argument("--final", default="dataset/data/final")
    cli.add_argument("--image-root", default="dataset/data/raw/images")
    cli.add_argument("--detections", default="cache/detections")
    cli.add_argument("--config", default="configs/proposed.yaml")
    cli.add_argument("--splits", nargs="+", choices=("train", "val"), default=("val",))
    cli.add_argument("--reuse-crops", type=Path)
    cli.add_argument("--reuse-detections", type=Path)
    cli.add_argument("--request", type=Path)
    cli.add_argument("--packs", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--chunk", type=int, default=160)
    cli.add_argument("--batch", type=int, default=48)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--stream", action="store_true")
    cli.add_argument("--discard-encoded-packs", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(3)
    data = load_rcr_inputs(args.final, args.image_root)
    detections = DetectionCache(args.detections)
    detections.validate_gallery(data.gallery_ids)
    config = load_config(args.config)["image_encoder"]
    if args.stage == "plan":
        plan(args, required(data, detections, args.splits), config, detections)
    elif args.stage == "pack":
        pack(args, data, detections)
    elif args.stage == "encode":
        encode(args, config, detections)
    else:
        merge(args, config, detections)


if __name__ == "__main__":
    main()
