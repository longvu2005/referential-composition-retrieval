"""Stream lossless person crops as a tar archive on stdout.

SigLIP 2 pooled vectors move far under JPEG re-compression (cosine 0.93 at
quality 90, 0.97 at 98), so crops travel as lossless WebP. A crop that is not
larger than 256 px on either side is sent raw and letterboxed on the receiver;
a larger one is sent after the production letterbox (aspect-preserving BICUBIC
to 256x256 on a black canvas). Entries are named
``<detection row>.<b|h>.<r|l>.webp``: body or head, raw or letterboxed.

Usage: python -m scripts.experiments.sigir.pack_crops chunk <index>
       python -m scripts.experiments.sigir.pack_crops val-sample <images>
       python -m scripts.experiments.sigir.pack_crops scenes <shard> <shards>
"""

import io
import json
import sys
import tarfile

import torch
from PIL import Image

from rcr.common.detection import DetectionCache
from rcr.common.geometry import letterbox_geometry

ROOT = "/Volumes/T9/referential-composition-retrieval"
OUT = f"{ROOT}/runs/rcr-sigir-20261208/crops"
SIZE = (256, 256)


def letterbox(image):
    size, offset = letterbox_geometry(image.size, SIZE)
    canvas = Image.new("RGB", SIZE)
    canvas.paste(image.resize(size, Image.Resampling.BICUBIC), offset)
    return canvas


def entries(det, split, image_id):
    index = det.by_id[image_id]
    start, stop = int(det.offsets[index]), int(det.offsets[index + 1])
    if start == stop:
        return
    with Image.open(f"{ROOT}/dataset/data/raw/images/{split}/{image_id}.jpg") as opened:
        rgb = opened.convert("RGB")
    if list(rgb.size) != det.image_sizes[index].tolist():
        raise ValueError(f"image size changed for {image_id}")
    for row in range(start, stop):
        views = [("b", det.boxes[row])]
        if bool(det.head_valid[row]):
            views.append(("h", det.head_boxes[row]))
        for view, box in views:
            crop = rgb.crop(tuple(box.tolist()))
            small = max(crop.size) <= SIZE[0]
            buffer = io.BytesIO()
            (crop if small else letterbox(crop)).save(
                buffer, "WEBP", lossless=True, quality=60, method=4
            )
            yield f"{row}.{view}.{'r' if small else 'l'}.webp", buffer


def scenes(det, shard, shards):
    """Letterboxed whole images of the TRAIN references (and 30 VAL references).

    Entries are named ``<canonical image index>.webp``; the receiver computes
    patch tokens and reference ROI evidence from them in memory.
    """
    wanted = []
    for split, limit in (("train", None), ("val", 30)):
        pack = torch.load(
            f"{ROOT}/runs/rcr-acrr-20261207/inputs/{split}.pt", weights_only=False
        )
        refs = sorted({q["reference"] for q in pack["queries"]})
        wanted += [(split, r) for r in (refs if limit is None else refs[:limit])]
    count = 0
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
        chosen = wanted[-30:] if shards == 0 else wanted[shard::shards]
        for split, image_id in chosen:
            index = det.by_id[image_id]
            with Image.open(
                f"{ROOT}/dataset/data/raw/images/{split}/{image_id}.jpg"
            ) as opened:
                rgb = opened.convert("RGB")
            if list(rgb.size) != det.image_sizes[index].tolist():
                raise ValueError(f"image size changed for {image_id}")
            buffer = io.BytesIO()
            letterbox(rgb).save(buffer, "WEBP", lossless=True, quality=60, method=4)
            info = tarfile.TarInfo(f"{index}.webp")
            info.size = buffer.tell()
            buffer.seek(0)
            tar.addfile(info, buffer)
            count += 1
    print(f"packed {count} reference scenes", file=sys.stderr)


def main():
    det = DetectionCache(f"{ROOT}/cache/detections")
    if sys.argv[1] == "scenes":
        return scenes(det, int(sys.argv[2]), int(sys.argv[3]))
    if sys.argv[1] == "chunk":
        chunk = json.load(open(f"{OUT}/manifest.json"))["chunks"][int(sys.argv[2])]
        split, images = "train", chunk["images"]
    else:
        pack = torch.load(
            f"{ROOT}/runs/rcr-acrr-20261207/inputs/val.pt", weights_only=False
        )
        split, images = (
            "val",
            pack["gallery_ids"][:: len(pack["gallery_ids"]) // int(sys.argv[2])],
        )
    count = 0
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
        for image_id in images:
            for name, buffer in entries(det, split, image_id):
                info = tarfile.TarInfo(name)
                info.size = buffer.tell()
                buffer.seek(0)
                tar.addfile(info, buffer)
                count += 1
    print(f"packed {count} crops of {len(images)} images", file=sys.stderr)


if __name__ == "__main__":
    main()
