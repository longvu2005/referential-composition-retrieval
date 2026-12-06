"""Pack resized originals (long side <= 768, JPEG q85) of planned pair images into a tar stream.

Usage: pack_images <shard> <shards> [skip-list] [manifest-tag]
"""

import io
import json
import sys
import tarfile

from PIL import Image

from scripts.experiments.context_optim.common import OUT

LONG_SIDE = 768


def encode(path):
    with Image.open(f"dataset/data/raw/images/{path}") as opened:
        rgb = opened.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, LONG_SIDE / max(w, h))
    if scale < 1.0:
        rgb = rgb.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue(), (w, h), rgb.size


def planned_paths():
    plans = ["regions/plan.json"]
    extra = OUT / "regions/plan-train-large.json"
    if extra.is_file():
        plans.append("regions/plan-train-large.json")
    paths = set()
    for name in plans:
        paths |= {r["path"] for r in json.loads((OUT / name).read_text())["rows"]}
    return sorted(paths)


def main():
    shard, shards = int(sys.argv[1]), int(sys.argv[2])
    skip = set(open(sys.argv[3]).read().split()) if len(sys.argv) > 3 else set()
    paths = [p for k, p in enumerate(planned_paths()) if k % shards == shard and p not in skip]
    manifest = {}
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
        for path in paths:
            data, original, resized = encode(path)
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            manifest[path] = {"original": list(original), "resized": list(resized), "bytes": len(data)}
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    (OUT / f"images768/manifest{tag}-{shard}.json").write_text(json.dumps(manifest))
    print(len(paths), "images packed in shard", shard, file=sys.stderr)


if __name__ == "__main__":
    main()
