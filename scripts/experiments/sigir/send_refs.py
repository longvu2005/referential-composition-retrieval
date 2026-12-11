"""Upload letterboxed reference images losslessly as tar shards for a GPU1 bank build.

Live streaming over ssh into the FIFOs broke on the flaky link (2026-12-09), so the
images are now uploaded as retried tar shards to disk; on the server
feed_fifos.sh replays them into the FIFOs locally.

capture_train_grounded.receive (used by e017_bank.py) encodes the reference images of the
queries in memory: it reads tar streams from named pipes, one per FIFO, with members
"<image index>.png" holding the image letterboxed exactly like the production scene cache
(aspect-preserving BICUBIC resize into 256x256 on black, PIL ImageOps.pad geometry).
PNG keeps the stream lossless, so the scene/ROI evidence matches the stored cache.
Only TRAIN and VAL reference images are listed (never TEST).

Usage: python send_refs.py <index\\tname list> [streams]
"""

import io
import os
import subprocess
import sys
import tarfile

from PIL import Image

ROOT = "/Volumes/T9/referential-composition-retrieval/dataset/data/raw/images"
SIZE = (256, 256)
REMOTE = "/workspace/runs/rcr-sigir-20261208/e040/refs"
SSH = ["ssh", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=15", "-p", "10533", "root@90.84.236.149"]


def letterbox(image):
    width, height = image.size
    if width * SIZE[1] > height * SIZE[0]:
        resized = SIZE[0], max(1, round(height / width * SIZE[0]))
    else:
        resized = max(1, round(width / height * SIZE[1])), SIZE[1]
    offset = tuple(round((o - i) * 0.5) for o, i in zip(SIZE, resized))
    canvas = Image.new("RGB", SIZE)
    canvas.paste(image.resize(resized, Image.Resampling.BICUBIC), offset)
    return canvas


def shard(k, rows, where):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for index, name in rows:
            data = io.BytesIO()
            letterbox(Image.open(where[name]).convert("RGB")).save(data, format="PNG")
            info = tarfile.TarInfo(f"{index}.png")
            info.size = data.tell()
            data.seek(0)
            tar.addfile(info, data)
    payload = buffer.getvalue()
    for attempt in range(6):
        done = subprocess.run(SSH + [f"cat > {REMOTE}/part{k:03d}.tmp && mv {REMOTE}/part{k:03d}.tmp {REMOTE}/part{k:03d}.tar"],
                              input=payload, capture_output=True)  # fmt: skip
        if done.returncode == 0:
            print(f"shard {k}: {len(rows)} images, {len(payload) // 1024} KiB", flush=True)
            return
        print(f"shard {k}: retry {attempt + 1}", flush=True)
    raise RuntimeError(f"shard {k} failed")


def main():
    rows = [line.split("\t") for line in open(sys.argv[1]).read().split("\n") if line.strip()]
    rows = [(int(i), n) for i, n in rows]
    streams = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    where = {}
    for sub in ("train", "val"):
        folder = os.path.join(ROOT, sub)
        for f in os.listdir(folder):
            if f.endswith(".jpg"):
                where.setdefault(f[:-4], os.path.join(folder, f))
    missing = [n for _, n in rows if n not in where]
    if missing:
        raise SystemExit(f"{len(missing)} originals missing, e.g. {missing[:3]}")
    chunks = [rows[k : k + 100] for k in range(0, len(rows), 100)]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(streams) as pool:
        list(pool.map(lambda a: shard(a[0], a[1], where), enumerate(chunks)))
    print("all shards uploaded:", len(chunks), "shards,", len(rows), "images", flush=True)


if __name__ == "__main__":
    main()
