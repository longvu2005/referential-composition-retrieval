"""E039: letterbox the TRAIN/VAL candidate images to the SigLIP 2 input and stream them to GPU1.

Each original is letterboxed exactly like the production crops (aspect-preserving BICUBIC
resize into 256x256, black borders), saved as JPEG quality 95 and packed into tar shards
that are streamed over ssh in parallel (single ssh uploads are slow). The image list
comes from the banks' Top-500 candidates (TRAIN and VAL only).

Usage: python e039_upload.py <needed.txt> [streams]
"""

import io
import os
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

ROOT = "/Volumes/T9/referential-composition-retrieval/dataset/data/raw/images"
SIZE = (256, 256)
REMOTE = "/workspace/runs/rcr-sigir-20261208/e039/lb256"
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


def shard(names, where, index):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name in names:
            picture = letterbox(Image.open(where[name]).convert("RGB"))
            data = io.BytesIO()
            picture.save(data, format="JPEG", quality=95)
            info = tarfile.TarInfo(f"{name}.jpg")
            info.size = data.tell()
            data.seek(0)
            tar.addfile(info, data)
    payload = buffer.getvalue()
    for attempt in range(4):
        done = subprocess.run(SSH + [f"mkdir -p {REMOTE} && tar xf - -C {REMOTE}"], input=payload, capture_output=True)
        if done.returncode == 0:
            print(f"shard {index}: {len(names)} images, {len(payload) // 1024} KiB", flush=True)
            return
        print(f"shard {index}: retry {attempt + 1} ({done.stderr.decode()[-200:]})", flush=True)
    raise RuntimeError(f"shard {index} failed")


def main():
    names = open(sys.argv[1]).read().split()
    streams = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    where = {}
    for sub in ("train", "val"):
        folder = os.path.join(ROOT, sub)
        for f in os.listdir(folder):
            if f.endswith(".jpg"):
                where.setdefault(f[:-4], os.path.join(folder, f))
    missing = [n for n in names if n not in where]
    if missing:
        raise SystemExit(f"{len(missing)} originals missing, e.g. {missing[:3]}")
    chunks = [names[k : k + 200] for k in range(0, len(names), 200)]
    with ThreadPoolExecutor(streams) as pool:
        list(pool.map(lambda a: shard(a[1], where, a[0]), enumerate(chunks)))
    print("all shards uploaded", flush=True)


if __name__ == "__main__":
    main()
