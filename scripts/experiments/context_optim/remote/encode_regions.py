"""GPU worker: read a region plan on stdin, write pooled SigLIP 2 views to stdout.

Runs on the RTX 4060 with the production source snapshot. Nothing is written
to the server disk; logs go to stderr.
"""

import gzip
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image

SRC = os.environ["RCR_SRC"]
ROOT = os.environ["RCR_IMAGES"]
sys.path.insert(0, SRC)
from rcr.proposed.cache.crops import _load_encoder  # noqa: E402

CFG = {
    "model": "google/siglip2-base-patch16-256",
    "revision": "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab",
    "scene_size": [256, 256],
}


class Views:
    def __init__(self, groups, processor):
        self.groups, self.processor = groups, processor

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, k):
        path, size, items = self.groups[k]
        with Image.open(os.path.join(ROOT, path)) as opened:
            rgb = opened.convert("RGB")
        if list(rgb.size) != list(size):
            raise ValueError(f"size changed for {path}")
        crops, owners = [], []
        for row, views in items:
            for v, box in enumerate(views):
                crop = rgb.crop(tuple(box[:4]))
                if len(box) > 4 and box[4]:
                    # A fifth box element asks for the horizontal mirror of the view.
                    crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                crops.append(crop)
                owners.append((row, v))
        pixels = self.processor(crops, return_tensors="pt")["pixel_values"]
        return pixels, torch.tensor(owners)


def batches(dataset, size=4, workers=10):
    # Threads avoid shared-memory tensors (the server /dev/shm is full).
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(dataset), size * workers):
            stop = min(start + size * workers, len(dataset))
            items = list(pool.map(dataset.__getitem__, range(start, stop)))
            for k in range(0, len(items), size):
                chunk = items[k : k + size]
                yield torch.cat([b[0] for b in chunk]), torch.cat([b[1] for b in chunk])


@torch.inference_mode()
def main():
    raw = sys.stdin.buffer.read()
    plan = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    rows = plan["rows"]
    groups = {}
    for r, row in enumerate(rows):
        groups.setdefault(row["path"], (row["path"], row["size"], []))[2].append(
            (r, row["views"])
        )
    groups = list(groups.values())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder, processor = _load_encoder(CFG, "cuda")
    nviews = len(plan["views"])
    out = torch.zeros(len(rows), nviews, 768, dtype=torch.float16)
    loader = batches(Views(groups, processor))
    start, done = time.time(), 0
    for pixels, owners in loader:
        for chunk in range(0, len(pixels), 96):
            p = pixels[chunk : chunk + 96].cuda(non_blocking=True)
            _, pooled, grid = encoder(p)
            if grid != (16, 16):
                raise ValueError("unexpected grid")
            o = owners[chunk : chunk + 96]
            out[o[:, 0], o[:, 1]] = pooled.float().cpu().half()
        done += len(pixels)
        if done % 4800 < len(pixels):
            print(
                f"{done} views {time.time() - start:.0f}s", file=sys.stderr, flush=True
            )
    print(
        f"done {done} views in {time.time() - start:.0f}s", file=sys.stderr, flush=True
    )
    buffer = io.BytesIO()
    torch.save(
        {
            "vectors": out,
            "views": plan["views"],
            "detection_cache_id": plan["detection_cache_id"],
            "encoder": CFG,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
        },
        buffer,
    )
    if os.environ.get("RCR_OUT"):
        with open(os.environ["RCR_OUT"], "wb") as handle:
            handle.write(buffer.getvalue())
        print("wrote", os.environ["RCR_OUT"], file=sys.stderr, flush=True)
    else:
        sys.stdout.buffer.write(buffer.getvalue())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
