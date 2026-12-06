"""GPU worker: 4x4 patch tokens and the pooled vector of view 0 of each 768-px plan row.

stdin: gzip JSON {"rows": [{"path", "size", "views"}]} (the plan-768 rows).
Writes RCR_OUT: tokens [R,17,768] fp16 (16 mean-pooled 4x4 cells of the 16x16
post-norm patch grid, then the MAP-head pooled vector).
"""

import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image

sys.path.insert(0, os.environ["RCR_SRC"])
from rcr.proposed.cache.crops import _load_encoder  # noqa: E402

ROOT = os.environ["RCR_IMAGES"]
CFG = {
    "model": "google/siglip2-base-patch16-256",
    "revision": "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab",
    "scene_size": [256, 256],
}


def load(group, processor):
    path, size, items = group
    with Image.open(os.path.join(ROOT, path)) as opened:
        rgb = opened.convert("RGB")
    if list(rgb.size) != list(size):
        raise ValueError(f"size changed for {path}")
    crops = [rgb.crop(tuple(box[:4])) for _, box in items]
    pixels = processor(crops, return_tensors="pt")["pixel_values"]
    return pixels, torch.tensor([r for r, _ in items])


@torch.inference_mode()
def main():
    rows = json.loads(gzip.decompress(sys.stdin.buffer.read()))["rows"]
    groups = {}
    for r, row in enumerate(rows):
        groups.setdefault(row["path"], (row["path"], row["size"], []))[2].append(
            (r, row["views"][0])
        )
    groups = list(groups.values())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder, processor = _load_encoder(CFG, "cuda")
    out = torch.zeros(len(rows), 17, 768, dtype=torch.float16)
    start, done = time.time(), 0
    with ThreadPoolExecutor(10) as pool:
        for chunk in range(0, len(groups), 40):
            for pixels, owners in pool.map(
                lambda g: load(g, processor), groups[chunk : chunk + 40]
            ):
                for k in range(0, len(pixels), 96):
                    tokens, pooled, grid = encoder(
                        pixels[k : k + 96].cuda(non_blocking=True)
                    )
                    if grid != (16, 16):
                        raise ValueError("unexpected grid")
                    cells = (
                        tokens.float()
                        .view(-1, 4, 4, 4, 4, 768)
                        .mean((2, 4))
                        .view(-1, 16, 768)
                    )
                    out[owners[k : k + 96]] = (
                        torch.cat((cells, pooled.float()[:, None]), 1).half().cpu()
                    )
                done += len(pixels)
            print(
                f"{done} views {time.time() - start:.0f}s", file=sys.stderr, flush=True
            )
    torch.save(
        {"tokens": out, "encoder": CFG, "grid": "4x4 mean of 16x16 + pooled"},
        os.environ["RCR_OUT"],
    )
    print(
        f"done {done} views in {time.time() - start:.0f}s", file=sys.stderr, flush=True
    )


if __name__ == "__main__":
    main()
