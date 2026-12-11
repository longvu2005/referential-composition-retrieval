"""GPU worker: SigLIP 2 vectors of colour-prompted pair crops and colour texts.

stdin: gzip JSON with "rows" [{"path", "size", "union", "boxes": [low, high]}]
and "texts".
Each row yields four views of its union crop: red/blue box outlines in both
colourings, then the same outlines on a crop blurred outside the two people
(FGVP-style reverse blur). Writes RCR_OUT: images [R,4,768] fp16, texts [T,768].
"""

import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.environ["RCR_SRC"])
from rcr.proposed.cache.crops import _load_encoder  # noqa: E402
from rcr.proposed.nn.encoders import encode_native_text  # noqa: E402

ROOT = os.environ["RCR_IMAGES"]
CFG = {
    "model": "google/siglip2-base-patch16-256",
    "revision": "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab",
    "scene_size": [256, 256],
}
RED, BLUE = (255, 0, 0), (0, 0, 255)


def local(box, union):
    x0, y0 = union[0], union[1]
    w, h = union[2] - union[0], union[3] - union[1]
    return [
        min(max(box[0] - x0, 0), w),
        min(max(box[1] - y0, 0), h),
        min(max(box[2] - x0, 0), w),
        min(max(box[3] - y0, 0), h),
    ]


def outlined(crop, boxes, colors):
    image = crop.copy()
    draw = ImageDraw.Draw(image)
    width = max(4, round(0.02 * min(image.size)))
    for box, color in zip(boxes, colors, strict=True):
        if box[2] - box[0] > 2 and box[3] - box[1] > 2:
            draw.rectangle(box, outline=color, width=width)
    return image


def views(rgb, row):
    crop = rgb.crop(tuple(row["union"]))
    boxes = [local(b, row["union"]) for b in row["boxes"]]
    blurred = crop.filter(ImageFilter.GaussianBlur(max(4, max(crop.size) / 25)))
    for box in boxes:
        region = tuple(round(v) for v in box)
        if region[2] - region[0] > 1 and region[3] - region[1] > 1:
            blurred.paste(crop.crop(region), region[:2])
    return [
        outlined(crop, boxes, (RED, BLUE)),
        outlined(crop, boxes, (BLUE, RED)),
        outlined(blurred, boxes, (RED, BLUE)),
        outlined(blurred, boxes, (BLUE, RED)),
    ]


def load(group, processor):
    path, size, items = group
    with Image.open(os.path.join(ROOT, path)) as opened:
        rgb = opened.convert("RGB")
    if list(rgb.size) != list(size):
        raise ValueError(f"size changed for {path}")
    images, owners = [], []
    for r, row in items:
        for v, image in enumerate(views(rgb, row)):
            images.append(image)
            owners.append((r, v))
    return processor(images, return_tensors="pt")["pixel_values"], torch.tensor(owners)


@torch.inference_mode()
def main():
    plan = json.loads(gzip.decompress(sys.stdin.buffer.read()))
    rows = plan["rows"]
    groups = {}
    for r, row in enumerate(rows):
        groups.setdefault(row["path"], (row["path"], row["size"], []))[2].append(
            (r, row)
        )
    groups = list(groups.values())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder, processor = _load_encoder(CFG, "cuda")
    out = torch.zeros(len(rows), 4, 768, dtype=torch.float16)
    start, done = time.time(), 0
    with ThreadPoolExecutor(10) as pool:
        for chunk in range(0, len(groups), 30):
            batch = groups[chunk : chunk + 30]
            for pixels, owners in pool.map(lambda g: load(g, processor), batch):
                for k in range(0, len(pixels), 96):
                    _, pooled, _ = encoder(pixels[k : k + 96].cuda(non_blocking=True))
                    o = owners[k : k + 96]
                    out[o[:, 0], o[:, 1]] = pooled.float().cpu().half()
                done += len(pixels)
            print(
                f"{done} views {time.time() - start:.0f}s", file=sys.stderr, flush=True
            )
    del encoder
    torch.cuda.empty_cache()
    texts = encode_native_text(plan["texts"], torch.device("cuda"))
    torch.save(
        {"images": out, "texts": texts, "views": ["box0", "box1", "blur0", "blur1"]},
        os.environ["RCR_OUT"],
    )
    print(
        f"done {done} views in {time.time() - start:.0f}s", file=sys.stderr, flush=True
    )


if __name__ == "__main__":
    main()
