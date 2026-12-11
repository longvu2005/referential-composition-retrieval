"""Pool lossless crops from a tar stream with the frozen SigLIP 2 vision tower.

Entries ``<row>.<b|h>.<r|l>.webp``: raw crops are letterboxed here with the
production policy; letterboxed ones are used as they are. Writes body and head
rows with FP16 pooled vectors (FP32 compute), like the production crop cache.

Usage: python encode_crops.py <output.pt> [batch]   (tar archive on stdin)
"""

import io
import os
import sys
import tarfile

import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipVisionModel

MODEL = "google/siglip2-base-patch16-256"
REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
SIZE = (256, 256)


def letterbox(image):
    width, height = image.size
    if width * SIZE[1] > height * SIZE[0]:
        resized = SIZE[0], max(1, round(height / width * SIZE[0]))
    else:
        resized = max(1, round(width / height * SIZE[1])), SIZE[1]
    offset = tuple(round((o - i) * 0.5) for o, i in zip(SIZE, resized, strict=True))
    canvas = Image.new("RGB", SIZE)
    canvas.paste(image.resize(resized, Image.Resampling.BICUBIC), offset)
    return canvas


def main():
    output, batch = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64
    processor = AutoImageProcessor.from_pretrained(
        MODEL, revision=REVISION, use_fast=False
    )
    model = SiglipVisionModel.from_pretrained(MODEL, revision=REVISION).cuda().eval()
    store = {"b": ([], []), "h": ([], [])}
    pending, owners = [], []

    def flush():
        if not pending:
            return
        pixels = processor(images=pending, do_resize=False, return_tensors="pt")
        with torch.inference_mode():
            pooled = model(pixel_values=pixels["pixel_values"].cuda()).pooler_output
        for (row, view), vector in zip(
            owners, pooled.float().cpu().half(), strict=True
        ):
            store[view][0].append(row)
            store[view][1].append(vector)
        pending.clear()
        owners.clear()

    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
        for member in tar:
            row, view, kind, _ = member.name.split(".")
            image = Image.open(io.BytesIO(tar.extractfile(member).read())).convert(
                "RGB"
            )
            pending.append(letterbox(image) if kind == "r" else image)
            owners.append((int(row), view))
            if len(pending) == batch:
                flush()
    flush()
    result = {}
    for view, name in (("b", "body"), ("h", "head")):
        rows, vectors = store[view]
        result[f"{name}_rows"] = torch.tensor(rows, dtype=torch.long)
        result[name] = torch.stack(vectors) if vectors else torch.zeros(0, 768).half()
    torch.save(result, output + ".part")
    os.replace(output + ".part", output)
    print(f"encoded {len(store['b'][0])} body and {len(store['h'][0])} head crops")


if __name__ == "__main__":
    main()
