"""E043: variants of the contextual person vector, to find out why patches trail crops.

Same frozen SigLIP 2 (google/siglip2-base-patch16-256). The whole image is letterboxed to
S x S (S = 256 by default; larger S runs the same weights with interpolated position
embeddings, i.e. more patches per person - the resolution hypothesis). From the G x G
patch tokens (G = S / 16) one pass gives, for every detected person:
    avg        coverage-weighted mean of the tokens (not text-aligned)
    map        pretrained attention-pooling head restricted to the box (bias log w)
    map_sharp  same head, bias 4 log w (attention concentrated on fully covered patches)
    map_core   same head, only patches covered at least 50% by the box
    map_ctx    same head, box enlarged 1.5x around its centre (more surrounding context)
Rows follow the bank's detection table; images not processed stay zero, covered False.

Usage: python e043_extract.py <image dir> <out.pt> [S] [letterboxed]
    letterboxed = 1 when the images are already letterboxed to S x S (e039 lb256)
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from encode_crops import MODEL, REVISION  # noqa: E402

BANK = Path("/dev/shm/rcr-sigir-e022")
PATCH = 16
VARIANTS = ("avg", "map", "map_sharp", "map_core", "map_ctx")


def letterbox_geometry(width, height, size):
    if width * size > height * size and width > height:
        resized = size, max(1, round(height / width * size))
    else:
        resized = max(1, round(width / height * size)), size
    offset = tuple(round((size - i) * 0.5) for i in resized)
    return resized, offset


def coverage(box, sx, sy, offset, grid, grow=1.0):
    x0, y0, x1, y1 = box
    if grow != 1.0:
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * grow, (y1 - y0) / 2 * grow
        x0, x1, y0, y1 = cx - hw, cx + hw, cy - hh, cy + hh
    x0, x1 = x0 * sx + offset[0], x1 * sx + offset[0]
    y0, y1 = y0 * sy + offset[1], y1 * sy + offset[1]
    edges = torch.arange(grid + 1, dtype=torch.float64) * PATCH
    cx_ = (torch.minimum(edges[1:], torch.tensor(x1)) - torch.maximum(edges[:-1], torch.tensor(x0))).clamp_min(0) / PATCH
    cy_ = (torch.minimum(edges[1:], torch.tensor(y1)) - torch.maximum(edges[:-1], torch.tensor(y0))).clamp_min(0) / PATCH
    return (cy_[:, None] * cx_[None, :]).flatten().float()


def pool(head, tokens, bias):
    people = bias.shape[0]
    mask = bias[:, None, :].repeat_interleave(head.attention.num_heads, 0)
    probe = head.probe.expand(people, -1, -1)
    keys = tokens[None].expand(people, -1, -1)
    hidden = head.attention(probe, keys, keys, attn_mask=mask, need_weights=False)[0]
    return (hidden + head.mlp(head.layernorm(hidden)))[:, 0]


def log_bias(weights, scale=1.0):
    return torch.where(weights > 0, scale * weights.clamp_min(1e-6).log(), torch.full_like(weights, -1e4))


def main():
    from transformers import AutoImageProcessor, SiglipVisionModel

    folder, output = Path(sys.argv[1]), sys.argv[2]
    size = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    boxed = len(sys.argv) > 4 and sys.argv[4] == "1"
    grid = size // PATCH
    common = torch.load(str(BANK / "common.pt"), map_location="cpu")
    ids = list(common["image_ids"])
    boxes, sizes = common["boxes"].double(), common["image_sizes"].double()
    offsets = common["offsets"].long()
    total = int(offsets[-1])
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    model = SiglipVisionModel.from_pretrained(MODEL, revision=REVISION).cuda().eval()
    head = model.vision_model.head
    out = {v: torch.zeros(total, 768, dtype=torch.float16) for v in VARIANTS}
    covered = torch.zeros(total, dtype=torch.bool)
    area = torch.zeros(total)  # patches (at this resolution) covered by the box
    by_name = {name: k for k, name in enumerate(ids)}
    files = sorted(p for p in folder.rglob("*.jpg") if p.stem in by_name)
    for start in range(0, len(files), 16):
        batch = files[start : start + 16]
        canvases = []
        for f in batch:
            picture = Image.open(f).convert("RGB")
            if boxed:
                canvases.append(picture)
                continue
            index = by_name[f.stem]
            resized, offset = letterbox_geometry(float(sizes[index, 0]), float(sizes[index, 1]), size)
            canvas = Image.new("RGB", (size, size))
            canvas.paste(picture.resize(resized, Image.Resampling.BICUBIC), offset)
            canvases.append(canvas)
        pixels = processor(images=canvases, do_resize=False, return_tensors="pt")["pixel_values"].cuda()
        with torch.inference_mode():
            tokens_all = model(pixel_values=pixels, interpolate_pos_encoding=size != 256).last_hidden_state.float()
            for f, tokens in zip(batch, tokens_all):
                index = by_name[f.stem]
                a, b = int(offsets[index]), int(offsets[index + 1])
                if b <= a:
                    continue
                width, height = float(sizes[index, 0]), float(sizes[index, 1])
                resized, offset = letterbox_geometry(width, height, size)
                sx, sy = resized[0] / width, resized[1] / height
                w = torch.stack([coverage(boxes[r].tolist(), sx, sy, offset, grid) for r in range(a, b)]).cuda()
                w_ctx = torch.stack([coverage(boxes[r].tolist(), sx, sy, offset, grid, 1.5) for r in range(a, b)]).cuda()
                core = torch.where(w >= 0.5, w, torch.zeros_like(w))
                core = torch.where(core.sum(-1, keepdim=True) > 0, core, w)  # tiny boxes keep their patches
                vectors = {
                    "avg": (w @ tokens) / w.sum(-1, keepdim=True).clamp_min(1e-6),
                    "map": pool(head, tokens, log_bias(w)),
                    "map_sharp": pool(head, tokens, log_bias(w, 4.0)),
                    "map_core": pool(head, tokens, log_bias(core)),
                    "map_ctx": pool(head, tokens, log_bias(w_ctx)),
                }
                for name, value in vectors.items():
                    out[name][a:b] = F.normalize(value, dim=-1).half().cpu()
                covered[a:b] = w.sum(-1).cpu() > 0
                area[a:b] = w.sum(-1).cpu()
        if start % 3200 == 0:
            print(f"{start + len(batch)}/{len(files)} images at {size}px", flush=True)
    torch.save({**out, "covered": covered, "area_patches": area, "size": size}, output)
    print(f"done: {int(covered.sum())} people, size {size}, median area {float(area[covered].median()):.1f} patches", flush=True)


if __name__ == "__main__":
    main()
