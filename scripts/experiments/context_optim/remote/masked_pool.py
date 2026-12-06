"""GPU worker: SigLIP 2 MAP-head pooling restricted to region patches of full thumbnails.

stdin: gzip JSON {"images": [{"path", "boxes": [[x0,y0,x1,y1] in 256px letterbox coords]}]}
stdout: torch payload with "full" [N_img,768] and "regions" [N_box,768] (fp16).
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


def patch_mask(box, grid=16, size=256):
    x0, y0, x1, y1 = box
    centers = (torch.arange(grid) + 0.5) * (size / grid)
    cx = (centers >= x0) & (centers <= x1)
    cy = (centers >= y0) & (centers <= y1)
    if not cx.any():
        cx[int(min(grid - 1, max(0, (x0 + x1) / 2 // (size / grid))))] = True
    if not cy.any():
        cy[int(min(grid - 1, max(0, (y0 + y1) / 2 // (size / grid))))] = True
    return (cy[:, None] & cx[None, :]).flatten()


@torch.inference_mode()
def main():
    raw = sys.stdin.buffer.read()
    plan = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    images = plan["images"]
    torch.backends.cuda.matmul.allow_tf32 = False
    encoder, processor = _load_encoder(CFG, "cuda")
    vision = encoder.backbone.vision_model
    head = vision.head
    total = sum(len(item["boxes"]) for item in images)
    full = torch.zeros(len(images), 768, dtype=torch.float16)
    regions = torch.zeros(total, 768, dtype=torch.float16)
    offsets, k = [], 0
    for item in images:
        offsets.append(k)
        k += len(item["boxes"])

    def load(item):
        with Image.open(os.path.join(ROOT, item["path"])) as opened:
            rgb = opened.convert("RGB")
        if rgb.size != (256, 256):
            raise ValueError("expected 256x256 letterbox thumbnails")
        return processor([rgb], return_tensors="pt")["pixel_values"][0]

    start = time.time()
    batch = 32
    with ThreadPoolExecutor(10) as pool:
        for s in range(0, len(images), batch):
            chunk = images[s : s + batch]
            pixels = torch.stack(list(pool.map(load, chunk))).cuda()
            out = vision(pixel_values=pixels)
            hidden = out.last_hidden_state  # post-layernorm tokens [B,256,768]
            full[s : s + len(chunk)] = out.pooler_output.float().cpu().half()
            for b, item in enumerate(chunk):
                if not item["boxes"]:
                    continue
                masks = torch.stack([patch_mask(box) for box in item["boxes"]]).cuda()
                tokens = hidden[b : b + 1].expand(len(masks), -1, -1)
                probe = head.probe.expand(len(masks), -1, -1)
                attended = head.attention(probe, tokens, tokens, key_padding_mask=~masks)[0]
                residual = attended
                attended = head.layernorm(attended)
                pooled = (residual + head.mlp(attended))[:, 0]
                o = offsets[s + b]
                regions[o : o + len(masks)] = pooled.float().cpu().half()
            if (s // batch) % 20 == 0:
                print(f"{s + len(chunk)} images {time.time() - start:.0f}s", file=sys.stderr, flush=True)
    buffer = io.BytesIO()
    torch.save({"full": full, "regions": regions, "encoder": CFG, "torch": str(torch.__version__)}, buffer)
    sys.stdout.buffer.write(buffer.getvalue())
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
