"""E058 extraction: text-patch match maps for person-anchored attention over the whole image.

Same frozen SigLIP 2 (base-patch16-256) and the same 256x256 letterboxed candidate images as
E048 (e039/lb256, TRAIN/VAL only). For every image, the 16 x 16 patch vectors in the text-aligned
space, u_p = h_p + MLP(LN(h_p)) with h_p = out_proj(v_proj(x_p)): exactly the pretrained MAP head's
output when its attention holds patch p alone (parity checked). Because the Subject views of the
locked G-core are frozen, the match of each Subject view with each patch of each Top-500
candidate is precomputed:

    maps[q, k, c, p] = cos(v_qk, u_p(cand_qc))        k = Subject 1, 2;  fp16; 0 if not covered

and the box of every detection in patch units of the letterboxed grid (x0, y0, x1, y1).

Outputs (one directory): maps-{split}-{seed}.npy (Q, 2, 500, 256), covered-{split}-{seed}.npy (Q, 500),
geometry.pt (rows, 4) and image_covered (images,).

Usage: E017_BANK=... E017_VIEWS=... python e058_extract.py <lb256 dir> <out dir>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from e043_extract import PATCH, letterbox_geometry, pool  # noqa: E402
from e048_extract import patch_vectors  # noqa: E402
from encode_crops import MODEL, REVISION  # noqa: E402

SIZE = 256
SEEDS = (0, 21)


def main():
    from transformers import AutoImageProcessor, SiglipVisionModel

    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    bank = Path(os.environ["E017_BANK"])
    views_dir = Path(os.environ["E017_VIEWS"])
    common = torch.load(str(bank / "common.pt"), map_location="cpu")
    ids = list(common["image_ids"])
    by_name = {name: k for k, name in enumerate(ids)}
    boxes, sizes = common["boxes"].double(), common["image_sizes"].double()
    offsets = common["offsets"].long()

    # person boxes in patch units of the letterboxed grid
    geometry = torch.zeros(int(offsets[-1]), 4)
    for index in range(len(ids)):
        a, b = int(offsets[index]), int(offsets[index + 1])
        if b <= a:
            continue
        width, height = float(sizes[index, 0]), float(sizes[index, 1])
        resized, offset = letterbox_geometry(width, height, SIZE)
        sx, sy = resized[0] / width, resized[1] / height
        x = boxes[a:b]
        geometry[a:b] = torch.stack(
            ((x[:, 0] * sx + offset[0]) / PATCH, (x[:, 1] * sy + offset[1]) / PATCH,
             (x[:, 2] * sx + offset[0]) / PATCH, (x[:, 3] * sy + offset[1]) / PATCH), -1).float()  # fmt: skip

    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    model = SiglipVisionModel.from_pretrained(MODEL, revision=REVISION).cuda().eval()
    head = model.vision_model.head
    files = sorted(p for p in folder.rglob("*.jpg") if p.stem in by_name)
    slot = torch.full((len(ids),), -1, dtype=torch.long)
    units = torch.zeros(len(files), (SIZE // PATCH) ** 2, 768, dtype=torch.float16)
    checked = False
    for start in range(0, len(files), 32):
        batch = files[start : start + 32]
        pixels = processor(images=[Image.open(f).convert("RGB") for f in batch], do_resize=False, return_tensors="pt")
        with torch.inference_mode():
            tokens = model(pixel_values=pixels["pixel_values"].cuda()).last_hidden_state.float()
            if not checked:
                one = torch.full((1, tokens.shape[1]), -1e4, device=tokens.device)
                one[0, 37] = 0.0
                gap = float((pool(head, tokens[0], one)[0] - patch_vectors(head, tokens[0])[37]).abs().max())
                print("one-patch MAP parity (max abs gap):", gap, flush=True)
                assert gap < 1e-3, gap
                checked = True
            u = F.normalize(patch_vectors(head, tokens), dim=-1).half().cpu()
        for k, f in enumerate(batch):
            units[start + k] = u[k]
            slot[by_name[f.stem]] = start + k
        if start % 3200 == 0:
            print(f"{start + len(batch)}/{len(files)} images", flush=True)
    del model
    torch.save({"geometry": geometry, "image_covered": slot >= 0, "grid": SIZE // PATCH}, out / "geometry.pt")
    print("patch vectors:", tuple(units.shape), "images covered:", int((slot >= 0).sum()), "of", len(ids), flush=True)

    views = F.normalize(torch.load(str(views_dir / "views.pt"), map_location="cpu")["vectors"].float(), dim=-1)
    text_map = json.loads((views_dir / "index_unified.json").read_text())
    if os.environ.get("E058_PIN", "1") == "1":  # GPU1 (31 GB RAM) builds without a pinned second copy
        units = units.pin_memory()
    for seed in SEEDS:
        stored = torch.load(str(bank / f"bank-{seed}.pt"), map_location="cpu")
        for split in os.environ.get("E058_SPLITS", "train,val").split(","):
            raw = stored[split]
            cand = raw["cand"].long()
            q_count, m = cand.shape
            maps = np.lib.format.open_memmap(out / f"maps-{split}-{seed}.npy", mode="w+", dtype=np.float16,
                                             shape=(q_count, 2, m, units.shape[1]))  # fmt: skip
            covered = slot[cand] >= 0
            for q, sample in enumerate(raw["sample_ids"]):
                t = text_map.get(sample, -1)
                if t < 0:
                    maps[q] = 0
                    continue
                v = views[t, :2].cuda()  # (2, 768) Subject views
                s = slot[cand[q]].clamp_min(0)
                u = units[s].cuda(non_blocking=True).float()  # (m, P, 768)
                block = torch.einsum("kd,cpd->kcp", v, u) * covered[q].cuda()[None, :, None]
                maps[q] = block.half().cpu().numpy()
                if q % 1000 == 0:
                    print(split, seed, q, "/", q_count, flush=True)
            maps.flush()
            np.save(out / f"covered-{split}-{seed}.npy", covered.numpy())
            print(split, seed, "candidates covered:", round(float(covered.float().mean()), 4), flush=True)
        del stored
    print("done", flush=True)


if __name__ == "__main__":
    main()
