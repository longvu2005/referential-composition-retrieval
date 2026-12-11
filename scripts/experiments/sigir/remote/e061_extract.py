"""E061 extraction: patch keys and person-patch affinities for the person-conditioned context reader.

Same frozen SigLIP 2 and letterboxed TRAIN/VAL candidate images as E058. For every image, the
patch vectors u_p (exact single-patch MAP outputs, unit length). Stored:
  keys      (images covered, 256, R)  u_p projected on the top-R right singular vectors of a
                                      random sample of patch vectors (uncentred: preserves inner
                                      products with any query in the span); fp16
  slot      (images,)                 row of each bank image in `keys` (-1: not covered)
  affinity  (detections, 256)         cos(f_j^body, u_p) of each detection with every patch of
                                      its own image (frozen person-patch interaction); fp16
  basis     (768, R)

Usage: E017_BANK=... python e061_extract.py <lb256 dir> <crop index.pt> <out.pt> [R=32]
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from e043_extract import pool  # noqa: E402
from e048_extract import patch_vectors  # noqa: E402
from encode_crops import MODEL, REVISION  # noqa: E402


def main():
    from transformers import AutoImageProcessor, SiglipVisionModel

    folder, crops_path, output = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    rank = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    common = torch.load(str(Path(os.environ["E017_BANK"]) / "common.pt"), map_location="cpu")
    ids = list(common["image_ids"])
    by_name = {name: k for k, name in enumerate(ids)}
    offsets = common["offsets"].long()
    body = F.normalize(torch.load(crops_path, map_location="cpu")["body"].float(), dim=-1)
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    model = SiglipVisionModel.from_pretrained(MODEL, revision=REVISION).cuda().eval()
    head = model.vision_model.head
    files = sorted(p for p in folder.rglob("*.jpg") if p.stem in by_name)
    slot = torch.full((len(ids),), -1, dtype=torch.long)
    units = torch.zeros(len(files), 256, 768, dtype=torch.float16)
    affinity = torch.zeros(int(offsets[-1]), 256, dtype=torch.float16)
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
            u = F.normalize(patch_vectors(head, tokens), dim=-1)  # (b, 256, 768)
        for k, f in enumerate(batch):
            index = by_name[f.stem]
            units[start + k] = u[k].half().cpu()
            slot[index] = start + k
            a, b = int(offsets[index]), int(offsets[index + 1])
            if b > a:
                affinity[a:b] = (body[a:b].cuda() @ u[k].T).half().cpu()
        if start % 3200 == 0:
            print(f"{start + len(batch)}/{len(files)} images", flush=True)
    del model
    # top-R right singular vectors via the 768 x 768 Gram matrix (small; the GPU may be shared)
    sample = units.view(-1, 768)[torch.randperm(units.shape[0] * 256)[:400000]].double()
    gram = sample.T @ sample
    energy, vectors = torch.linalg.eigh(gram)  # ascending
    basis = vectors[:, -rank:].flip(1).float().contiguous()  # (768, R)
    kept = float(energy[-rank:].sum() / energy.sum())
    del sample
    print(f"basis rank {rank}: {kept:.4f} of the patch energy", flush=True)
    keys = torch.zeros(units.shape[0], 256, rank, dtype=torch.float16)
    for lo in range(0, units.shape[0], 512):
        keys[lo : lo + 512] = (units[lo : lo + 512].float() @ basis).half()
    torch.save({"keys": keys, "slot": slot, "affinity": affinity, "basis": basis.cpu(), "energy": kept}, output)
    print("done", tuple(keys.shape), flush=True)


if __name__ == "__main__":
    main()
