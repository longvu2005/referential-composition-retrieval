"""E048a extraction: how far around a person should the frozen pooling head look? (zero-shot)

Same frozen SigLIP 2 (google/siglip2-base-patch16-256), same 256x256 letterboxed images as E043
(e039/lb256), one pass per image. For every detected person j, vectors in the text-aligned space:
    map_g{1,1.5,2,3}  the pretrained attention-pooling (MAP) head restricted to the box grown g times
                      around its centre (additive bias log w_g(p), w = patch coverage)
    global            the unrestricted head (SigLIP's own image vector), the same for every person
    lin_g{1,1.5,3}    coverage-weighted sum of per-patch aligned vectors u_p, normalised, where
                      u_p = h_p + MLP(LN(h_p)), h_p = out_proj(v_proj(x_p)) is exactly the MAP head's
                      output when its attention holds one patch. lin_g tests whether patch evidence can
                      be aggregated *linearly* in the aligned space (needed for a cheap learned attention)
Rows follow the bank's detection table; images not processed stay zero, covered False.

Usage: python e048_extract.py <letterboxed image dir> <out.pt>
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from e043_extract import BANK, PATCH, coverage, letterbox_geometry, log_bias, pool  # noqa: E402
from encode_crops import MODEL, REVISION  # noqa: E402

SIZE = 256
GROW = {"g1": 1.0, "g1.5": 1.5, "g2": 2.0, "g3": 3.0}
LINEAR = ("g1", "g1.5", "g3")
VARIANTS = tuple(f"map_{g}" for g in GROW) + ("global",) + tuple(f"lin_{g}" for g in LINEAR)


def patch_vectors(head, tokens):
    """Per-patch output of the MAP head when its attention holds that patch alone."""
    attention = head.attention
    d = tokens.shape[-1]
    value = F.linear(tokens, attention.in_proj_weight[2 * d :], attention.in_proj_bias[2 * d :])
    hidden = attention.out_proj(value)
    return hidden + head.mlp(head.layernorm(hidden))


def main():
    from transformers import AutoImageProcessor, SiglipVisionModel

    folder, output = Path(sys.argv[1]), sys.argv[2]
    grid = SIZE // PATCH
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
    by_name = {name: k for k, name in enumerate(ids)}
    files = sorted(p for p in folder.rglob("*.jpg") if p.stem in by_name)
    checked = False
    for start in range(0, len(files), 16):
        batch = files[start : start + 16]
        canvases = [Image.open(f).convert("RGB") for f in batch]
        pixels = processor(images=canvases, do_resize=False, return_tensors="pt")["pixel_values"].cuda()
        with torch.inference_mode():
            result = model(pixel_values=pixels)
            for f, tokens, pooled in zip(batch, result.last_hidden_state.float(), result.pooler_output.float()):
                index = by_name[f.stem]
                a, b = int(offsets[index]), int(offsets[index + 1])
                if b <= a:
                    continue
                width, height = float(sizes[index, 0]), float(sizes[index, 1])
                resized, offset = letterbox_geometry(width, height, SIZE)
                sx, sy = resized[0] / width, resized[1] / height
                weights = {
                    g: torch.stack([coverage(boxes[r].tolist(), sx, sy, offset, grid, grow) for r in range(a, b)]).cuda()
                    for g, grow in GROW.items()
                }
                if not checked:  # one-patch attention must equal the closed form u_p
                    one = torch.full((1, tokens.shape[0]), -1e4, device=tokens.device)
                    one[0, 37] = 0.0
                    gap = float((pool(head, tokens, one)[0] - patch_vectors(head, tokens)[37]).abs().max())
                    print("one-patch MAP parity (max abs gap):", gap, flush=True)
                    assert gap < 1e-3, gap
                    checked = True
                units = patch_vectors(head, tokens)  # (patches, 768)
                vectors = {f"map_{g}": pool(head, tokens, log_bias(w)) for g, w in weights.items()}
                vectors["global"] = pooled[None].expand(b - a, -1)
                for g in LINEAR:
                    vectors[f"lin_{g}"] = weights[g] @ units
                for name, value in vectors.items():
                    out[name][a:b] = F.normalize(value, dim=-1).half().cpu()
                covered[a:b] = weights["g1"].sum(-1).cpu() > 0
        if start % 3200 == 0:
            print(f"{start + len(batch)}/{len(files)} images", flush=True)
    torch.save({**out, "covered": covered, "size": SIZE}, output)
    print(f"done: {int(covered.sum())} people", flush=True)


if __name__ == "__main__":
    main()
