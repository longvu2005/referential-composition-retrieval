"""E039: contextual person vectors for every detection of the TRAIN/VAL candidate images.

Input images are already letterboxed to 256x256 exactly like the crops (e039_upload.py).
One pass of the frozen SigLIP 2 vision tower per image gives the 16x16 patch tokens
(last layer, post layernorm, before pooling). For every detected person j the patch
weights w_j(p) are the fraction of patch p inside its box, and two vectors are stored:
    avg   sum_p w_j(p) V_p / sum_p w_j(p)
    map   the pretrained SigLIP 2 attention-pooling head restricted to the person's
          patches (additive log w_j(p) bias): text-aligned like the crop vector.
Output rows follow the detection table of the bank (common.pt); rows of images that were
not processed stay zero with covered = False.

Usage: python e039_extract.py <image dir> <out.pt>
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from e039_context import GRID, PATCH, coverage, letterbox_geometry  # noqa: E402
from encode_crops import MODEL, REVISION  # noqa: E402

BANK = Path("/dev/shm/rcr-sigir-e022")


def main():
    from transformers import AutoImageProcessor, SiglipVisionModel

    folder, output = Path(sys.argv[1]), sys.argv[2]
    common = torch.load(str(BANK / "common.pt"), map_location="cpu")
    ids = list(common["image_ids"])
    boxes, sizes = common["boxes"].double(), common["image_sizes"].double()
    offsets = common["offsets"].long()
    total = int(offsets[-1])
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    model = SiglipVisionModel.from_pretrained(MODEL, revision=REVISION).cuda().eval()
    head = model.vision_model.head
    avg_out = torch.zeros(total, 768, dtype=torch.float16)
    map_out = torch.zeros(total, 768, dtype=torch.float16)
    covered = torch.zeros(total, dtype=torch.bool)
    by_name = {name: k for k, name in enumerate(ids)}
    files = sorted(folder.glob("*.jpg"))
    gaps, checked = [], False
    for start in range(0, len(files), 32):
        batch = files[start : start + 32]
        pictures = [Image.open(f).convert("RGB") for f in batch]
        pixels = processor(images=pictures, do_resize=False, return_tensors="pt")["pixel_values"].cuda()
        with torch.inference_mode():
            output_ = model(pixel_values=pixels)
            tokens_all = output_.last_hidden_state.float()  # (b, 256, 768)
            if not checked:
                plain = head.attention(head.probe.expand(len(batch), -1, -1), tokens_all, tokens_all, need_weights=False)[0]
                plain = (plain + head.mlp(head.layernorm(plain)))[:, 0]
                gap = float((plain - output_.pooler_output.float()).abs().max())
                print("MAP head parity (max abs gap):", gap, flush=True)
                assert gap < 1e-3, gap
                checked = True
            for f, tokens in zip(batch, tokens_all):
                index = by_name[f.stem]
                a, b = int(offsets[index]), int(offsets[index + 1])
                if b <= a:
                    continue
                width, height = float(sizes[index, 0]), float(sizes[index, 1])
                resized, offset = letterbox_geometry(width, height)
                weights = torch.stack(
                    [coverage(boxes[r].tolist(), resized[0] / width, resized[1] / height, offset) for r in range(a, b)]
                ).cuda()
                avg = (weights @ tokens) / weights.sum(-1, keepdim=True).clamp_min(1e-6)
                bias = torch.where(weights > 0, weights.clamp_min(1e-6).log(), torch.full_like(weights, -1e4))
                people = weights.shape[0]
                mask = bias[:, None, :].repeat_interleave(head.attention.num_heads, 0)
                probe = head.probe.expand(people, -1, -1)
                hidden = head.attention(probe, tokens[None].expand(people, -1, -1), tokens[None].expand(people, -1, -1),
                                        attn_mask=mask, need_weights=False)[0]  # fmt: skip
                mapped = (hidden + head.mlp(head.layernorm(hidden)))[:, 0]
                avg_out[a:b] = F.normalize(avg, dim=-1).half().cpu()
                map_out[a:b] = F.normalize(mapped, dim=-1).half().cpu()
                covered[a:b] = weights.sum(-1).cpu() > 0
                grid = torch.arange(GRID, device=weights.device, dtype=torch.float32) * PATCH + PATCH / 2
                gx, gy = grid.repeat(GRID), grid.repeat_interleave(GRID)
                mass = weights.sum(-1).clamp_min(1e-6)
                cx, cy = (weights * gx).sum(-1) / mass, (weights * gy).sum(-1) / mass
                for k, r in enumerate(range(a, b)):
                    box = boxes[r]
                    bx = float(box[0] + box[2]) / 2 * resized[0] / width + offset[0]
                    by = float(box[1] + box[3]) / 2 * resized[1] / height + offset[1]
                    if len(gaps) < 20000:
                        gaps.append(abs(float(cx[k]) - bx) + abs(float(cy[k]) - by))
        if start % 3200 == 0:
            print(f"{start + len(batch)}/{len(files)} images", flush=True)
    mean_gap = sum(gaps) / max(1, len(gaps))
    torch.save({"avg": avg_out, "map": map_out, "covered": covered, "box_patch_centre_gap_px": mean_gap}, output)
    print(f"done: {int(covered.sum())} people covered; mean box/patch centre gap {mean_gap:.2f} px", flush=True)


if __name__ == "__main__":
    main()
