"""E031 diagnostic: does the image region spanning the identity-bound pair carry relation evidence?

For two-Subject queries (DUAL, RELATIONAL) and their Top-500 candidates that are Full
Positives (F) or right-people-wrong-condition images (C: same identity set, not Full),
the pair is bound by predicted identity only (Subject k -> the image person with the
highest mean identity similarity to Subject k's reference people, the two distinct).
The union box of the pair is cropped from the 768-px image copy, letterboxed and
encoded exactly like the person crops (SigLIP 2 vision tower, pooled output); the full
image is encoded the same way. Per query AUC of F against C for:
    union . sentence      the bound pair region
    image . sentence      the whole image, same encoder (control)
    caption z             the image-level sentence score already used by the reranker
    union + image         sum of the two z-scored per query
Only candidates whose image is in the 768-px copy are used (labels: diagnosis only).

Usage: E017_SEEDS=0 E017_BANK=/dev/shm/rcr-sigir-e022 python e031_union.py <out.json>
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
import e017_lab as L  # noqa: E402
from encode_crops import MODEL, REVISION, letterbox  # noqa: E402

IMAGES = Path("/workspace/runs/rcr-context-optim-20261207/images768")
TWO = ("DUAL", "RELATIONAL")


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def main():
    from transformers import AutoImageProcessor, SiglipVisionModel

    out_path = Path(sys.argv[1])
    bank = L.Bank(("train", "val"))
    common = torch.load(str(L.BANK / "common.pt"), map_location="cpu")
    ids = list(common["image_ids"])
    boxes, sizes = common["boxes"].float(), common["image_sizes"].float()
    offsets = common["offsets"].long()
    image_of = torch.repeat_interleave(torch.arange(len(ids)), offsets.diff())
    where = {}
    for split in ("train", "val"):
        for f in (IMAGES / split).glob("*.jpg"):
            where[f.stem] = f
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    model = SiglipVisionModel.from_pretrained(MODEL, revision=REVISION).half().cuda().eval()

    def encode(images):
        vectors = []
        for start in range(0, len(images), 64):
            pixels = processor(images=images[start : start + 64], do_resize=False, return_tensors="pt")
            with torch.inference_mode():
                pooled = model(pixel_values=pixels["pixel_values"].half().cuda()).pooler_output
            vectors.append(F.normalize(pooled.float(), dim=-1).cpu())
        return torch.cat(vectors) if vectors else torch.zeros(0, 768)

    report = {}
    for split, runs in bank.runs.items():
        run = runs[0]
        bank.use({"sim"}, only=[run])
        if "cases" in run:
            cases = np.array(run["cases"])
        else:  # VAL: the evaluator packs carry the cases in the same query order
            cases = np.array(L.load_packs(str(L.MINE / "packs-unified"), "val")[0]["cases"])
        full, same = run["full"].bool(), run["same"].bool()
        subject = run["subject"]
        rows_all = run["picked"].long()
        caption = run["scene"][0]  # (Q, m) sentence . global image vector
        caption = (caption - caption.median(1, keepdim=True).values).cpu()
        per = {c: {"union": [], "image": [], "caption": [], "sum": []} for c in TWO}
        counts = {c: [0, 0, 0] for c in TWO}  # queries, F, C
        for q in np.nonzero(np.isin(cases, TWO))[0]:
            sub = subject[q]
            if not ((sub == 0).any() and (sub == 1).any()):
                continue
            label = torch.where(full[q], 1, torch.where(same[q], 0, -1))
            slots = torch.nonzero(label >= 0).flatten()
            keep, crops, wholes, lab, cap = [], [], [], [], []
            for c in slots.tolist():
                good = run["good"][q, c]
                if int(good.sum()) < 2:
                    continue
                sim = run["sim"][q, c].float()  # (R, P)
                means = []
                for k in (0, 1):
                    w = (sub == k).float()[:, None]
                    means.append(((sim * w).sum(0) / w.sum()).masked_fill(~good, -9))
                j1 = int(means[0].argmax())
                j2 = int(means[1].masked_fill(torch.arange(len(good), device=good.device) == j1, -9).argmax())
                r1, r2 = int(rows_all[q, c, j1]), int(rows_all[q, c, j2])
                image = int(image_of[r1])
                name = str(ids[image])
                if name not in where:
                    continue
                pic = Image.open(where[name]).convert("RGB")
                scale_x, scale_y = pic.size[0] / float(sizes[image, 0]), pic.size[1] / float(sizes[image, 1])
                b = torch.stack((boxes[r1], boxes[r2]))
                x0, y0 = float(b[:, 0].min()) * scale_x, float(b[:, 1].min()) * scale_y
                x1, y1 = float(b[:, 2].max()) * scale_x, float(b[:, 3].max()) * scale_y
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                crops.append(letterbox(pic.crop((round(x0), round(y0), round(x1), round(y1)))))
                wholes.append(letterbox(pic))
                lab.append(int(label[c]))
                cap.append(float(caption[q, c]))
            lab = np.array(lab)
            if (lab == 1).sum() == 0 or (lab == 0).sum() == 0:
                continue
            sentence = F.normalize(run["sentence"][q].float().cpu(), dim=-1)
            u = (encode(crops) @ sentence).numpy()
            g = (encode(wholes) @ sentence).numpy()
            cap = np.array(cap)
            z = lambda v: (v - v.mean()) / (v.std() + 1e-6)  # noqa: E731
            case = cases[q]
            for name, v in (("union", u), ("image", g), ("caption", cap), ("sum", z(u) + z(g))):
                per[case][name].append(auc(v[lab == 1], v[lab == 0]))
            counts[case][0] += 1
            counts[case][1] += int((lab == 1).sum())
            counts[case][2] += int((lab == 0).sum())
        report[split] = {
            c: {
                "queries": counts[c][0], "F": counts[c][1], "C": counts[c][2],
                **{k: round(float(np.mean(v)), 4) for k, v in per[c].items() if v},
            }
            for c in TWO
        }  # fmt: skip
        print(split, json.dumps(report[split]), flush=True)
        out_path.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
