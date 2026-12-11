"""E089 (stage 0, diagnosis only): can the frozen SigLIP 2 read a role-bound condition once the roles are marked in the image?

Same queries, candidates and identity-only pair binding as E031 (DUAL, RELATIONAL; Full Positives F against
right-people-wrong-condition images C; TRAIN; 768-px copies). For each candidate the bound person of Subject 1 gets a red
box and that of Subject 2 a blue box (outline on the image, then letterbox); the condition sentence (public query text)
has "Subject 1/2" (the dataset's fixed placeholders) replaced by "the person in the red/blue box". Per query AUC of F vs C:
    mark       marked image . marked sentence
    swap       colours exchanged on the image (roles swapped) . marked sentence   (role control)
    plain      unmarked image . sentence with "a person / another person"
    sent       unmarked image . the system's sentence vector (E031 baseline)
and role sensitivity: share of F (and of C) whose mark score beats swap. Labels: diagnosis only.

Usage: E017_SEEDS=0 E017_BANK=/dev/shm/rcr-sigir-e022 python e089_marks.py <conditions.json> <out.json>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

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
    from transformers import AutoImageProcessor, AutoTokenizer, SiglipTextModel, SiglipVisionModel

    conditions = json.loads(Path(sys.argv[1]).read_text())
    out_path = Path(sys.argv[2])
    bank = L.Bank(("train",))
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
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    text_model = SiglipTextModel.from_pretrained(MODEL, revision=REVISION).half().cuda().eval()

    def encode_text(texts):
        tokens = tokenizer([t.lower() for t in texts], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            pooled = text_model(input_ids=tokens["input_ids"].cuda()).pooler_output
        return F.normalize(pooled.float(), dim=-1).cpu()

    def marked(pic, b1, b2):
        pic = pic.copy()
        draw = ImageDraw.Draw(pic)
        width = max(2, round(0.008 * max(pic.size)))
        for box, colour in ((b1, (255, 0, 0)), (b2, (0, 0, 255))):
            draw.rectangle([round(v) for v in box], outline=colour, width=width)
        return letterbox(pic)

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
        if split != "train":  # TRAIN only (diagnosis); VAL is not read
            continue
        run = runs[0]
        bank.use({"sim"}, only=[run])
        if "cases" in run:
            cases = np.array(run["cases"])
        else:  # VAL: the evaluator packs carry the cases in the same query order
            cases = np.array(L.load_packs(str(L.MINE / "packs-unified"), "val")[0]["cases"])
        full, same = run["full"].bool(), run["same"].bool()
        subject = run["subject"]
        rows_all = run["picked"].long()
        per = {c: {"mark": [], "swap": [], "plain": [], "sent": [], "role_F": [], "role_C": []} for c in TWO}
        counts = {c: [0, 0, 0] for c in TWO}  # queries, F, C
        for q in np.nonzero(np.isin(cases, TWO))[0]:
            sub = subject[q]
            if not ((sub == 0).any() and (sub == 1).any()):
                continue
            label = torch.where(full[q], 1, torch.where(same[q], 0, -1))
            slots = torch.nonzero(label >= 0).flatten()
            sid = run["sample_ids"][q]
            if sid not in conditions:
                continue
            keep, marks, swaps, wholes, lab = [], [], [], [], []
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
                b1 = [float(boxes[r1, 0]) * scale_x, float(boxes[r1, 1]) * scale_y, float(boxes[r1, 2]) * scale_x, float(boxes[r1, 3]) * scale_y]
                b2 = [float(boxes[r2, 0]) * scale_x, float(boxes[r2, 1]) * scale_y, float(boxes[r2, 2]) * scale_x, float(boxes[r2, 3]) * scale_y]
                marks.append(marked(pic, b1, b2))
                swaps.append(marked(pic, b2, b1))
                wholes.append(letterbox(pic))
                lab.append(int(label[c]))
            lab = np.array(lab)
            if (lab == 1).sum() == 0 or (lab == 0).sum() == 0:
                continue
            sentence = F.normalize(run["sentence"][q].float().cpu(), dim=-1)
            cond = conditions[sid]
            t_mark, t_plain = encode_text([
                cond.replace("Subject 1", "the person in the red box").replace("Subject 2", "the person in the blue box"),
                cond.replace("Subject 1", "a person").replace("Subject 2", "another person")])
            vm, vs, vw = encode(marks), encode(swaps), encode(wholes)
            mark, swap = (vm @ t_mark).numpy(), (vs @ t_mark).numpy()
            plain, sent = (vw @ t_plain).numpy(), (vw @ sentence).numpy()
            case = cases[q]
            for name, v in (("mark", mark), ("swap", swap), ("plain", plain), ("sent", sent)):
                per[case][name].append(auc(v[lab == 1], v[lab == 0]))
            per[case]["role_F"].append(float((mark > swap)[lab == 1].mean()))
            per[case]["role_C"].append(float((mark > swap)[lab == 0].mean()))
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
