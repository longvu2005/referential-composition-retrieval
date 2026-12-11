"""E039 pilot: contextual person representation from SigLIP 2 patch tokens (diagnostic only).

The whole image is letterboxed to 256x256 exactly like the crops and passed once through
the frozen SigLIP 2 vision tower. Its 16x16 patch tokens (after the last layer and the
post layernorm, before pooling) have attended to every other patch, so a person vector
pooled from them may carry context: what the person does with respect to others.

For person j with box B_j the patch weights w_j(p) are the fraction of patch p covered by
B_j (in letterboxed coordinates). Two poolings are compared with the crop vector:
    avg   sum_p w_j(p) V_p / sum_p w_j(p)
    map   the pretrained multi-head attention pooling head of SigLIP 2 with its attention
          restricted to the person's patches (additive log w_j(p) bias), so the output lies
          in the space aligned with text - the same space as the crop vector.

Diagnostics on TRAIN and VAL queries whose candidates are in the 768-px image copy
(labels: evaluation only), all with the frozen Subject views v_k and predicted binding
(each Subject -> image person of highest mean identity similarity, the two distinct):
    fc    per-query AUC of Full Positives against right-people-wrong-condition images of
          mean_k v_k . x(j_k)
    role  two-Subject queries: fraction of Full Positives with
          sum_k v_k . x(j_k) > sum_k v_{other(k)} . x(j_k)   (roles swapped)
for x = crop body vector, avg and map contextual vectors. Also checks the box-to-patch
mapping: the coverage-weighted centre of a person's patches against the box centre.

Usage: E017_SEEDS=0 E017_BANK=/dev/shm/rcr-sigir-e022 python e039_context.py <out.json>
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
from encode_crops import MODEL, REVISION, SIZE  # noqa: E402

IMAGES = Path("/workspace/runs/rcr-context-optim-20261207/images768")
GRID, PATCH = 16, 16
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")


def letterbox_geometry(width, height):
    """Scale and offset of the production letterbox (encode_crops.letterbox)."""
    if width * SIZE[1] > height * SIZE[0]:
        resized = SIZE[0], max(1, round(height / width * SIZE[0]))
    else:
        resized = max(1, round(width / height * SIZE[1])), SIZE[1]
    offset = tuple(round((o - i) * 0.5) for o, i in zip(SIZE, resized, strict=True))
    return resized, offset


def coverage(box, scale_x, scale_y, offset):
    """Fraction of each of the 16x16 patches covered by the box (letterboxed pixels)."""
    x0, y0, x1, y1 = box
    x0, x1 = x0 * scale_x + offset[0], x1 * scale_x + offset[0]
    y0, y1 = y0 * scale_y + offset[1], y1 * scale_y + offset[1]
    edges = torch.arange(GRID + 1, dtype=torch.float64) * PATCH
    cx = (torch.minimum(edges[1:], torch.tensor(x1)) - torch.maximum(edges[:-1], torch.tensor(x0))).clamp_min(0) / PATCH
    cy = (torch.minimum(edges[1:], torch.tensor(y1)) - torch.maximum(edges[:-1], torch.tensor(y0))).clamp_min(0) / PATCH
    return (cy[:, None] * cx[None, :]).flatten().float()  # (256,), row-major like the tokens


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    d = np.asarray(pos)[:, None] - np.asarray(neg)[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def main():
    if not os.environ.get("E039_VECTORS"):
        from transformers import AutoImageProcessor, SiglipVisionModel

    out_path = Path(sys.argv[1])
    bank = L.Bank(("train", "val"))
    common = torch.load(str(L.BANK / "common.pt"), map_location="cpu")
    ids = list(common["image_ids"])
    boxes, sizes = common["boxes"].double(), common["image_sizes"].double()
    offsets = common["offsets"].long()
    cache = {}  # detection row -> (avg, map) unit vectors
    check = []
    stored_vectors = os.environ.get("E039_VECTORS")
    if stored_vectors:  # every candidate image already extracted (e039_extract.py)
        stored = torch.load(stored_vectors, map_location="cpu")
        variants = [v for v in ("avg", "map", "map_sharp", "map_core", "map_ctx") if v in stored]
        mats = {v: stored[v] for v in variants}  # fp16 (rows, 768), unit vectors
        covered_all = stored["covered"]
        scale = (256.0 / float(stored.get("size", 256))) ** 2
        area_all = stored["area_patches"] * scale if "area_patches" in stored else None
        print("extracted vectors for", int(covered_all.sum()), "people; variants", variants, flush=True)
    else:
        where = {f.stem: f for split in ("train", "val") for f in (IMAGES / split).glob("*.jpg")}
        processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
        model = SiglipVisionModel.from_pretrained(MODEL, revision=REVISION).cuda().eval()
        head = model.vision_model.head

    def encode_image(index):
        name = str(ids[index])
        a, b = int(offsets[index]), int(offsets[index + 1])
        if stored_vectors:
            return b > a and bool(covered_all[a:b].all())
        if name not in where or b <= a:
            return False
        picture = Image.open(where[name]).convert("RGB")
        # boxes are in original pixels; the 768 copy keeps the aspect ratio
        width, height = float(sizes[index, 0]), float(sizes[index, 1])
        resized, offset = letterbox_geometry(width, height)
        canvas = Image.new("RGB", SIZE)
        canvas.paste(picture.resize(resized, Image.Resampling.BICUBIC), offset)
        pixels = processor(images=[canvas], do_resize=False, return_tensors="pt")["pixel_values"].cuda()
        with torch.inference_mode():
            output = model(pixel_values=pixels)
            tokens = output.last_hidden_state[0].float()  # (256, 768)
            if not check:  # parity: the unmasked head must reproduce SigLIP's pooled output
                plain = head.attention(head.probe, tokens[None], tokens[None], need_weights=False)[0]
                plain = (plain + head.mlp(head.layernorm(plain)))[:, 0]
                gap = float((plain - output.pooler_output.float()).abs().max())
                print("MAP head parity (max abs gap):", gap, flush=True)
                assert gap < 1e-3, gap
            weights = torch.stack(
                [coverage(boxes[r].tolist(), resized[0] / width, resized[1] / height, offset) for r in range(a, b)]
            ).cuda()  # (people, 256)
            avg = (weights @ tokens) / weights.sum(-1, keepdim=True).clamp_min(1e-6)
            bias = torch.where(weights > 0, weights.clamp_min(1e-6).log(), torch.full_like(weights, -1e4))
            people = weights.shape[0]
            probe = head.probe.expand(people, -1, -1)
            mask = bias[:, None, :].repeat_interleave(head.attention.num_heads, 0)  # (people*heads, 1, 256)
            hidden = head.attention(probe, tokens[None].expand(people, -1, -1), tokens[None].expand(people, -1, -1),
                                    attn_mask=mask, need_weights=False)[0]
            hidden = hidden + head.mlp(head.layernorm(hidden))
            mapped = hidden[:, 0]
            grid = torch.arange(GRID, device=weights.device, dtype=torch.float32) * PATCH + PATCH / 2
            gx, gy = grid.repeat(GRID), grid.repeat_interleave(GRID)
            centre = torch.stack(((weights * gx).sum(-1), (weights * gy).sum(-1)), -1) / weights.sum(-1, keepdim=True).clamp_min(1e-6)
        for k, r in enumerate(range(a, b)):
            cache[r] = (F.normalize(avg[k], dim=-1).cpu(), F.normalize(mapped[k], dim=-1).cpu())
            box = boxes[r]
            bx = (float(box[0] + box[2]) / 2) * resized[0] / width + offset[0]
            by = (float(box[1] + box[3]) / 2) * resized[1] / height + offset[1]
            if weights[k].sum() > 0:
                check.append(abs(float(centre[k, 0]) - bx) + abs(float(centre[k, 1]) - by))
        return True

    report = {}
    for split, runs in bank.runs.items():
        run = runs[0]
        bank.use({"sim"}, only=[run])
        if "cases" in run:
            cases = np.array(run["cases"])
        else:
            cases = np.array(L.load_packs(str(L.MINE / "packs-unified"), "val")[0]["cases"])
        full, same = run["full"].bool(), run["same"].bool()
        subject, view = run["subject"], run["view"]
        rows_all, cand = run["picked"].long(), run["cand"].long()
        names = ["crop"] + (variants if stored_vectors else ["avg", "map"])
        stats = {c: {"fc": {n: [] for n in names}, "role": {n: [] for n in names}} for c in CASES}
        bins = (0.0, 4.0, 16.0, 64.0, float("inf"))  # person area in patches (256-px scale)
        pairs = {n: [[0, 0] for _ in bins[:-1]] for n in names}  # correct, total per bin
        done = {}
        for q in range(len(cases)):
            label = torch.where(full[q], 1, torch.where(same[q], 0, -1))
            slots = torch.nonzero(label >= 0).flatten().tolist()
            if not slots or not full[q].any():
                continue
            ks = [k for k in (0, 1) if (subject[q] == k).any()]
            if not ks:  # no grounded member: nothing to read
                continue
            scores = {n: [] for n in names}
            swapped = {n: [] for n in names}
            labels, areas = [], []
            for c in slots:
                image = int(cand[q, c])
                if image not in done:
                    done[image] = encode_image(image)
                if not done[image]:
                    continue
                good = run["good"][q, c]
                sim = run["sim"][q, c].float()
                chosen = []
                for k in ks:
                    w = (subject[q] == k).float()[:, None]
                    mean = ((sim * w).sum(0) / w.sum()).masked_fill(~good, -9)
                    for j in chosen:
                        mean[j] = -9
                    chosen.append(int(mean.argmax()))
                rows = [int(rows_all[q, c, j]) for j in chosen]
                if stored_vectors and not all(bool(covered_all[r]) for r in rows):
                    continue
                if not stored_vectors and any(r not in cache for r in rows):
                    continue
                vk = [F.normalize(view[q][subject[q] == k][0].float().cpu(), dim=-1) for k in ks]
                for name in scores:
                    if name == "crop":
                        vecs = [F.normalize(bank.body[r].float().cpu(), dim=-1) for r in rows]
                    elif stored_vectors:
                        vecs = [mats[name][r].float() for r in rows]
                    else:
                        vecs = [cache[r][0 if name == "avg" else 1] for r in rows]
                    scores[name].append(float(sum(v @ x for v, x in zip(vk, vecs)) / len(vk)))
                    if len(ks) == 2:
                        swapped[name].append(float((vk[1] @ vecs[0] + vk[0] @ vecs[1]) / 2))
                labels.append(int(label[c]))
                areas.append(min(float(area_all[r]) for r in rows) if area_all is not None else 0.0)
            labels, areas = np.array(labels), np.array(areas)
            if not len(labels):
                continue
            for name in scores:
                v = np.array(scores[name])
                a_ = auc(v[labels == 1], v[labels == 0])
                if a_ is not None:
                    stats[cases[q]]["fc"][name].append(a_)
                if len(ks) == 2 and (labels == 1).any():
                    sw = np.array(swapped[name])
                    pos = labels == 1
                    stats[cases[q]]["role"][name].append(float(((v[pos] > sw[pos]) + 0.5 * (v[pos] == sw[pos])).mean()))
                if area_all is not None and (labels == 1).any() and (labels == 0).any():
                    fi, ci = np.nonzero(labels == 1)[0], np.nonzero(labels == 0)[0]
                    small = np.minimum(areas[fi][:, None], areas[ci][None, :])
                    good_pair = (v[fi][:, None] > v[ci][None, :]) + 0.5 * (v[fi][:, None] == v[ci][None, :])
                    for k in range(len(bins) - 1):
                        sel = (small >= bins[k]) & (small < bins[k + 1])
                        pairs[name][k][0] += float(good_pair[sel].sum())
                        pairs[name][k][1] += int(sel.sum())
        report[split] = {
            c: {kind: {name: (round(float(np.mean(x)), 4), len(x)) for name, x in d.items() if x} for kind, d in stats[c].items()}
            for c in CASES
        }
        report[split]["box_to_patch_centre_error_px"] = round(float(np.mean(check)), 2) if check else None
        if area_all is not None:  # F-against-C pair accuracy by the smaller bound person's area
            report[split]["pairs_by_area"] = {
                f"{bins[k]:g}-{bins[k + 1]:g}": {n: (round(pairs[n][k][0] / max(1, pairs[n][k][1]), 4), pairs[n][k][1]) for n in names}
                for k in range(len(bins) - 1)
            }
        print(split, json.dumps(report[split]), flush=True)
        out_path.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
