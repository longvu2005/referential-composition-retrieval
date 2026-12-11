"""E070 (APSI): query-independent low-rank patch cache, and the E070-F fidelity check.

Same frozen SigLIP 2 (base-patch16-256) and letterboxed TRAIN/VAL candidate images as E058/E061.
u_p is the exact single-patch MAP-head output (unit length, parity checked). Every inner product
the APSI operator takes with a patch (Subject view, reader-projected view, person crop) is taken
in an R-dim basis P: u_p ~ P z_p, z_p = P^T u_p. The cache holds z (images, 256, R) fp16: no query
dependence, shared by every query, fold and arm (the E058 maps were 4.7 GB per bank and query-bound).

Bases (fitted on TRAIN only, pre-registered in APSI_DESIGN.md / RESEARCH_LOG section 13):
  patch  top-R eigenvectors of the uncentred patch Gram (E061's basis)
  text   top-R eigenvectors of the TRAIN Subject/sentence views' Gram
  joint  top-R eigenvectors of the trace-normalised sum of the patch, view and crop Grams
Fidelity on 300 TRAIN queries x 100 of their Top-500 candidates (s = v . u with v the Subject views):
  global Pearson, mean within-image Pearson over the 256 (and 8x8-pooled 64) patches, top-1 patch agreement;
  and the person-patch affinity f . u. Rule (fixed before reading): the basis with the highest mean
  within-image Pearson at R = 64; then the smallest R in (32, 64, 128) whose within-image and global
  Pearson both reach 0.95 (128 if none).

Usage: E017_BANK=... E017_VIEWS=... python e070_extract.py <lb256 dir> <crop index.pt> <out.pt> <report.json>
"""

import json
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

RANKS = (16, 32, 64, 128)


def top_basis(gram, rank):
    energy, vectors = torch.linalg.eigh(gram.double())  # ascending
    return vectors[:, -rank:].flip(1).float().contiguous(), float(energy[-rank:].sum() / energy.sum())


def pearson_rows(a, b):
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)


def pool8(s):  # (..., 256) row-major 16x16 -> (..., 64) mean of 2x2 cells
    shape = s.shape[:-1]
    return s.reshape(*shape, 8, 2, 8, 2).mean((-3, -1)).reshape(*shape, 64)


def main():
    from transformers import AutoImageProcessor, SiglipVisionModel

    folder, crops_path, output, report_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    bank = Path(os.environ["E017_BANK"])
    views_dir = Path(os.environ["E017_VIEWS"])
    common = torch.load(str(bank / "common.pt"), map_location="cpu")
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
    torch.cuda.empty_cache()
    print("patch vectors:", tuple(units.shape), "images covered:", int((slot >= 0).sum()), "of", len(ids), flush=True)

    # TRAIN only: images of the TRAIN Top-500 lists, TRAIN queries' views, TRAIN detections' crops
    raw = torch.load(str(bank / "bank-0.pt"), map_location="cpu")["train"]
    views = F.normalize(torch.load(str(views_dir / "views.pt"), map_location="cpu")["vectors"].float(), dim=-1)
    text_map = json.loads((views_dir / "index_unified.json").read_text())
    texts = torch.tensor([text_map.get(s, -1) for s in raw["sample_ids"]])
    cand = raw["cand"].long()
    train_images = torch.unique(cand.flatten())
    train_slots = slot[train_images]
    train_slots = train_slots[train_slots >= 0]
    g = torch.Generator().manual_seed(0)
    pick = train_slots[torch.randint(len(train_slots), (4000,), generator=g)]
    patch_sample = units[pick].reshape(-1, 768)[torch.randperm(4000 * 256, generator=g)[:400000]].float()
    view_sample = views[texts[texts >= 0]][:, :3].reshape(-1, 768)
    view_sample = view_sample[view_sample.norm(dim=-1) > 0.5]
    dets = torch.cat([torch.arange(int(offsets[i]), int(offsets[i + 1])) for i in train_images[:6000].tolist()])
    crop_sample = body[dets[torch.randperm(len(dets), generator=g)[:100000]]]
    grams = {name: (x.double().T @ x.double()) for name, x in (("patch", patch_sample), ("text", view_sample), ("crop", crop_sample))}
    joint = sum(gm / torch.trace(gm) for gm in grams.values())
    bases = {"patch": grams["patch"], "text": grams["text"], "joint": joint}
    del patch_sample

    # fidelity sample: 300 TRAIN queries (with views) x 100 candidates of their Top-500
    rows = torch.nonzero(texts >= 0).flatten()
    rows = rows[torch.randperm(len(rows), generator=g)[:300]]
    exact, approx = [], {}
    fidelity = {}
    force = os.environ.get("E070_FORCE")  # "basis:rank": rebuild the cache with a recorded choice, no fidelity pass
    if force:
        bases = {force.split(":")[0]: bases[force.split(":")[0]]}
    sel = [] if force else [(int(q), cand[q][torch.randperm(500, generator=g)[:100]]) for q in rows]
    sel = [(q, c[slot[c] >= 0]) for q, c in sel]
    for name, gram in ({} if force else bases).items():
        fidelity[name] = {}
        for rank in RANKS:
            P, kept = top_basis(gram, rank)
            P = P.cuda()
            glob_e, glob_a, within, within8, top1, aff = [], [], [], [], [], []
            for q, c in sel:
                v = views[texts[q], :2].cuda()  # (2, 768)
                u = units[slot[c]].cuda().float()  # (n, 256, 768)
                s = torch.einsum("kd,npd->knp", v, u)
                z = u @ P
                s_r = torch.einsum("kr,npr->knp", v @ P, z)
                glob_e.append(s.flatten().cpu())
                glob_a.append(s_r.flatten().cpu())
                within.append(pearson_rows(s, s_r).flatten().cpu())
                within8.append(pearson_rows(pool8(s), pool8(s_r)).flatten().cpu())
                top1.append((s.argmax(-1) == s_r.argmax(-1)).float().flatten().cpu())
                det = torch.cat([torch.arange(int(offsets[i]), int(offsets[i + 1])) for i in c[:20].tolist()])
                if len(det):
                    owner = torch.repeat_interleave(torch.arange(min(20, len(c))), (offsets[c[:20] + 1] - offsets[c[:20]]))
                    f = body[det].cuda()
                    a = (f[:, None] * u[owner.cuda()]).sum(-1)
                    a_r = ((f @ P)[:, None] * z[owner.cuda()]).sum(-1)
                    aff.append(pearson_rows(a, a_r).cpu())
            ge, ga = torch.cat(glob_e), torch.cat(glob_a)
            fidelity[name][rank] = {
                "energy": round(kept, 4),
                "global_pearson": round(float(pearson_rows(ge[None], ga[None])[0]), 4),
                "within_image_pearson": round(float(torch.cat(within).nanmean()), 4),
                "within_image_pearson_8x8": round(float(torch.cat(within8).nanmean()), 4),
                "top1_patch_agreement": round(float(torch.cat(top1).mean()), 4),
                "affinity_within_pearson": round(float(torch.cat(aff).nanmean()), 4) if aff else None,
            }
            print(name, rank, fidelity[name][rank], flush=True)
    if force:
        best, rank = force.split(":")[0], int(force.split(":")[1])
    else:
        best = max(bases, key=lambda n: fidelity[n][64]["within_image_pearson"])
        rank = next((r for r in (32, 64, 128) if fidelity[best][r]["within_image_pearson"] >= 0.95
                     and fidelity[best][r]["global_pearson"] >= 0.95), 128)  # fmt: skip
    print("chosen basis", best, "rank", rank, flush=True)
    P, kept = top_basis(bases[best], rank)
    z = torch.zeros(units.shape[0], 256, rank, dtype=torch.float16)
    for lo in range(0, units.shape[0], 512):
        z[lo : lo + 512] = (units[lo : lo + 512].float() @ P).half()
    torch.save({"z": z, "slot": slot, "basis": P, "basis_name": best, "energy": kept}, output)
    if not force:
        Path(report_path).write_text(json.dumps({"fidelity": fidelity, "chosen": {"basis": best, "rank": rank}}, indent=1))
    print("done", tuple(z.shape), flush=True)


if __name__ == "__main__":
    main()
