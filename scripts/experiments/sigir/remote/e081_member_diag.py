"""E081: learned soft membership of a saved SSM scorer (last fold) on TRAIN, by case (CPU; labels only to score).
usage: e081_member_diag.py ARM [out.json]"""
import json, math, os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

MINE = Path("/workspace/runs/rcr-sigir-20261208")
BANK = Path(os.environ.get("E017_BANK", "/dev/shm/rcr-sigir-e054"))
STORE = Path(os.environ.get("E017_STORE", str(MINE / "e017x/per-query/rcr-sigir-e054")))


def main():
    arm = sys.argv[1]
    st = torch.load(str(STORE / f"{arm}.scorer.pt"), map_location="cpu")
    crop = torch.load(str(MINE / "crops-train-val/index.pt"), map_location="cpu")
    common = torch.load(str(BANK / "common.pt"), map_location="cpu")
    valid = common["head_valid"].bool()
    body = F.normalize(crop["body"].float(), dim=-1)
    head = torch.where(valid[:, None], F.normalize(crop["head"].float(), dim=-1), body)
    g = torch.load(str(MINE / "e053_ground.pt"), map_location="cpu")
    raw = torch.load(str(BANK / "bank-0.pt"), map_location="cpu", weights_only=False, mmap=True)["train"]
    cases = np.array(raw["cases"])
    W = int(g["width"])
    rows = (g["first"][:, None] + torch.arange(W)[None])
    alive = torch.arange(W)[None] < g["count"][:, None]
    rows = rows.masked_fill(~alive, 0)
    refs, sub = raw["refs"].long(), raw["ref_subject"].long()
    eq = (rows[:, :, None] == refs[:, None, :]) & alive[:, :, None] & (refs >= 0)[:, None, :]
    v3 = torch.stack([(eq & (sub == k)[:, None, :]).any(-1) for k in (0, 1)], 1).float()
    desc = F.normalize(g["desc"].float(), dim=-1)
    subj = g["subjects"]
    out = {"params": {k: round(float(st[k]), 3) for k in ("mb_a", "mb_c", "mb_v3", "mb_beta")},
           "L norm": round(float(st["mb_L.weight"].norm()), 4), "o norm": round(float(st["mb_o"].norm()), 4) if "mb_o" in st else None}
    P = []
    for lo in range(0, len(rows), 256):
        r = rows[lo:lo + 256]
        b, h, d = body[r], head[r], desc[lo:lo + 256]
        cb, ch = torch.einsum("bkd,bwd->bkw", d, b), torch.einsum("bkd,bwd->bkw", d, h)
        code = b @ st["mb_Vb.weight"].T + h @ st["mb_Vh.weight"].T
        res = torch.einsum("bkr,bwr->bkw", d @ st["mb_L.weight"].T, code)
        mu = st["mb_v3"] * v3[lo:lo + 256] + st["mb_a"] * cb + st["mb_c"] * ch + res
        if "mb_o" in st:
            mu = mu + (1 - v3[lo:lo + 256]) * (d @ st["mb_o"])[:, :, None]
        val = subj[lo:lo + 256][:, :, None] & alive[lo:lo + 256][:, None, :]
        mu = mu.masked_fill(~val, float("-inf"))
        p = torch.softmax(torch.cat((st["mb_beta"].expand(len(r), 1, W), mu), 1), 1)[:, 1:] * val
        P.append(p)
    p = torch.cat(P)
    keep = p > 0.05
    gold, usable = g["gold"].float(), g["usable"]
    for case in ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL"):
        u = torch.from_numpy(cases == case) & subj.any(1)
        pu, ku, vu = p[u], keep[u], v3[u]
        mass = (pu * ku).flatten(1).sum(1)
        extra = (pu * ku * (1 - vu)).flatten(1).sum(1) / mass.clamp_min(1e-6)
        uu = torch.from_numpy(cases == case) & usable
        pg, gg, kg = p[uu], gold[uu], keep[uu]
        wm = (pg * kg)
        row = {"columns kept": round(float(ku.flatten(1).sum(1).float().mean()), 2),
               "v3 columns": round(float(vu.flatten(1).sum(1).mean()), 2),
               "weight share off v3": round(float(extra.mean()), 3),
               "p v3 members": round(float(pu[vu > 0].mean()), 3),
               "weight share on gold (usable)": round(float(((wm * gg).flatten(1).sum(1) / wm.flatten(1).sum(1).clamp_min(1e-6)).mean()), 3),
               "gold recovered off v3 (p>0.5)": round(float(((pg > 0.5) & (gg > 0) & (v3[uu] == 0)).flatten(1).sum(1).float().mean()), 3),
               "gold missed by v3": round(float(((gg > 0) & (v3[uu] == 0)).flatten(1).sum(1).float().mean()), 3)}
        out[case] = row
    text = json.dumps(out, indent=1)
    print(text)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text)


if __name__ == "__main__":
    main()
