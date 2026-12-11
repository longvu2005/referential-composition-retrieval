"""E081-D: query-side membership vs annotation (TRAIN labels, diagnosis only; no fit).

For every TRAIN query with full annotation (e053_ground.pt): the bank's hard member set per Subject against the
annotated set (exact / recall / precision / sizes), and the stored per-query Full AP of given arms split by whether
the member sets are exactly right. usage: e081_membership_diag.py ARM1,ARM2,... [out.json]
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

MINE = Path("/workspace/runs/rcr-sigir-20261208")
BANK = Path(os.environ.get("E017_BANK", "/dev/shm/rcr-sigir-e054"))
STORE = Path(os.environ.get("E017_STORE", str(MINE / "e017x/per-query/rcr-sigir-e054")))
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")


def main():
    arms = sys.argv[1].split(",")
    g = torch.load(str(MINE / "e053_ground.pt"), map_location="cpu")
    raw = torch.load(str(BANK / "bank-0.pt"), map_location="cpu", weights_only=False, mmap=True)["train"]
    if list(raw["sample_ids"]) != list(g["sample_ids"]):
        raise SystemExit("ground file not in bank order")
    cases = np.array(raw["cases"])
    refs, sub = raw["refs_all"].long(), raw["ref_subject_all"].long()
    first, count, gold, usable, subjects = g["first"], g["count"], g["gold"], g["usable"], g["subjects"]
    Q = len(cases)
    exact = np.zeros(Q, bool)
    rec, prec, ngold, npred = (np.full(Q, np.nan) for _ in range(4))
    for q in range(Q):
        if not usable[q]:
            continue
        ok, tp, gp, pp = True, 0, 0, 0
        for k in range(2):
            if not subjects[q, k]:
                continue
            G = set((first[q] + torch.nonzero(gold[q, k, : count[q]]).flatten()).tolist())
            P = set(refs[q][(sub[q] == k) & (refs[q] >= 0)].tolist())
            ok &= G == P
            tp, gp, pp = tp + len(G & P), gp + len(G), pp + len(P)
        exact[q], rec[q], prec[q] = ok, tp / max(gp, 1), tp / max(pp, 1) if pp else 0.0
        ngold[q], npred[q] = gp, pp
    ap = {a: np.load(STORE / f"{a}.npz")["full_ap"] for a in arms}
    out = {}
    for case in CASES:
        u = (cases == case) & usable.numpy()
        row = {"n_usable": int(u.sum()), "n_case": int((cases == case).sum()), "exact": round(float(exact[u].mean()), 3),
               "recall": round(float(np.nanmean(rec[u])), 3), "precision": round(float(np.nanmean(prec[u])), 3),
               "gold size": round(float(np.nanmean(ngold[u])), 2), "pred size": round(float(np.nanmean(npred[u])), 2),
               "under (pred<gold)": round(float((npred[u] < ngold[u]).mean()), 3),
               "over (pred>gold)": round(float((npred[u] > ngold[u]).mean()), 3)}  # fmt: skip
        for a, v in ap.items():
            row[f"AP {a} exact/wrong"] = [round(100 * float(v[u & exact].mean()), 2), round(100 * float(v[u & ~exact].mean()), 2)]
            # AP mass lost on wrongly grounded queries: share of the case's (100 - AP) deficit
            deficit = (1 - v[cases == case]).sum()
            row[f"deficit share wrong {a}"] = round(float((1 - v[u & ~exact]).sum() / deficit), 3)
        out[case] = row
    text = json.dumps(out, indent=1)
    print(text)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text)


if __name__ == "__main__":
    main()
