"""E087: how much does retrieval use binding? (CPU; stored held-out TRAIN scores and probe counterfactuals)
usage: e087_binding_use.py NAME[,NAME2] [out.json]   (NAME.held.pt / .moved.pt / .swapped.pt, lists over D seeds)
Per case: AP(held) - AP(moved) [binding destroyed everywhere], AP(held) - AP(swapped) [roles swapped], effect size of the
counterfactual on positives in noise units, share of eligible positives whose order vs identity-complete negatives changes,
learned-term share of the within-query score variance, AUC(positive vs identity-complete negative) of base and final score."""
import json, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from fusion_fit2 import paired_ci  # noqa: E402

STORE = Path(os.environ.get("E017_STORE", "/workspace/runs/rcr-sigir-20261208/e017x/per-query/rcr-sigir-e054"))
BANK = Path(os.environ.get("E017_BANK", "/dev/shm/rcr-sigir-e054"))
SEEDS = (0, 21)
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")


def full_ap(scores, full, total):
    order = scores.argsort(dim=1, descending=True, stable=True)
    hit = full.gather(1, order).double()
    rank = torch.arange(1, hit.shape[1] + 1, dtype=torch.double)
    return ((hit.cumsum(1) / rank * hit).sum(1) / total.double().clamp_min(1)).numpy()


def auc(scores, pos, neg):
    """Per-query AUC of positives over negatives (NaN without both)."""
    out = np.full(len(scores), np.nan)
    for q in range(len(scores)):
        p, n = scores[q][pos[q]], scores[q][neg[q]]
        if len(p) and len(n):
            out[q] = float(((p[:, None] > n[None]).float() + 0.5 * (p[:, None] == n[None]).float()).mean())
    return out


def main():
    names = sys.argv[1].split(",")
    banks = [torch.load(str(BANK / f"bank-{s}.pt"), map_location="cpu", weights_only=False, mmap=True)["train"] for s in SEEDS]
    cases, albums = np.array(banks[0]["cases"]), np.array(banks[0]["albums"])
    out = {}
    for name in names:
        d = {t: torch.load(str(STORE / f"{name}.{t}.pt"), map_location="cpu") for t in ("held", "moved", "swapped")}
        rows = {k: [] for k in ("ap", "ap_moved", "ap_swapped", "effect", "flip", "term_share", "auc_final", "auc_base")}
        for i, bank in enumerate(banks):
            full, same, total = bank["full"].bool(), bank["same"].bool(), bank["total"].float()
            base = bank["base"].float()
            h, mv, sw = (d[t][i].float() for t in ("held", "moved", "swapped"))
            rows["ap"].append(full_ap(h, full, total))
            rows["ap_moved"].append(full_ap(mv, full, total))
            rows["ap_swapped"].append(full_ap(sw, full, total))
            ic = same & ~full
            many = bank["count"].long() >= 2
            elig = full & many
            noise = h.std(1, keepdim=True).clamp_min(1e-6)
            eff = ((h - mv) / noise).masked_fill(~elig, float("nan"))
            rows["effect"].append(np.nanmedian(eff.numpy(), 1))
            # order vs identity-complete negatives: number of IC negatives above each eligible positive, held vs moved
            above_h = ((h[:, None, :] > h[:, :, None]) & ic[:, None, :]).sum(-1)
            above_m = ((mv[:, None, :] > mv[:, :, None]) & ic[:, None, :]).sum(-1)
            flip = ((above_h != above_m) & elig).sum(1).float() / elig.sum(1).clamp_min(1).float()
            rows["flip"].append(torch.where(elig.any(1), flip, torch.full_like(flip, float("nan"))).numpy())
            term = h - base
            rows["term_share"].append((term.var(1) / h.var(1).clamp_min(1e-12)).numpy())
            rows["auc_final"].append(auc(h, full, ic))
            rows["auc_base"].append(auc(base, full, ic))
        r = {k: np.nanmean(np.stack(v), 0) for k, v in rows.items()}
        res = {}
        for case in ("ALL",) + CASES:
            u = np.ones(len(cases), bool) if case == "ALL" else cases == case
            row = {"AP": round(100 * float(r["ap"][u].mean()), 2),
                   "AP lost when condition moved (binding used)": paired_ci(r["ap"][u] - r["ap_moved"][u], albums[u]),
                   "AP lost when roles swapped": paired_ci(r["ap"][u] - r["ap_swapped"][u], albums[u]),
                   "median effect on positives (score sd units)": round(float(np.nanmedian(r["effect"][u])), 4),
                   "share of positives whose order vs IC negatives changes": round(float(np.nanmean(r["flip"][u])), 4),
                   "learned-term share of score variance": round(float(np.nanmean(r["term_share"][u])), 3),
                   "AUC pos vs IC: base / final": [round(float(np.nanmean(r["auc_base"][u])), 4), round(float(np.nanmean(r["auc_final"][u])), 4)]}  # fmt: skip
            res[case] = row
        out[name] = res
        out[name + "_perquery"] = {k: v.tolist() for k, v in r.items() if k in ("ap", "ap_moved", "ap_swapped")}
    if len(names) == 2:  # does the second model use binding more than the first?
        a, b = (np.array(out[n + "_perquery"]["ap"]) - np.array(out[n + "_perquery"]["ap_moved"]) for n in names)
        out["binding use: second - first"] = {c: paired_ci((b - a)[cases == c] if c != "ALL" else b - a, albums[cases == c] if c != "ALL" else albums)
                                              for c in ("ALL",) + CASES}  # fmt: skip
    for n in names:
        del out[n + "_perquery"]
    text = json.dumps(out, indent=1)
    print(text)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text)


if __name__ == "__main__":
    main()
