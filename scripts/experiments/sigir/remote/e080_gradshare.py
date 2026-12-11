"""E080-D: where does the listwise loss push? Gradient share of identity-complete negatives (diagnostic, no selection).

The training loss (e042_lab.listwise) is, per positive p of a query, softplus(LSE_neg - s_p). Its gradient on a negative
n is c * softmax_neg(s)_n with c = mean_p sigmoid(LSE_neg - s_p), so the share of the push that lands on
identity-complete negatives (same & ~full: right people, wrong condition / role / relation) is
    share_ic = sum_{n in IC} softmax_neg(s)_n .
E066 measured the AP each negative type costs (oracle removal). If share_ic is well below the AP-damage share of IC
negatives, the loss under-weights exactly the confusion that limits DUAL/REL, and the factorized objective
    L = L_list + lambda * L_cond,   L_cond = softplus(log S_IC - s_p)   (only IC negatives in the denominator)
rebalances it. lambda is fixed here from TRAIN held-out scores, before any E080 training run:
    (c * share_ic + lambda * c_cond) / (c + lambda * c_cond) = damage share  ->  lambda = c (d - share) / (c_cond (1 - d)).
Scores are the dumped held-out cross-fit scores (base + term), i.e. the scale the loss sees.

Usage: python e080_gradshare.py <held.pt> <bank dir> <out.json>
"""

import json
import sys

import numpy as np
import torch

from e066_anatomy import CASES, ap, boot


def main():
    held = torch.load(sys.argv[1], map_location="cpu")
    rows = []
    for seed, scores in zip((0, 21), held):
        raw = torch.load(f"{sys.argv[2]}/bank-{seed}.pt", map_location="cpu", weights_only=False, mmap=True)["train"]
        full, same, total = raw["full"].bool(), raw["same"].bool(), raw["total"].float()
        s = scores.float().double()
        neg = ~full
        ic = same & ~full
        lse_neg = s.masked_fill(~neg, -torch.inf).logsumexp(1, keepdim=True)
        w = torch.where(neg, (s - lse_neg).exp(), torch.zeros_like(s))  # softmax over negatives
        share = (w * ic).sum(1)
        npos = full.sum(1).clamp_min(1)
        c = (torch.sigmoid(lse_neg - s) * full).sum(1) / npos  # push magnitude of the list loss
        lse_ic = s.masked_fill(~ic, -torch.inf).logsumexp(1, keepdim=True)
        c_cond = torch.where(ic.any(1), (torch.sigmoid(lse_ic - s) * full).sum(1) / npos, torch.zeros_like(c))
        everything = torch.ones_like(full)
        base = ap(scores.float(), full, everything, total)
        rows.append({
            "share_ic": share.numpy(), "c": c.numpy(), "c_cond": c_cond.numpy(),
            "frac_ic": (ic.sum(1).double() / neg.sum(1).clamp_min(1)).numpy(),
            "dmg_id": ap(scores.float(), full, full | same, total) - base,
            "dmg_ic": ap(scores.float(), full, full | ~same, total) - base,
            "valid": (full.any(1) & neg.any(1)).numpy(), "has_ic": ic.any(1).numpy(),
        })
        cases, albums = np.array(raw["cases"]), np.array(raw["albums"])
    mean = {k: np.mean([r[k] for r in rows], 0) for k in rows[0]}
    out = {}
    for case in ("ALL",) + CASES:
        m = (np.ones(len(cases), bool) if case == "ALL" else cases == case) & (mean["valid"] > 0)
        a = albums[m]
        share, c, cc = mean["share_ic"][m], mean["c"][m], mean["c_cond"][m]
        d_id, d_ic = mean["dmg_id"][m].mean(), mean["dmg_ic"][m].mean()
        damage = float(d_ic / max(d_id + d_ic, 1e-9))
        grad = float((c * share).sum() / max(c.sum(), 1e-9))  # push-weighted share over queries
        lam = float(c.sum() * (damage - grad) / max(cc.sum() * (1 - damage), 1e-9))
        o = {"n": int(m.sum()),
             "share_ic (mean over queries)": boot(share, a),
             "share_ic (push-weighted)": round(100 * grad, 2),
             "IC fraction of negatives": round(100 * float(mean["frac_ic"][m].mean()), 2),
             "AP damage: identity-wrong / identity-complete": [round(100 * float(d_id), 2), round(100 * float(d_ic), 2)],
             "damage share IC": round(100 * damage, 2),
             "mean push c / c_cond": [round(float(c.mean()), 4), round(float(cc.mean()), 4)],
             "queries with IC negatives": round(float((mean["has_ic"][m] > 0).mean()), 3),
             "lambda matching damage share": round(lam, 3)}
        out[case] = o
        print(case, json.dumps(o), flush=True)
    json.dump(out, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
