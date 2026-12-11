"""E066: anatomy of the AP that G-core loses on TRAIN held-out scores (diagnostic, no selection).

Candidates in the Top-500 split into positives (full), identity-complete negatives (same & ~full:
right people, wrong condition / role / relation) and identity-wrong negatives (~same). AP is
recomputed with each negative type removed (oracle-ID removes identity-wrong ones, oracle-cond
removes identity-complete ones, both = the recall ceiling of the Top-500). Per query, averaged over
the two D seeds; album bootstrap CI. Also: at the first positive, which negatives outrank it.

Usage: python e066_anatomy.py <held.pt> <bank dir> <out.json>
"""

import json
import sys

import numpy as np
import torch

CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")


def ap(scores, full, keep, total):
    """AP over kept candidates (sorted by score), normalised by all positives of the query."""
    s = scores.masked_fill(~keep, -1e9)
    order = s.argsort(dim=1, descending=True, stable=True)
    k = keep.gather(1, order).double()
    hit = full.gather(1, order).double() * k
    rank = k.cumsum(1).clamp_min(1)
    return ((hit.cumsum(1) / rank * hit).sum(1) / total.double().clamp_min(1)).numpy()


def outrank(scores, full, same):
    """Negatives scored above the best positive, split by type (queries with a positive in the Top-500)."""
    best = scores.masked_fill(~full, -1e9).amax(1, keepdim=True)
    above = (scores > best) & ~full
    return (above & same).sum(1).double().numpy(), (above & ~same).sum(1).double().numpy()


def boot(values, albums, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    names, idx = np.unique(albums, return_inverse=True)
    sums = np.bincount(idx, values, len(names))
    counts = np.bincount(idx, None, len(names))
    draws = rng.integers(0, len(names), (reps, len(names)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return [round(100 * float(values.mean()), 2), round(100 * float(np.percentile(means, 2.5)), 2),
            round(100 * float(np.percentile(means, 97.5)), 2)]


def main():
    held = torch.load(sys.argv[1], map_location="cpu")
    rows = []
    for seed, scores in zip((0, 21), held):
        raw = torch.load(f"{sys.argv[2]}/bank-{seed}.pt", map_location="cpu", weights_only=False)["train"]
        full, same, total = raw["full"].bool(), raw["same"].bool(), raw["total"].float()
        scores = scores.float()
        everything = torch.ones_like(full)
        hit_ok = full.any(1).numpy()
        n_same, n_wrong = outrank(scores, full, same)
        rows.append({
            "base": ap(scores, full, everything, total),
            "oracle_id": ap(scores, full, full | same, total),
            "oracle_cond": ap(scores, full, full | ~same, total),
            "ceiling": ap(scores, full, full, total),
            "pos_not_same": (full & ~same).sum(1).double().numpy() / full.sum(1).clamp_min(1).double().numpy(),
            "same_neg_top": n_same, "wrong_neg_top": n_wrong, "has_pos": hit_ok,
        })
        cases, albums = np.array(raw["cases"]), np.array(raw["albums"])
    mean = {k: np.mean([r[k] for r in rows], 0) for k in rows[0]}
    out = {}
    for case in ("ALL",) + CASES:
        m = np.ones(len(cases), bool) if case == "ALL" else cases == case
        a = albums[m]
        base = mean["base"][m]
        o = {"n": int(m.sum()), "base": boot(base, a),
             "gain_oracle_id": boot(mean["oracle_id"][m] - base, a),
             "gain_oracle_cond": boot(mean["oracle_cond"][m] - base, a),
             "gain_both (ceiling)": boot(mean["ceiling"][m] - base, a),
             "ceiling": boot(mean["ceiling"][m], a),
             "positives_not_identity_complete": round(float(mean["pos_not_same"][m].mean()), 4)}
        h = mean["has_pos"][m] > 0
        s, w = mean["same_neg_top"][m][h], mean["wrong_neg_top"][m][h]
        o["above_first_positive"] = {
            "identity_complete_mean": round(float(s.mean()), 2), "identity_wrong_mean": round(float(w.mean()), 2),
            "share_identity_complete": round(float(s.sum() / max(s.sum() + w.sum(), 1e-9)), 3),
            "queries_top1_correct": round(float(((s + w) == 0).mean()), 3),
            "queries_only_identity_complete_above": round(float(((s > 0) & (w == 0)).mean()), 3),
            "queries_only_identity_wrong_above": round(float(((w > 0) & (s == 0)).mean()), 3)}
        out[case] = o
        print(case, json.dumps(o), flush=True)
    json.dump(out, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
