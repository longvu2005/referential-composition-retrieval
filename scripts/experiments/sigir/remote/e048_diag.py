"""E048a diagnostic: context extent against identity binding, zero-shot (labels: evaluation only).

Reads the vectors of e048_extract.py (E039_VECTORS) and the bank (v3), and for TRAIN and VAL queries
with frozen Subject views v_k and predicted binding (each Subject -> image person of highest mean
identity similarity, distinct people, as in E039) measures for every variant x (plus the crop):
    fc      per-query AUC of Full Positives against right-people-wrong-condition images of
            mean_k v_k . x(j_k)
    role    two-Subject queries: fraction of Full Positives whose score drops when the two Subject
            views are swapped
    anchor  fraction of (Full Positive, Subject, other person j' of the same image) where
            v_k . x(j_k) > v_k . x(j') : does the evidence still depend on *which* person it is
            anchored on? 0.5 means the anchor is ignored (the global vector, by construction)
    adapt   split-half adaptivity: candidates of a query are split in two halves (fixed seed); the
            variant with the best AUC on one half is scored on the other (both directions). Compared
            with every fixed variant on the same halves. adapt - best fixed > 0 means the useful
            context extent depends on the query (its condition): headroom for a learned,
            condition-dependent attention.

Usage: E039_VECTORS=<e048.pt> E017_SEEDS=0 E017_BANK=/dev/shm/rcr-sigir-e022 python e048_diag.py <out.json>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import e017_lab as L  # noqa: E402
from e048_extract import VARIANTS  # noqa: E402

CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    d = np.asarray(pos)[:, None] - np.asarray(neg)[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def main():
    out_path = Path(sys.argv[1])
    stored = torch.load(os.environ["E039_VECTORS"], map_location="cpu")
    variants = [v for v in VARIANTS if v in stored]
    mats = {v: stored[v] for v in variants}
    covered = stored["covered"]
    bank = L.Bank(("train", "val"))
    names = ["crop"] + variants
    rng = np.random.default_rng(0)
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

        def vec(name, r):
            if name == "crop":
                return F.normalize(bank.body[r].float().cpu(), dim=-1)
            return mats[name][r].float()

        stats = {c: {k: {n: [] for n in names} for k in ("fc", "role", "anchor")} for c in CASES}
        adapt = {c: {"adapt": [], **{n: [] for n in names}} for c in CASES}
        for q in range(len(cases)):
            label = torch.where(full[q], 1, torch.where(same[q], 0, -1))
            slots = torch.nonzero(label >= 0).flatten().tolist()
            if not slots or not full[q].any():
                continue
            ks = [k for k in (0, 1) if (subject[q] == k).any()]
            if not ks:
                continue
            vk = [F.normalize(view[q][subject[q] == k][0].float().cpu(), dim=-1) for k in ks]
            scores = {n: [] for n in names}
            swapped = {n: [] for n in names}
            anchor = {n: [] for n in names}
            labels = []
            for c in slots:
                good = run["good"][q, c]
                sim = run["sim"][q, c].float()
                chosen = []
                for k in ks:
                    w = (subject[q] == k).float()[:, None]
                    mean = ((sim * w).sum(0) / w.sum()).masked_fill(~good, -9)
                    for j in chosen:
                        mean[j] = -9
                    chosen.append(int(mean.argmax()))
                people = [int(rows_all[q, c, j]) for j in range(good.shape[0]) if bool(good[j])]
                rows = [int(rows_all[q, c, j]) for j in chosen]
                if not all(bool(covered[r]) for r in people):
                    continue
                others = [r for r in people if r not in rows]
                for name in names:
                    x = [vec(name, r) for r in rows]
                    s = [float(v @ xx) for v, xx in zip(vk, x)]
                    scores[name].append(sum(s) / len(s))
                    if len(ks) == 2:
                        swapped[name].append(float((vk[1] @ x[0] + vk[0] @ x[1]) / 2))
                    if int(label[c]) == 1 and others:
                        for v, sk in zip(vk, s):
                            moved = np.array([float(v @ vec(name, r)) for r in others])
                            anchor[name].append(float(((sk > moved) + 0.5 * (sk == moved)).mean()))
                labels.append(int(label[c]))
            labels = np.array(labels)
            if not len(labels) or not (labels == 1).any() or not (labels == 0).any():
                continue
            case = cases[q]
            for name in names:
                v = np.array(scores[name])
                stats[case]["fc"][name].append(auc(v[labels == 1], v[labels == 0]))
                if len(ks) == 2:
                    sw, pos = np.array(swapped[name]), labels == 1
                    stats[case]["role"][name].append(float(((v[pos] > sw[pos]) + 0.5 * (v[pos] == sw[pos])).mean()))
                if anchor[name]:
                    stats[case]["anchor"][name].append(float(np.mean(anchor[name])))
            # split-half adaptivity
            half = rng.permutation(len(labels)) % 2 == 0
            parts = [half, ~half]
            if all((labels[p] == 1).any() and (labels[p] == 0).any() for p in parts):
                for fit_part, test_part in ((parts[0], parts[1]), (parts[1], parts[0])):
                    test = {}
                    fit = {}
                    for name in names:
                        v = np.array(scores[name])
                        fit[name] = auc(v[fit_part & (labels == 1)], v[fit_part & (labels == 0)])
                        test[name] = auc(v[test_part & (labels == 1)], v[test_part & (labels == 0)])
                    best = max(names, key=lambda n: fit[n])
                    adapt[case]["adapt"].append(test[best])
                    for name in names:
                        adapt[case][name].append(test[name])
        rep = {}
        for c in CASES:
            rep[c] = {kind: {n: (round(float(np.mean(x)), 4), len(x)) for n, x in d.items() if x} for kind, d in stats[c].items()}
            a = adapt[c]
            if a["adapt"]:
                fixed = {n: float(np.mean(a[n])) for n in names}
                best_fixed = max(fixed, key=fixed.get)
                diffs = np.array(a["adapt"]) - np.array(a[best_fixed])
                boot = [diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(1000)]
                rep[c]["adapt"] = {
                    "adaptive": round(float(np.mean(a["adapt"])), 4),
                    "best_fixed": best_fixed,
                    "best_fixed_auc": round(fixed[best_fixed], 4),
                    "adaptive_minus_best_fixed": [round(float(diffs.mean()), 4),
                                                  round(float(np.percentile(boot, 2.5)), 4),
                                                  round(float(np.percentile(boot, 97.5)), 4)],
                    "fixed": {n: round(v, 4) for n, v in fixed.items()},
                    "halves": len(diffs),
                }  # fmt: skip
        report[split] = rep
        print(split, json.dumps(rep), flush=True)
        out_path.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
