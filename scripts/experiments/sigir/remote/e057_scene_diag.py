"""E057-D: where can whole-image evidence help, and why did a learned scene term dilute DUAL?

Measurement only (TRAIN, no fitting; labels only to score). For every TRAIN query and its
Top-500, three candidate groups: Full Positives (P), right people but wrong condition
(C: Same-ID and not Full) and wrong people (W: not Same-ID). For a score s, per query:

    AUC_C(s) = P(s(P) > s(C)),   AUC_W(s) = P(s(P) > s(W))

for the raw scene score (condition sentence vs frozen SigLIP 2 global vector), for the
first stage S_D, and for the scene score with S_D regressed out within the query (what the
scene adds beyond S_D). Mean per case over queries that have both groups.

Predictions registered before running (RESEARCH_LOG, E057):
  M1 (role-blind): in DUAL the residual scene AUC_C is near 0.5 (it cannot tell the right
     condition on the right person from the same people with another assignment), while in
     IND/GROUP it is clearly above 0.5.
  M3 (redundant): the residual AUC is much closer to 0.5 than the raw AUC in every case.

Usage: E017_BANK=... E017_VIEWS=... E057_GLOBAL=... python e057_scene_diag.py <out.json>
"""

import json
import sys

import numpy as np
import torch

import e042_lab as lab


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean())


def residual(s, base):
    b = base - base.mean()
    beta = (b * (s - s.mean())).sum() / (b * b).sum().clamp_min(1e-9)
    return s - s.mean() - beta * b


def main():
    data = lab.Data(("train",))
    out = {}
    for seed, run in zip(lab.SEEDS, data.runs["train"]):
        cases = np.array(run["cases"])
        text = run["text"]
        sentence = data.views[text.clamp_min(0), 2].float()
        rows = {k: [] for k in ("scene_C", "scene_W", "base_C", "base_W", "resid_C", "resid_W", "corr")}
        case_of = []
        for q in range(len(cases)):
            if int(text[q]) < 0:
                continue
            cand = run["cand"][q]
            s = data.globe[cand].float() @ sentence[q]
            base = run["base"][q]
            full, same = run["full"][q].bool(), run["same"][q].bool()
            P, C, W = full, same & ~full, ~same
            if not P.any():
                continue
            r = residual(s, base)
            rows["scene_C"].append(auc(s[P], s[C]))
            rows["scene_W"].append(auc(s[P], s[W]))
            rows["base_C"].append(auc(base[P], base[C]))
            rows["base_W"].append(auc(base[P], base[W]))
            rows["resid_C"].append(auc(r[P], r[C]))
            rows["resid_W"].append(auc(r[P], r[W]))
            rows["corr"].append(float(torch.corrcoef(torch.stack((s, base)))[0, 1]))
            case_of.append(cases[q])
        case_of = np.array(case_of)
        table = {}
        for case in lab.CASES:
            use = case_of == case
            table[case] = {k: round(float(np.nanmean(np.array(v)[use])), 4) for k, v in rows.items()}
            table[case]["queries"] = int(use.sum())
            table[case]["with_C"] = int((~np.isnan(np.array(rows["scene_C"])[use])).sum())
        out[f"D seed {seed}"] = table
        print(seed, json.dumps(table), flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
