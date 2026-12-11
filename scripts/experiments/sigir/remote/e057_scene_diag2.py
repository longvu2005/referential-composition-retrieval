"""E057-D2: what does whole-image evidence add beyond the full G-core score (not only S_D)?

Same groups and AUCs as e057_scene_diag.py, with the held-out (album cross-fit) G-core
scores in place of S_D: AUC_C/AUC_W of G-core, and of the scene score with G-core regressed
out within the query. Also, per case, the fraction of queries whose Full Positive set gains
in AP when the scene score is added with the TRAIN-best single weight (oracle over one
global weight, then per case, both reported; diagnostic only, nothing is selected).

Usage: E017_BANK=... E017_VIEWS=... E057_GLOBAL=... python e057_scene_diag2.py <held.pt> <out.json>
"""

import json
import sys

import numpy as np
import torch

import e042_lab as lab
from e057_scene_diag import auc, residual


def ap(scores, full, total):
    order = scores.argsort(descending=True)
    hit = full[order].double()
    rank = torch.arange(1, len(hit) + 1, dtype=torch.double, device=hit.device)
    return float((hit.cumsum(0) / rank * hit).sum() / max(float(total), 1.0))


def main():
    data = lab.Data(("train",))
    held = torch.load(sys.argv[1])
    out = {}
    weights = (0.0, 0.05, 0.1, 0.2, 0.4)
    for seed, run, scores in zip(lab.SEEDS, data.runs["train"], held):
        cases = np.array(run["cases"])
        text = run["text"]
        sentence = data.views[text.clamp_min(0), 2].float()
        scores = scores.to(lab.DEV)
        rows = {k: [] for k in ("core_C", "core_W", "resid_C", "resid_W", "corr")}
        gains = {w: [] for w in weights}
        case_of = []
        for q in range(len(cases)):
            if int(text[q]) < 0:
                continue
            full, same = run["full"][q].bool(), run["same"][q].bool()
            if not full.any():
                continue
            s = data.globe[run["cand"][q]].float() @ sentence[q]
            z = (s - s.mean()) / s.std().clamp_min(1e-4)
            core = scores[q]
            P, C, W = full, same & ~full, ~same
            r = residual(s, core)
            rows["core_C"].append(auc(core[P], core[C]))
            rows["core_W"].append(auc(core[P], core[W]))
            rows["resid_C"].append(auc(r[P], r[C]))
            rows["resid_W"].append(auc(r[P], r[W]))
            rows["corr"].append(float(torch.corrcoef(torch.stack((s, core)))[0, 1]))
            spread = core.std().clamp_min(1e-4)
            for w in weights:
                gains[w].append(ap(core + w * spread * z, full, run["total"][q]))
            case_of.append(cases[q])
        case_of = np.array(case_of)
        table = {}
        for case in lab.CASES:
            use = case_of == case
            table[case] = {k: round(float(np.nanmean(np.array(v)[use])), 4) for k, v in rows.items()}
            base = np.array(gains[0.0])[use]
            table[case]["AP with scene weight (x std of G-core)"] = {
                str(w): round(100 * float(np.array(gains[w])[use].mean() - base.mean()), 3) for w in weights[1:]
            }
        allq = np.array(gains[0.0])
        table["ALL"] = {str(w): round(100 * float(np.array(gains[w]).mean() - allq.mean()), 3) for w in weights[1:]}
        out[f"D seed {seed}"] = table
        print(seed, json.dumps(table), flush=True)
    with open(sys.argv[2], "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
