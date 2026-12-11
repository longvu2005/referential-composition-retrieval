"""Seed-averaged paired comparison of stored TRAIN cross-fit results (CPU only).

usage: seeds3.py ARM_s0,ARM_s7,ARM_s21 CORE_s0,CORE_s7,CORE_s21 [out.json]
Per query: delta = mean over seeds of (arm_s - core_s); album bootstrap CI (paired_ci of fusion_fit2).
Also prints each seed's delta, so seed spread is visible next to the bootstrap interval.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from fusion_fit2 import paired_ci  # noqa: E402

CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")
STORE = Path(os.environ.get("E017_STORE", "/workspace/runs/rcr-sigir-20261208/e017x/per-query/rcr-sigir-e054"))
BANK = Path(os.environ.get("E017_BANK", "/dev/shm/rcr-sigir-e054"))


def main():
    arms, cores = sys.argv[1].split(","), sys.argv[2].split(",")
    meta = BANK / "train-meta.npz"
    if meta.exists():
        m = np.load(meta)
        cases, albums = m["cases"], m["albums"]
    else:
        raw = torch.load(str(BANK / "bank-0.pt"), map_location="cpu", weights_only=False, mmap=True)["train"]
        cases, albums = np.array(raw["cases"]), np.array(raw["albums"])
        np.savez(meta, cases=cases, albums=albums)
    a = [dict(np.load(STORE / f"{n}.npz")) for n in arms]
    c = [dict(np.load(STORE / f"{n}.npz")) for n in cores]
    out = {"arms": arms, "cores": cores}
    for key in ("full_ap", "same_id_ap", "id_r1"):
        d = np.mean([x[key] - y[key] for x, y in zip(a, c)], 0)
        out[key] = {"arm": round(100 * float(np.mean([x[key].mean() for x in a])), 3),
                    "core": round(100 * float(np.mean([y[key].mean() for y in c])), 3),
                    "delta": paired_ci(d, albums),
                    "per_seed": [round(100 * float((x[key] - y[key]).mean()), 3) for x, y in zip(a, c)]}  # fmt: skip
    macro_a, macro_c = [], []
    for case in CASES:
        use = cases == case
        d = np.mean([x["full_ap"][use] - y["full_ap"][use] for x, y in zip(a, c)], 0)
        ma = np.mean([x["full_ap"][use].mean() for x in a])
        mc = np.mean([y["full_ap"][use].mean() for y in c])
        macro_a.append(ma)
        macro_c.append(mc)
        out[case] = {"arm": round(100 * float(ma), 3), "core": round(100 * float(mc), 3), "delta": paired_ci(d, albums[use]),
                     "per_seed": [round(100 * float((x["full_ap"][use] - y["full_ap"][use]).mean()), 3) for x, y in zip(a, c)]}  # fmt: skip
    out["macro"] = {"arm": round(100 * float(np.mean(macro_a)), 3), "core": round(100 * float(np.mean(macro_c)), 3)}
    for key in sorted(k for k in a[0] if k.startswith("probe_") and all(k in y for y in c)):
        for case in ("DUAL", "RELATIONAL", "INDIVIDUAL", "GROUP"):
            diffs = [x[key] - y[key] for x, y in zip(a, c)]
            d = np.nanmean(np.stack(diffs), 0)
            sel = (cases == case) & ~np.isnan(d)
            if sel.sum() > 10:
                out[f"{key} {case}"] = {"delta": paired_ci(d[sel], albums[sel])}
    text = json.dumps(out, indent=1)
    print(text)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(text)


if __name__ == "__main__":
    main()
