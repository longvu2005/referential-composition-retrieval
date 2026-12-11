"""E060-S: seed stability of V-core (E060) against Z-core (G-core), pre-registered protocol.

For each fit seed s in {0, 7, 21}: per-query paired difference d_s = V(s) - Z(s) (TRAIN cross-fit,
per-query files of e042_lab.py). The seed mean of d_s per query gets an album-bootstrap 95% CI.
Reports Full, macro (from case means), the four cases and every probe, plus per-seed deltas and
their SD, and the pre-registered classification. No VAL.

Usage: python e060_seeds.py <store dir> <bank dir (for cases/albums)> <out.json> [seeds, default 0,7,21]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from fusion_fit2 import paired_ci  # noqa: E402

CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")
SEEDS = tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (0, 7, 21)  # E060-C: 3,11
PAIRS = {s: (("V-core", "Z-core") if s == 0 else (f"V-core-s{s}", f"Z-core-s{s}")) for s in SEEDS}


def main():
    store, bank, output = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    train = torch.load(str(bank / "bank-0.pt"), map_location="cpu")["train"]
    cases, albums = np.array(train["cases"]), np.array(train["albums"])
    data = {s: (dict(np.load(store / f"{v}.npz")), dict(np.load(store / f"{z}.npz"))) for s, (v, z) in PAIRS.items()}
    keys = ["full_ap"] + sorted(k for k in data[SEEDS[0]][0] if k.startswith("probe_"))
    out = {"per_seed": {}, "seed_mean": {}}
    for s, (v, z) in data.items():
        row = {"Full": round(100 * float((v["full_ap"] - z["full_ap"]).mean()), 3)}
        for c in CASES:
            use = cases == c
            row[c] = round(100 * float((v["full_ap"] - z["full_ap"])[use].mean()), 3)
        row["Macro"] = round(float(np.mean([row[c] for c in CASES])), 3)
        for k in keys[1:]:
            for c in ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL"):
                sel = (cases == c) & ~np.isnan(v[k]) & ~np.isnan(z[k])
                if sel.sum() > 10:
                    row[f"{k} {c}"] = round(100 * float((v[k] - z[k])[sel].mean()), 2)
        out["per_seed"][s] = row
    # seed mean of the per-query differences (probes: mean over the seeds where both are defined)
    diff = {k: np.stack([data[s][0][k] - data[s][1][k] for s in PAIRS]) for k in keys}
    mean = {k: np.nanmean(diff[k], 0) for k in keys}
    m = out["seed_mean"]
    m["Full"] = paired_ci(mean["full_ap"], albums)
    for c in CASES:
        use = cases == c
        m[c] = paired_ci(mean["full_ap"][use], albums[use])
    m["Macro"] = round(float(np.mean([m[c][0] for c in CASES])), 3)
    probes = {}
    for k in keys[1:]:
        for c in CASES:
            sel = (cases == c) & ~np.isnan(mean[k])
            if sel.sum() > 10:
                probes[f"{k} {c}"] = paired_ci(mean[k][sel], albums[sel])
    m.update(probes)
    m["seed SD of Full delta"] = round(float(np.std([out["per_seed"][s]["Full"] for s in PAIRS], ddof=1)), 3)
    # pre-registered classification
    critical = [probes.get("probe_bind GROUP"), probes.get("probe_role DUAL")]
    stable_fail = any(p is not None and p[0] < -2 and p[2] < 0 for p in critical)
    section6 = (m["Full"][0] >= -0.5 and m["Macro"] >= -0.7 and min(m[c][0] for c in CASES) >= -1.5
                and min(p[0] for p in probes.values()) >= -2)  # fmt: skip
    out["classification"] = "stable failure" if stable_fail else ("seed-unstable (section 6 holds on the seed mean)" if section6 else "undetermined")
    print(json.dumps(out, indent=1), flush=True)
    with open(output, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
