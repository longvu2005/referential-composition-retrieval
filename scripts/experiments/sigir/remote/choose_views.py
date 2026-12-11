"""Pick the unified SGTS views for E042 by the pre-registered thresholds of section 6.

Candidates (TRAIN cross-fit, old lab, bank v3, against P-C-core): U-C-core (E041, "a person"),
L-C-core (E041b, literal mentions), K-C-core (E041c, literal, one-Subject view = sentence).
Pass: Full >= -0.50, Macro >= -0.70, every case >= -1.50. Among passing views the best Full;
if none passes, the best Full overall (logged as a limitation). Writes the view directory.
"""
import json
import sys

mine = "/workspace/runs/rcr-sigir-20261208"
out = json.load(open(f"{mine}/e017x/r10a.out.json"))["arms"]["P-C-core"]["train_crossfit"]
base_macro = out["macro"]
cands = {
    "U-C-core": ("r14a", "e041"),      # "a person", learned ownership
    "L-C-core": ("r16a", "e041b"),     # literal mentions, learned ownership
    "K-C-core": ("r16c", "e041c"),     # literal, learned, one-Subject view = sentence
    "K2-C-core": ("r16e", "e041c2"),   # as K, the "and" ending a clause hidden from it
    "R-C-core": ("r16f", "e041d"),     # literal, rule ownership (one-Subject view = sentence)
    "R2-C-core": ("r16g", "e041d2"),   # rule ownership, the "and" ending a clause hidden
}
rows = {}
for name, (spec, view) in cands.items():
    try:
        t = json.load(open(f"{mine}/e017x/{spec}.out.json"))["arms"][name]["train_crossfit"]
    except Exception as error:  # noqa: BLE001
        print(f"{name}: unavailable ({error})")
        continue
    full = t["full_ap vs P-C-core"][0]
    macro = t["macro"] - base_macro
    cases = {c: t[f"{c} vs P-C-core"][0] for c in ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")}
    ok = full >= -0.5 and macro >= -0.7 and min(cases.values()) >= -1.5
    rows[name] = (ok, full, view)
    print(f"{name}: Full {full:+.2f}, Macro {macro:+.2f}, worst case {min(cases.values()):+.2f}, pass={ok}")
passing = {k: v for k, v in rows.items() if v[0]}
pool = passing or rows
best = max(pool, key=lambda k: pool[k][1])
print("chosen", best, "(passes thresholds)" if passing else "(NONE passes: best Full, logged as a limitation)")
open(sys.argv[1], "w").write(f"{mine}/{rows[best][2]}\n")
