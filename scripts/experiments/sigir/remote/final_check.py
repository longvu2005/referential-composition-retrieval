"""Pre-registered section-6 simplification check of one arm against its reference (TRAIN cross-fit)."""
import json
import sys

out, arm, ref, ref_macro = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
t = json.load(open(out))["arms"][arm]["train_crossfit"]
ok = t[f"full_ap vs {ref}"][0] >= -0.5 and t["macro"] - ref_macro >= -0.7
cases = [t[f"{c} vs {ref}"][0] for c in ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")]
ok &= min(cases) >= -1.5
probes = [v[0] for k, v in t.items() if k.startswith(("probe_bind", "probe_role")) and k.endswith(f"vs {ref}")]
ok &= (min(probes) if probes else 0) >= -2
print("PASS" if ok else "FAIL", json.dumps({"full": t[f"full_ap vs {ref}"], "macro_delta": round(t["macro"] - ref_macro, 3), "cases": cases, "min_probe": min(probes) if probes else None}))
