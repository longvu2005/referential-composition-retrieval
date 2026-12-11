"""Paired canonical-VAL comparison of two stored VAL per-query files (VAL <name>.npz), album bootstrap per case.
usage: e091_val_compare.py "VAL A.npz" "VAL B.npz" [out.json]"""
import json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fusion_fit2 import paired_ci  # noqa: E402
import e017_lab as L  # noqa: E402

STORE = Path(os.environ.get("E017_STORE", "/workspace/runs/rcr-sigir-20261208/e017x/per-query/rcr-sigir-e054"))
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")


def main():
    a, b = (dict(np.load(STORE / n)) for n in sys.argv[1:3])
    pack = L.load_packs(str(L.MINE / "packs-unified"), "val")[0]
    cases, albums = np.array(pack["cases"]), np.array(pack["albums"])
    out = {}
    for key in ("full_ap", "same_id_ap", "id_r1"):
        if key in a and key in b:
            out[key] = {"A": round(100 * float(a[key].mean()), 2), "B": round(100 * float(b[key].mean()), 2), "delta": paired_ci(a[key] - b[key], albums)}
    ma, mb = [], []
    for c in CASES:
        u = cases == c
        ma.append(a["full_ap"][u].mean()); mb.append(b["full_ap"][u].mean())
        out[c] = {"A": round(100 * float(ma[-1]), 2), "B": round(100 * float(mb[-1]), 2), "delta": paired_ci(a["full_ap"][u] - b["full_ap"][u], albums[u])}
    out["macro"] = {"A": round(100 * float(np.mean(ma)), 2), "B": round(100 * float(np.mean(mb)), 2)}
    text = json.dumps(out, indent=1)
    print(text)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(text)


if __name__ == "__main__":
    main()
