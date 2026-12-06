"""Write recipe-lock.json: recipe, code and evidence fingerprints, effects per cohort.

Usage: python scripts/experiments/context_optim/write_lock.py <grid.json> <label>
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/Volumes/T9/referential-composition-retrieval")
OUT = ROOT / "runs/rcr-context-optim-20261207"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


grid = json.loads(Path(sys.argv[1]).read_text())
label = sys.argv[2]
entry = grid[label]
code = sorted((ROOT / "scripts/experiments/context_optim").glob("[a-z_]*.py")) + [
    ROOT / "scripts/experiments/context_optim/remote/encode_regions.py"
]
evidence = [
    OUT / "text-cpu.pt",
    OUT / "facing-axes.pt",
    OUT / "regions/mirror-views.pt",
    OUT / "regions/thumb-views.pt",
    OUT / "regions/person-views.pt",
    OUT / "regions/plan-mirror.json",
    OUT / "regions/plan.json",
    OUT / "regions/plan-thumb.json",
    OUT / "regions/plan-person-thumb.json",
]
evidence += sorted((OUT / "features").glob("[a-z]*.pt")) + sorted(
    (OUT / "regions").glob("z-*.pt")
)
baseline = sorted(
    (ROOT / "runs/rcr-context-reasoner-20261206/baseline").glob("[a-z]*.pt")
)
lock = {
    "label": label,
    "recipe": entry["recipe"],
    "effects": entry["effects"],
    "seeds": [0, 21],
    "cohorts": {
        "train": "TRAIN 480 (fit/diagnostic)",
        "dev": "DEV 128 (selection)",
        "confirm": "CONFIRM 188 opened",
        "extra": "VAL 325 opened",
    },
    "readout": (
        "locked: S = S_base + 0.48 g + 1.44 g tanh((H_bound - median_q H_unbound)"
        "/sigma), H_unbound = mean of both crop orders"
    ),
    "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
    "evidence_sha256": {
        str(p.relative_to(ROOT)): sha(p) for p in evidence if p.is_file()
    },
    "baseline_sha256": {str(p.relative_to(ROOT)): sha(p) for p in baseline},
    "canonical_test_evaluations": 0,
}
(OUT / "recipe-lock.json").write_text(json.dumps(lock, indent=1))
print(
    "wrote",
    OUT / "recipe-lock.json",
    len(lock["code_sha256"]),
    "code files",
    len(lock["evidence_sha256"]),
    "evidence files",
    len(lock["baseline_sha256"]),
    "baseline runs",
)
