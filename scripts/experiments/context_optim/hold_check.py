"""Check the holder-taller cue on reviewed canonical TRAIN pure-swap pairs.

For each reviewed pure swap whose true caption parses a hold claim, the cue
sign * log(height Subject 1 target / height Subject 2 target) must be positive.
Slots are the canonical head-aligned slots of the review audit.
Writes runs/rcr-context-optim-20261207/hold-check-train.json.
"""

import ast
import json
import math
from collections import Counter, defaultdict

from rcr.common.detection import DetectionCache
from rcr.proposed.conditions import condition
from scripts.experiments.context_optim.common import OUT, ROOT
from scripts.experiments.context_optim.pool import HOLD_SIGN

AUDIT = ROOT / "runs/rcr-context-reasoner-20261206/supervision.json"


def main():
    det = DetectionCache(ROOT / "cache/detections")
    audit = json.loads(AUDIT.read_text())
    swaps = [r for r in audit["examples"] if r["pure_swap"]]
    counts, rows = Counter(), []
    for row in swaps:
        sample = dict(row["positive"])
        if isinstance(sample.get("subjects"), str):
            sample["subjects"] = ast.literal_eval(sample["subjects"])
        parsed = condition(sample)
        if parsed is None:
            counts["unparsed"] += 1
            continue
        sign = sum(
            HOLD_SIGN[e.kind] * (1 if e.actor == 0 else -1)
            for e in parsed.edges
            if e.kind in HOLD_SIGN
        )
        if sign == 0:
            counts["no_hold_claim"] += 1
            continue
        start = int(det.offsets[det.by_id[row["target"]]])
        a, b = (det.boxes[start + s].float() for s in row["canonical_slots"])
        margin = sign * math.log(float(a[3] - a[1]) / max(float(b[3] - b[1]), 1e-3))
        counts[
            "correct" if margin > 1e-6 else "wrong" if margin < -1e-6 else "tie"
        ] += 1
        rows.append(
            {
                "sample_id": row["sample_id"],
                "album": row["album_component"],
                "margin": margin,
            }
        )
    albums = defaultdict(list)
    for r in rows:
        albums[r["album"]].append(r["margin"] > 0)
    result = {
        "audit_sha256": audit["decisions_sha256"],
        "pure_swaps": len(swaps),
        "counts": dict(counts),
        "albums": len(albums),
        "albums_majority_correct": sum(sum(v) > len(v) / 2 for v in albums.values()),
        "rows": rows,
    }
    (OUT / "hold-check-train.json").write_text(json.dumps(result, indent=1))
    print(result["counts"], result["albums_majority_correct"], "/", result["albums"])


if __name__ == "__main__":
    main()
