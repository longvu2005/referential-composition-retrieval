"""Attribute the end-to-end DEV difference against the archived A4 rankings.

The archived D + A4 rescored a Top-500 frozen by the D pilot, whose coarse
order used the old SubjectGrounding membership for every query. Production
builds the Top-500 with the current ownership, so selector-route queries can
get a different shortlist. This script splits the per-query Full AP change by
route and by whether the Top-500 set changed.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import GROUNDED, SUBJECT, SYNC, cohort  # noqa: E402

from rcr.evaluation.evaluate import evaluate_rankings  # noqa: E402


def load(path):
    return torch.load(str(path), map_location="cpu", weights_only=False)


def per_query(rows, gallery, identities, output, key):
    rankings = {
        sid: [gallery[j] for j in output[key][i].tolist()]
        for i, sid in enumerate(output["sample_ids"])
    }
    result = evaluate_rankings(rows, gallery, identities, rankings)
    return {row["sample_id"]: row["full_ap"] for row in result["per_query"]}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--rankings", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()

    data, rows = cohort("dev")
    new = load(args.rankings)
    old = load(SYNC / f"benchmark/D/dev/seed-{args.seed}/A4/val/rankings.pt")
    frozen = load(SUBJECT / f"D-{args.seed}-dev/frozen_candidates.pt")
    # Production selector memberships equal this arm (parity membership_mismatch 0).
    selector = load(GROUNDED / f"grounding-D-dev-{args.seed}.pt")["arms"]["residual"]
    ids = [row["sample_id"] for row in rows]
    assert new["sample_ids"] == old["sample_ids"] == ids
    assert new["gallery_ids"] == old["gallery_ids"]
    gallery = new["gallery_ids"]
    identities = {
        image: {
            box["identity_id"] for box in data.gt_head_boxes_by_image.get(image, [])
        }
        for image in gallery
    }
    final = {
        name: per_query(rows, gallery, identities, out, "rankings")
        for name, out in (("new", new), ("old", old))
    }
    coarse = {
        name: per_query(rows, gallery, identities, out, "coarse_rankings")
        for name, out in (("new", new), ("old", old))
    }
    groups = {}
    for i, sid in enumerate(ids):
        route = new["routes"][i]
        same_top = set(new["coarse_topm"][i].tolist()) == set(
            old["coarse_topm"][i].tolist()
        )
        key = f"{route}/{'top500-same' if same_top else 'top500-changed'}"
        delta = final["new"][sid] - final["old"][sid]
        group = groups.setdefault(
            key, {"queries": 0, "full_map_delta": 0.0, "up": 0, "down": 0}
        )
        group["queries"] += 1
        group["full_map_delta"] += delta / len(ids)
        group["up"] += int(delta > 1e-12)
        group["down"] += int(delta < -1e-12)
        if route == "selector":
            frozen_member = frozen["rows"][sid]["membership"].gt(0)
            group.setdefault("membership_differs_from_frozen_coarse", 0)
            group["membership_differs_from_frozen_coarse"] += int(
                not torch.equal(selector[sid]["membership"].gt(0), frozen_member)
            )

    def mean(values):
        return sum(values.values()) / len(values)

    report = {
        "seed": args.seed,
        "queries": len(ids),
        "full_map": {"new": mean(final["new"]), "archived_A4": mean(final["old"])},
        "coarse_full_map": {
            "new": mean(coarse["new"]),
            "archived_frozen_D": mean(coarse["old"]),
        },
        "groups": groups,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
