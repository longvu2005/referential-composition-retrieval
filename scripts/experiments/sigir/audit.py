"""Bottleneck audit of the locked D+A4+Single baseline on canonical VAL.

Oracles re-rank the frozen Top-500 with labels, for diagnosis only:
  shortlist  every Full Positive of the Top-500 first (ceiling of any re-ranker)
  identity   images that contain all required identities first, order kept
  semantic   among the images with the right identities, Full Positives first
Also reports how the first rank fails (wrong identity or right identity with the
wrong condition) and how often Full Positives carry a complete assignment.

Usage: python -m scripts.experiments.sigir.audit
"""

import json

import numpy as np
import torch

from scripts.experiments.sigir.base import (
    CASES,
    OUT,
    deficit,
    load_runs,
    seed_mean,
    summarize,
)

BIG = 1e4


def semantic_oracle(run, scores):
    """Scores whose order puts Full Positives first among right-identity images."""
    order = scores.argsort(dim=1, descending=True, stable=True)
    same, full = run.same.gather(1, order), run.full.gather(1, order)
    result = torch.zeros_like(scores)
    width = scores.shape[1]
    for i in range(len(scores)):
        slots = same[i].nonzero().flatten()
        ranked = order[i].clone()
        members = order[i, slots]
        hit = full[i, slots]
        ranked[slots] = torch.cat((members[hit], members[~hit]))
        result[i, ranked] = torch.arange(width, 0, -1, dtype=scores.dtype)
    return result


def first_rank(run, scores):
    top = scores.argsort(dim=1, descending=True, stable=True)[:, 0]
    rows = torch.arange(len(top))
    full, same = run.full[rows, top], run.same[rows, top]
    return {
        "full": full.numpy(),
        "right_id_wrong_condition": (same & ~full).numpy(),
        "wrong_id": (~same).numpy(),
    }


def main():
    runs = load_runs()
    cases = runs[0].cases
    report = {"arms": {}, "first_rank": {}, "coverage": {}}
    arms = {
        "D+A4": lambda r: r.d_a4,
        "D+A4+Single cache": lambda r: r.research_base,
        "oracle identity": lambda r: r.research_base + BIG * r.same,
        "oracle semantic": lambda r: semantic_oracle(r, r.research_base),
        "oracle identity+semantic (shortlist)": lambda r: (
            r.research_base + BIG * r.same + 2 * BIG * r.full
        ),
    }
    for name, pick in arms.items():
        row = summarize(seed_mean(runs, [pick(r) for r in runs]), cases)
        report["arms"][name] = row
        print(f"{name:38s}", json.dumps({k: round(v, 2) for k, v in row.items()}))
    print(
        "deficit of the baseline",
        json.dumps(
            {
                k: round(v, 2)
                for k, v in deficit(report["arms"]["D+A4+Single cache"]).items()
            }
        ),
    )
    failures = [first_rank(r, r.research_base) for r in runs]
    for case in ("all", *CASES):
        use = np.ones(len(cases), bool) if case == "all" else cases == case
        row = {
            k: round(100 * float(np.mean([f[k][use].mean() for f in failures])), 2)
            for k in failures[0]
        }
        report["first_rank"][case] = row
        print(f"rank 1, {case:11s}", json.dumps(row))
    for run in runs:
        out = run.output
        linked = out["matched_indices"].ge(0)  # [Q,500,R]
        owner = out["membership"].gt(0).any(1)  # [Q,R]
        needed = owner.sum(-1)  # reference people per query
        matched = (linked & owner[:, None]).sum(-1)
        complete = matched.eq(needed[:, None]) & needed.gt(0)[:, None]
        some = matched.gt(0)
        rows = {}
        for case in CASES:
            use = torch.tensor(cases == case)
            full, same = run.full[use], run.same[use]
            neg = same & ~full
            rows[case] = {
                "full_in_top500": round(float(full.sum() / run.total[use].sum()), 4),
                "full_positives": int(full.sum()),
                "full_complete": round(float(complete[use][full].float().mean()), 4),
                "full_some_link": round(float(some[use][full].float().mean()), 4),
                "same_id_negatives_per_query": round(
                    float(neg.sum(1).float().mean()), 1
                ),
                "same_neg_complete": round(float(complete[use][neg].float().mean()), 4),
                "wrong_id_complete": round(
                    float(complete[use][~same].float().mean()), 4
                ),
                "context_support_full": round(
                    float(out["context_support"][use][full].float().mean()), 4
                ),
                "confidence_full": round(float(out["confidence"][use][full].mean()), 4),
                "confidence_same_neg": round(
                    float(out["confidence"][use][neg].mean()), 4
                ),
                "confidence_wrong_id": round(
                    float(out["confidence"][use][~same].mean()), 4
                ),
                "no_reference_people": int((needed[use] == 0).sum()),
            }
            print(f"seed {run.seed} {case:11s}", json.dumps(rows[case]))
        report["coverage"][f"seed {run.seed}"] = rows
    (OUT / "audit").mkdir(parents=True, exist_ok=True)
    (OUT / "audit/bottleneck.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
