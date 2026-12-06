"""Audit a TRAIN-fitted Subject mention-order shortcut without image inputs."""
import argparse
from collections import Counter
from pathlib import Path

from rcr.common.io import write_json
from rcr.proposed.nn.pointers import condition_pointers

from cohorts import load_cohort, load_pairs
from report import AlbumBootstrap


def order(sample):
    return tuple(slot for slot, _, _ in condition_pointers(sample)[1])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("--pilot", "--extra", "--catalog-dir", "--output"):
        cli.add_argument(name, required=True, type=Path)
    args = cli.parse_args()
    results = {}
    weights = {}
    for part in ("train", "dev", "confirm", "extra"):
        data, rows, split = load_cohort(args.pilot, args.extra, part)
        pairs = load_pairs(args.catalog_dir / f"catalog-{part}.json", data, split)
        current = [row for row in rows if row["sample_id"] in pairs]
        original = [order(row) for row in current]
        rewritten = [order(pairs[row["sample_id"]]["negative"]) for row in current]
        if part == "train":
            right, wrong = Counter(original), Counter(rewritten)
            weights = {seq: (right[seq] + 1) / (wrong[seq] + 1) for seq in set(right) | set(wrong)}
        observed = []
        for row, positive, negative in zip(current, original, rewritten, strict=True):
            pair = pairs[row["sample_id"]]
            p, n = weights.get(positive, 1.), weights.get(negative, 1.)
            observed.append({"sample_id": row["sample_id"], "case": row["case_type"],
                             "kind": pair["kind"], "positive": list(positive), "wrong": list(negative),
                             "correct": bool(p > n), "tie": bool(p == n)})
        groups = {}
        for kind in ("all", "pure", "rewrite"):
            chosen = [sample for sample, item in zip(current, observed, strict=True) if kind in ("all", item["kind"])]
            checks = [item for item in observed if kind in ("all", item["kind"])]
            groups[kind] = {"count": len(checks), "correct": sum(item["correct"] for item in checks),
                            "ties": sum(item["tie"] for item in checks),
                            "positive_starts_slot_one": sum(item["positive"][0] == 0 for item in checks),
                            "wrong_starts_slot_one": sum(item["wrong"][0] == 0 for item in checks),
                            "strict_accuracy": AlbumBootstrap(chosen).estimate([x["correct"] for x in checks]) if chosen else None}
        results[part] = {"results": groups, "per_pair": observed}
    write_json(args.output, {
        "policy": "Laplace-smoothed TRAIN likelihood ratio of the full sequence of public Subject slots",
        "weights": {str(key): value for key, value in weights.items()}, "cohorts": results,
    })


if __name__ == "__main__":
    main()
