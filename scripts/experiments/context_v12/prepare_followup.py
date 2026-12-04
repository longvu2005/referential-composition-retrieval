"""Lock natural training contrasts for the context readout pilot."""

import argparse
from collections import Counter
from pathlib import Path

from prepare_mining import file_hash, read, sibling_contrasts, val_contrasts
from train_pilot import write_json

from rcr.common.data import load_rcr_data, split_fingerprint, split_samples
from rcr.dataset.audit import negative_exclusions


def prepare(root, prior, output):
    data = load_rcr_data(root / "dataset/data/final")
    train = split_samples(data, "train")
    candidates = root / "runs/context-v12-l4"
    rows = read(candidates / "train_expanded.pt")
    meta = read(candidates / "mining_expanded.pt")
    source = meta["provenance"]
    if (
        source["train_sha256"] != split_fingerprint(data, "train")
        or source["val_sha256"] != split_fingerprint(data, "val")
        or source["synthetic_or_subject_swapped_examples"] != 0
    ):
        raise ValueError("The canonical split or reviewed pilot pack changed")
    by_id = {r["sample_id"]: r for r in train}
    packed = {r["sample"]: r for r in rows}
    names = read(prior / "_work/cache/index.pt")["image_ids"]
    excluded = negative_exclusions(train)
    siblings, _ = sibling_contrasts(train, excluded)
    quads = val_contrasts(rows, names, by_id, siblings, excluded)
    for a, p, n, b, u, v, _ in quads:
        for sid, positive, negative in ((a, p, n), (b, u, v)):
            r, flags = packed[sid], meta["train"][sid]
            if not (
                r["full"][positive]
                and not r["full"][negative]
                and r["same"][negative]
                and flags["known"][negative]
                and flags["natural"][negative]
            ):
                raise ValueError("A reciprocal example lacks a reviewed label")
        if (
            packed[a]["target_ids"][p] != packed[b]["target_ids"][v]
            or packed[a]["target_ids"][n] != packed[b]["target_ids"][u]
        ):
            raise ValueError(
                "The two query directions must use identical target images"
            )
    if not quads:
        raise ValueError("There are no reciprocal contrasts in the original TRAIN pack")
    result = {
        "train_quads": quads,
        "quads_by_case": dict(Counter(q[-1] for q in quads)),
        "train_queries": len(rows),
        "train_sha256": source["train_sha256"],
        "val_sha256": source["val_sha256"],
        "checkpoint_sha256": source["checkpoint_sha256"],
        "input_sha256": {
            "train_expanded.pt": file_hash(candidates / "train_expanded.pt"),
            "mining_expanded.pt": file_hash(candidates / "mining_expanded.pt"),
            "val_protocol.pt": file_hash(candidates / "val_protocol.pt"),
            "dev.pt": source["prior_pack_sha256"]["dev"],
            "confirm.pt": source["prior_pack_sha256"]["confirm"],
        },
        "synthetic_or_subject_swapped_examples": 0,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(
        f"{len(quads)} original TRAIN contrasts across "
        f"{len({packed[a]['album'] for a, *_ in quads})} albums "
        f"{result['quads_by_case']}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.repo, args.prior, args.output)
