"""Production-format crop cache covering canonical TRAIN and VAL (server side).

Copies the verified VAL crop index and fills the TRAIN rows from the rebuilt
bank (lossless-crop vectors, checked against production on a VAL sample).

Usage: python build_crop_cache.py <val crop cache dir> <train-bank.pt> <out dir>
"""

import hashlib
import sys
from pathlib import Path

import torch


def main():
    source, bank_path, target = sys.argv[1:4]
    index = torch.load(f"{source}/index.pt", map_location="cpu")
    bank = torch.load(bank_path, map_location="cpu")
    rows = bank["rows"]
    body, head = index["body"].clone(), index["head"].clone()
    body[rows], head[rows] = bank["body"], bank["head"]
    if not bool((bank["head_valid"] == index["head_valid"][rows].bool()).all()):
        raise ValueError("head validity differs from the detection cache")
    offsets = index["offsets"]
    image_of = torch.bucketize(rows, offsets, right=True) - 1
    covered = index["covered"].clone().bool()
    covered[image_of.unique()] = True
    # Images without detections have no row; they are covered by construction.
    empty = (offsets[1:] - offsets[:-1]) == 0
    train_bank_sha = hashlib.sha256(Path(bank_path).read_bytes()).hexdigest()
    index.update(
        body=body,
        head=head,
        covered=covered | empty,
        cache_id=hashlib.sha256(
            (index["cache_id"] + train_bank_sha).encode()
        ).hexdigest(),
        sources=[
            *index.get("sources", []),
            {"kind": "rebuilt-train", "bank_sha256": train_bank_sha},
        ],
    )
    Path(target).mkdir(parents=True, exist_ok=True)
    torch.save(index, f"{target}/index.pt")
    print("covered images", int(index["covered"].sum()), "of", len(index["covered"]))


if __name__ == "__main__":
    main()
