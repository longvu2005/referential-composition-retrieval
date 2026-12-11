"""Slim person-level packs: centred pair evidence of the 8 most similar people.

pairs [Q,500,4,8,4] = identity similarity, Subject view against body and head
(centred on the query median and scaled by 30) and the frozen assignment flag.
Usage: python -m scripts.experiments.sigir.person_pack <train|dev|val> ...
"""

import sys

import torch

from scripts.experiments.sigir.base import OUT

KEEP = 8


def slim(name, seed):
    data = torch.load(OUT / f"person/{name}-{seed}.pt", weights_only=True)
    valid = data["valid"][..., :KEEP]
    pair = valid[:, :, None, :] & data["reference"][:, None, :, None]
    rows = []
    for key in ("body", "head"):
        value = data[key][..., :KEEP].float()
        # One centre per reference person: the views of two Subjects sit at
        # different similarity levels.
        centre = (
            value.masked_fill(~pair, float("nan"))
            .permute(0, 2, 1, 3)
            .flatten(2)
            .nanmedian(2)
            .values
        )
        rows.append(30.0 * (value - centre.nan_to_num(0)[:, None, :, None]))
    pairs = torch.stack(
        (
            data["identity"][..., :KEEP].float(),
            rows[0],
            rows[1],
            data["assigned"][..., :KEEP].float(),
        ),
        -1,
    ).masked_fill(~pair[..., None], 0.0)
    return {"pairs": pairs.half(), "valid": valid, "reference": data["reference"]}


def main():
    (OUT / "person-slim").mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        for seed in (0, 21):
            pack = slim(name, seed)
            torch.save(pack, OUT / f"person-slim/{name}-{seed}.pt")
            print(name, seed, tuple(pack["pairs"].shape), flush=True)


if __name__ == "__main__":
    main()
