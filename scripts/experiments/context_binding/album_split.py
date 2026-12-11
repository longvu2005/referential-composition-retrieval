"""Freeze a connected-album TRAIN diagnostic fold before fitting its models."""

import hashlib
import json
from collections import Counter

import torch

from scripts.experiments.context_binding.prepare import RUN, pair_train_layout
from scripts.experiments.context_general.build_plan import PLAN
from scripts.experiments.context_optim.common import OUT as OPTIM
from scripts.experiments.context_optim.common import load_torch


def album(path):
    return path.rsplit("/", 1)[-1].split("_", 1)[0]


def main():
    p, p_rows = pair_train_layout()
    s = load_torch(PLAN / "single-train.pt")
    p768 = json.loads((OPTIM / "regions/plan-768.json").read_text())["rows"]
    new = json.loads((PLAN / "people-plan.json").read_text())["rows"]
    paths = p768 + new
    sup = load_torch(RUN / "supervision.pt")
    groups = p["groups"] + s["groups"]
    albums = sup["pair_albums"] + sup["single_albums"]
    used = [{g["album"]} for g in groups]
    for (g, *_), row in zip(p["ints"].tolist(), p_rows, strict=True):
        used[g].add(album(row["path"]))
    n = len(p["groups"])
    for g, _, i, *_ in s["ints"].tolist():
        used[n + g].add(album(paths[i]["path"]))
    hold = [
        hashlib.sha256(f"rcr-album-fold-20261207-{a}".encode()).digest()[0] % 5 == 0
        for a in albums
    ]
    forbidden = set().union(*(u for u, h in zip(used, hold, strict=True) if h))
    fit = [not h and not (u & forbidden) for u, h in zip(used, hold, strict=True)]
    assert (
        not set().union(*(u for u, f in zip(used, fit, strict=True) if f)) & forbidden
    )
    counts = Counter(
        ("fit" if f else "held" if h else "purged", row["case"])
        for row, f, h in zip(groups, fit, hold, strict=True)
    )
    summary = {f"{state}/{case}": count for (state, case), count in counts.items()}
    payload = {
        "pair_fit": torch.tensor(fit[:n]),
        "single_fit": torch.tensor(fit[n:]),
        "pair_held": torch.tensor(hold[:n]),
        "single_held": torch.tensor(hold[n:]),
        "counts": summary,
        "excluded_albums": sorted(forbidden),
    }
    torch.save(payload, RUN / "album-holdout.pt")
    (RUN / "album-holdout.json").write_text(
        json.dumps({"counts": summary, "held_albums": len(forbidden)}, indent=2) + "\n"
    )
    print(summary)


if __name__ == "__main__":
    main()
