"""H-only role-order check on DEV pure-swap verified caption pairs.

A pure-swap negative exchanges Subject 1 and Subject 2 in the change sentence,
so H(negative, x, y) is read as H(positive, y, x): the margin is the difference
between the bound and swapped crop orders of the target candidate. The word
order of the anonymized caption is ignored by this reading.

Usage: python -m scripts.experiments.context_optim.swap_check <grid.json> <out.json>
[extra.py]. An optional extra.py defines EXTRA(pool, cohort, seed_index) to add signals.
"""

import json
import sys

import numpy as np
import torch

from scripts.experiments.context_optim.common import OUT, ROOT, Cohort
from scripts.experiments.context_optim.pool import Banks, gfpr_pool
from scripts.experiments.context_optim.recipe import compose

SUPERVISION = ROOT / "runs/rcr-context-reasoner-20261206/supervision.json"


def targets(cohort, swaps):
    index = {s["sample_id"]: i for i, s in enumerate(cohort.samples)}
    gallery = {g: j for j, g in enumerate(cohort.output["gallery_ids"])}
    found = []
    for row in swaps:
        i = index.get(row["sample_id"])
        if i is None:
            continue
        top = cohort.output["coarse_topm"][i].tolist()
        hits = [j for j, g in enumerate(top) if g == gallery.get(row["target"])]
        if hits and bool(cohort.context[i, hits[0]]):
            found.append((row["sample_id"], i, hits[0]))
    return found


def count(margins):
    z = np.asarray(margins)
    return {
        "correct": int((z > 1e-6).sum()),
        "wrong": int((z < -1e-6).sum()),
        "n": len(z),
    }


def main():
    grid = json.loads(open(sys.argv[1]).read())
    swaps = [
        r for r in json.loads(SUPERVISION.read_text())["dev_examples"] if r["pure_swap"]
    ]
    torch.set_num_threads(4)
    banks = Banks()
    extra = None
    if len(sys.argv) > 3:
        namespace = {}
        exec(open(sys.argv[3]).read(), namespace)
        extra = namespace.get("EXTRA")
    result = {}
    for seed_index, seed in enumerate((0, 21)):
        cohort = Cohort("dev", seed)
        pool = gfpr_pool(cohort, seed_index, banks)
        if extra:
            extra(pool, cohort, seed_index)
        found = targets(cohort, swaps)
        a4 = [float(cohort.a4[i, m, 0] - cohort.a4[i, m, 1]) for _, i, m in found]
        result.setdefault("A4", {})[f"dev-{seed}"] = count(a4)
        for label, entry in grid.items():
            h = compose(pool, entry["recipe"], cohort.sigma)
            margins = [float(h[i, m, 0] - h[i, m, 1]) for _, i, m in found]
            result.setdefault(label, {})[f"dev-{seed}"] = count(margins)
    for label, seeds in result.items():
        print(
            f"{label:40s}",
            " ".join(
                f"{k}: {v['correct']}/{v['wrong']}/{v['n']}" for k, v in seeds.items()
            ),
        )
    (OUT / sys.argv[2]).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
