"""Evaluate recipes (recipe.compose) on four cohorts x two seeds.

Usage: python scripts/experiments/context_optim/grid.py <recipes.py> <out.json>
The recipes file defines RECIPES = [(label, recipe), ...] and may define
EXTRA(pool, cohort, seed_index) to add signals to each cohort pool.
"""

import json
import sys

import numpy as np
import torch

from scripts.experiments.context_optim.common import (
    Cohort,
    short,
    summary,
)
from scripts.experiments.context_optim.recipe import compose
from scripts.experiments.context_optim.region_features import RegionBank
from scripts.experiments.context_optim.signals import (
    add_depth_witness,
    add_person,
    signal_pool,
)

torch.set_num_threads(4)
ns = {}
exec(open(sys.argv[1]).read(), ns)
RECIPES = ns["RECIPES"]
EXTRA = ns.get("EXTRA", None)
rb = RegionBank()
names = ["train", "dev", "confirm", "extra"]
data = {n: [Cohort(n, s) for s in (0, 21)] for n in names}
base = {n: [c.measure() for c in cs] for n, cs in data.items()}
pools = {}
for n, cs in data.items():
    pools[n] = []
    for k, c in enumerate(cs):
        p = add_depth_witness(add_person(signal_pool(c, k), c, k), c, rb)
        if EXTRA:
            EXTRA(p, c, k)
        pools[n].append(p)
out = {}
for label, recipe in RECIPES:
    row = {}
    for n, cs in data.items():
        ms = [
            c.measure(c.rank(compose(p, recipe, c.sigma)))
            for c, p in zip(cs, pools[n], strict=True)
        ]
        row[n] = short(summary(cs, ms, base[n]))
    out[label] = {"recipe": recipe, "effects": row}
    means = {
        key: np.mean([row[n][key] for n in names]) for key in ("full", "rel", "dual")
    }
    print(
        f"{label:34s} | "
        + " ".join(
            f"{n}:F{e['full']:+.2f}/R{e['rel']:+.2f}/D{e['dual']:+.2f}"
            for n, e in row.items()
        )
        + " || mean "
        + " ".join(f"{k} {means[k]:+.2f}" for k in ("full", "rel", "dual")),
        flush=True,
    )
    json.dump(out, open(sys.argv[2], "w"), indent=1)
