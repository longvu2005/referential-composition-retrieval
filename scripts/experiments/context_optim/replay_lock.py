"""Replay the locked recipe on every cohort and seed and compare with the lock.

Usage: python -m scripts.experiments.context_optim.replay_lock [cohorts]
Writes runs/rcr-context-optim-20261207/replay-lock.json.
"""

import json
import sys

import torch

from scripts.experiments.context_optim.common import OUT, Cohort, short, summary
from scripts.experiments.context_optim.pool import Banks, gfpr_pool
from scripts.experiments.context_optim.recipe import compose


def main():
    lock = json.loads((OUT / "recipe-lock.json").read_text())
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(lock["effects"])
    torch.set_num_threads(4)
    banks = Banks()
    result = {}
    for name in names:
        cohorts = [Cohort(name, s) for s in (0, 21)]
        base = [c.measure() for c in cohorts]
        runs = []
        for k, c in enumerate(cohorts):
            h = compose(gfpr_pool(c, k, banks), lock["recipe"], c.sigma)
            runs.append(c.measure(c.rank(h)))
        effects = short(summary(cohorts, runs, base))
        locked = lock["effects"][name]
        match = all(
            abs(effects[key] - locked[key]) < 1e-6 for key in ("full", "rel", "dual")
        )
        result[name] = {"effects": effects, "matches_lock": match}
        print(name, effects["full"], effects["rel"], effects["dual"], "match", match)
    (OUT / "replay-lock.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
