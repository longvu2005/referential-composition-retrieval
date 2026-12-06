"""Measure Same-ID AP over the complete saved rankings, including the coarse tail."""
import argparse
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from rcr.common.io import write_json
from rcr.evaluation.metrics import average_precision
from rcr.proposed.sampling import identity_candidate_pools

from cohorts import load_cohort
from inputs import load
from report import AlbumBootstrap, EFFECTS, SEEDS


def run(artifacts, pilot, extra, output):
    results = {}
    for name in ("dev", "confirm", "extra"):
        data, rows, _ = load_cohort(pilot, extra, name)
        bootstrap = AlbumBootstrap(rows)
        families = {}
        for family in ("D", "FAFA"):
            by_arm = {}
            for seed in SEEDS:
                path = artifacts / f"{family}-{seed}-{name}/frozen_candidates.pt"
                if not path.is_file():
                    continue
                fixed = load(path)
                ids = fixed["gallery_ids"]
                identity = identity_candidate_pools(data, rows, ids)
                positives = [set(row["positive_image_ids"]) for row in rows]
                same = [set(identity[row["sample_id"]]) for row in rows]

                def calculate(order):
                    return [average_precision([ids[i] for i in ranking if ids[i] in allowed], positive)
                            for ranking, allowed, positive in zip(order.tolist(), same, positives, strict=True)]

                by_arm.setdefault("E0", []).append(calculate(fixed["context_off_rankings"]))
                for arm in ("E1", "E2", "E3", "E4", "history-roi2x3"):
                    folder = artifacts / f"{family}-{arm}-{seed}"
                    for qualifier in ("", "-deployment"):
                        path = folder / f"{name}{qualifier}-rankings.pt"
                        if path.is_file():
                            ranks = load(path)
                            assert ranks["sample_ids"] == fixed["sample_ids"]
                            assert ranks["gallery_ids"] == ids
                            by_arm.setdefault(arm + qualifier, []).append(calculate(ranks["rankings"]))
            if any(value for value in by_arm.values()):
                effects = {f"{arm}-E0": {arm: 1, "E0": -1} for arm in by_arm if arm != "E0"}
                effects.update(EFFECTS)
                families[family] = {
                    "scores": {arm: {"per_seed": [fmean(seed) for seed in values],
                                     "per_query": values, "mean": fmean(map(fmean, values))}
                               for arm, values in by_arm.items()},
                    "paired": {key: bootstrap.estimate(sum(scale * np.asarray(by_arm[arm]) for arm, scale in terms.items()))
                               for key, terms in effects.items()
                               if all(arm in by_arm and len(by_arm[arm]) == len(SEEDS) for arm in terms)},
                }
        results[name] = {"queries": len(rows), "album_clusters": bootstrap.n, "families": families}
    write_json(output, results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("--artifacts", "--pilot", "--extra", "--output"):
        cli.add_argument(arg, type=Path, required=True)
    config = cli.parse_args()
    torch.set_num_threads(2)
    run(config.artifacts, config.pilot, config.extra, config.output)


if __name__ == "__main__":
    main()
