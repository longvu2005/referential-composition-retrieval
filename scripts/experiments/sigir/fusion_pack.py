"""Export self-contained fusion packs so fits can run on the GPU without the repo.

One file per cohort run: the full evidence matrix (E003 features + E004 extras),
both base scores (locked D+A4+Single and the same without any A4 term), label
masks of the Top-500 and of the fixed tail, query cases and album components.
Writes runs/rcr-sigir-20261208/packs/<cohort>-<seed>.pt.

Usage: python -m scripts.experiments.sigir.fusion_pack
"""

import torch

from scripts.experiments.sigir.base import OUT
from scripts.experiments.sigir.e002_pair_sets import base_scores
from scripts.experiments.sigir.e003_fusion import NAMES, features
from scripts.experiments.sigir.e004_evidence import EXTRA, extras
from scripts.experiments.sigir.setread import load


def main():
    (OUT / "packs").mkdir(exist_ok=True)
    for name in ("train", "dev", "val"):
        for run in load(name):
            run.geo = torch.load(
                OUT / f"readings/geo-{name}-{run.seed}.pt", weights_only=True
            )
            pack = {
                "names": [*NAMES, *EXTRA],
                "x": torch.cat((features(run), extras(run)), -1).half(),
                "base_locked": run.research_base.float(),
                "base_identity": base_scores(run, "identity").float(),
                "full": run.full,
                "same": run.same,
                "tail_full": run.tail_full,
                "tail_same": run.tail_same,
                "total": run.total.float(),
                "cases": run.cases.tolist(),
                "albums": run.albums.tolist(),
            }
            torch.save(pack, OUT / f"packs/{name}-{run.seed}.pt")
            print(name, run.seed, tuple(pack["x"].shape), flush=True)


if __name__ == "__main__":
    main()
