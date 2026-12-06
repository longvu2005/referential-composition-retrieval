"""Capture public-only grounding logits from the exact archived GPU models."""

import argparse
from pathlib import Path

import torch
from inputs import Paths, get_cohort, import_pilot

from rcr.common.io import sha256_file
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.proposed.ranking import _ground_queries


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "scratch", "prior", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    args = cli.parse_args()
    configure_determinism()
    torch.set_num_threads(4)
    paths = Paths(args.root, args.scratch, args.prior)
    pilot, expand = import_pilot(paths)
    run = pilot.Experiment(paths.old_scratch)
    payload = {
        "detection_cache_id": run.detection.cache_id,
        "scene_cache_id": run.cache.scene_cache_id,
        "checkpoints": {},
        "cohorts": {},
    }
    for seed in (0, 21):
        model = run.model(seed)
        payload["checkpoints"][seed] = sha256_file(
            paths.siglip / pilot.RUNS[seed] / "best.pt"
        )
        for name in ("train", "dev"):
            cohort, _ = get_cohort(paths, run, (pilot, expand), name)
            grounded, _ = _ground_queries(
                cohort.public, run.cache, run.text, model, pilot.DEVICE, run.settings
            )
            rows = {}
            for qid, (ref, q) in zip(cohort.ids, grounded, strict=True):
                rows[qid] = {
                    "index": int(ref),
                    "logits": q.logits[0].cpu(),
                    "membership": q.membership[0].cpu(),
                    "valid": q.person_mask[0].cpu(),
                }
            payload["cohorts"][f"{name}/{seed}"] = {
                "fingerprint": cohort.fingerprint,
                "rows": rows,
            }
            print(f"Grounding {name}/{seed}: {len(rows)} public queries", flush=True)
    save_torch(payload, args.output)


if __name__ == "__main__":
    main()
