"""Stream production fallback memberships for archived pilot cohorts."""

import argparse
import sys

import torch

from rcr.common.data import inference_samples, load_rcr_data, split_samples
from rcr.common.runtime import configure_determinism
from rcr.proposed.cache.store import GalleryCache
from rcr.proposed.contracts import ARCHITECTURE_VERSION
from rcr.proposed.nn.encoders import QueryTextCache
from rcr.proposed.nn.grounding import (
    DEFAULT_GROUNDING_CONFIG,
    grounding_state,
    load_grounding,
)
from rcr.proposed.ownership import _fallback


def load_archive_grounding(path, device):
    """Load the archived model solely for evaluator parity checks."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture_version") == ARCHITECTURE_VERSION:
        record = checkpoint["grounding"]
    else:
        record = {
            "config": DEFAULT_GROUNDING_CONFIG,
            "state": grounding_state(checkpoint.get("model", checkpoint)),
        }
    return load_grounding(record, device)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detections", required=True)
    cli.add_argument("--crops", required=True)
    cli.add_argument("--scene", required=True)
    cli.add_argument("--text", required=True)
    cli.add_argument(
        "--cohort", nargs=3, action="append", metavar=("NAME", "FINAL", "SPLIT")
    )
    cli.add_argument("--grounding", nargs=2, action="append", metavar=("SEED", "PATH"))
    cli.add_argument("--batch", type=int, default=16)
    args = cli.parse_args()
    configure_determinism(True)
    device = torch.device("cuda")
    cache = GalleryCache(
        detection_root=args.detections, crop_root=args.crops, scene_root=args.scene
    )
    text = QueryTextCache(args.text)
    result = {}
    for seed, path in args.grounding:
        module = load_archive_grounding(path, device)
        for name, final, split in args.cohort:
            samples = inference_samples(split_samples(load_rcr_data(final), split))
            memberships = _fallback(samples, cache, text, module, device, args.batch)
            result[f"{name}/{seed}"] = {
                "sample_ids": [row["sample_id"] for row in samples],
                "membership": memberships,
            }
            print(name, seed, len(samples), file=sys.stderr, flush=True)
    torch.save(result, sys.stdout.buffer)


if __name__ == "__main__":
    main()
