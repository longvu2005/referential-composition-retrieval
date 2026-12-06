"""Prepare only the new normalized condition rows for the listed cohorts."""
import argparse
from itertools import chain
from pathlib import Path
from time import perf_counter

import torch

from rcr.common.data import inference_samples
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.proposed.nn.encoders import QueryTextCache, prepare_text_cache

from cohorts import load_cohort, load_pairs
from inputs import Paths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cohorts", nargs="+", default=["train", "dev"])
    args = ap.parse_args()
    paths = Paths(Path("/workspace/runs"), Path("/dev/shm"), args.output.resolve())
    configure_determinism()
    torch.set_num_threads(3)
    device = torch.device("cuda")
    started = perf_counter()
    for name in args.cohorts:
        data, rows, split = load_cohort(paths.pilot, paths.extra / "final", name)
        catalog = load_pairs(paths.output / f"catalog-{name}.json", data, split)
        public = inference_samples(rows)
        negatives = [item["negative"] for item in catalog.values()]
        root = paths.output / f"text-{name}"
        prepare_text_cache({}, public, negatives, root, device,
                           pointer_binding=True, selections=False)
        cache = QueryTextCache(root, pointer_binding=True)
        for row in chain(public, negatives):
            cache.batch([row], selections=False)
        write_json(paths.output / f"text-{name}-provenance.json", {
            **cache.signature, "index_sha256": sha256_file(root / "index.pt"),
            "rows": len(cache.keys), "cohort": name, "seconds": perf_counter() - started,
            "bytes": sum(path.stat().st_size for path in root.rglob("*.pt")),
        })


if __name__ == "__main__":
    main()
