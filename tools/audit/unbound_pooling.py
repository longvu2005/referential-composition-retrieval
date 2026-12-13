"""Measure synthetic CPU unbound pooling in fresh processes, including native RSS."""

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path


def worker(mode, n):
    import torch
    from torch import nn

    from rcr.whoweave.ablation.unbound_pooling import unbound_pool
    from rcr.whoweave.rerank.model import PersonEvidencePooling

    torch.manual_seed(7)
    encoder = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
    x = torch.randn(n, 3, 3, requires_grad=True)
    local = torch.zeros(n, dtype=torch.long)
    member = torch.ones(1, 3, dtype=torch.bool)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    started = time.perf_counter()
    if mode == "unbound":
        z = unbound_pool(encoder, x, local, member, 1, 1)
    elif mode == "brute":
        pairs = torch.cat(
            (
                x[:, :, 0][:, None, :, None].expand(n, n, 3, 1),
                x[:, :, 1:][None].expand(n, n, 3, 2),
            ),
            -1,
        )
        e = encoder(pairs.reshape(n * n, 3, 3))
        z = torch.cat((e.sum(0) / (n * (n + 1)), e.amax(0)), -1).mean(0)
    else:
        z = PersonEvidencePooling()(encoder(x), local, member, 1, 1)
    z.square().sum().backward()
    seconds = time.perf_counter() - started
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    return {
        "torch": torch.__version__,
        "mode": mode,
        "detections": n,
        "members": 3,
        "chunk_pairs": 256,
        "forward_backward_seconds": seconds,
        "peak_rss_mib": rss / divisor,
        "peak_rss_increment_mib": (rss - before) / divisor,
        "baseline_rss_mib": before / divisor,
        "output_checksum": float(z.detach().sum()),
        "threads": torch.get_num_threads(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=("bound", "unbound", "brute"))
    parser.add_argument("--detections", type=int, default=32)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.detections)))
        return
    if args.output is None:
        parser.error("--output is required")
    measurements = []
    for n in (16, 64, 128):
        for mode in ("bound", "unbound", "brute"):
            child = subprocess.run(
                [sys.executable, __file__, "--worker", mode, "--detections", str(n)],
                text=True,
                capture_output=True,
                check=True,
            )
            measurements.append(json.loads(child.stdout))
    args.output.write_text(
        json.dumps(
            {
                "synthetic_only": True,
                "torch": measurements[0]["torch"],
                "platform": platform.platform(),
                "measurements": measurements,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
