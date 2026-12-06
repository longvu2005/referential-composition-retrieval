"""Profile production RCR retrieval from a trained checkpoint and frozen caches."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from rcr.common.config import load_config
from rcr.common.io import write_json
from rcr.proposed.retrieve import retrieve


class TransferAudit(TorchDispatchMode):
    """Count readbacks and dynamic CUDA shapes outside timed benchmark steps."""

    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        source = args[0] if args and isinstance(args[0], torch.Tensor) else None
        if source is not None:
            prefix = source.device.type
            if func == torch.ops.aten._local_scalar_dense.default:
                self.counts[f"{prefix}_scalar_reads"] += 1
            if func in (
                torch.ops.aten.nonzero.default,
                torch.ops.aten.masked_select.default,
            ):
                self.counts[f"{prefix}_dynamic_shapes"] += 1
            if func == torch.ops.aten.index.Tensor and any(
                isinstance(index, torch.Tensor) and index.dtype == torch.bool
                for index in args[1]
            ):
                self.counts[f"{prefix}_boolean_index"] += 1
            if func == torch.ops.aten._to_copy.default:
                target = torch.device(kwargs.get("device") or source.device)
                if source.device.type != target.type:
                    direction = f"{source.device.type}_to_{target.type}"
                    self.counts[direction] += 1
                    self.counts[f"{direction}_source_bytes"] += (
                        source.numel() * source.element_size()
                    )
        return func(*args, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/proposed.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--max-queries", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--output-dir", default="runs/gpu-profile")
    args = parser.parse_args(argv)
    if min(args.steps, args.max_queries, args.threads) < 1 or args.warmup < 0:
        parser.error("positive steps, max-queries and threads are required")
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    root = Path(args.output_dir)
    cfg["runtime"]["device"] = args.device
    cfg["split"], cfg["output"]["dir"] = args.split, str(root / "rankings")
    for _ in range(args.warmup):
        retrieve(cfg, max_queries=args.max_queries)
    results = []
    for _ in range(args.steps):
        output = retrieve(cfg, max_queries=args.max_queries)
        metadata = output["provenance"]
        results.append(
            {
                key: metadata.get(key)
                for key in (
                    "elapsed_seconds",
                    "timings_seconds",
                    "cuda_peak_allocated_bytes",
                    "cuda_peak_reserved_bytes",
                )
            }
        )
    if args.trace:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if args.device.startswith("cuda"):
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities) as trace:
            retrieve(cfg, max_queries=args.max_queries)
        trace.export_chrome_trace(str(root / "trace.json"))
    result = {
        "query_count": len(output["sample_ids"]),
        "gallery_size": len(output["gallery_ids"]),
        "elapsed_median_seconds": median(item["elapsed_seconds"] for item in results),
        "runs": results,
    }
    write_json(root / "profile.json", result)
    return result


if __name__ == "__main__":
    main()
