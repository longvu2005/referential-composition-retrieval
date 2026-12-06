"""Check the RCR numerical runtime and optionally load the frozen feature caches."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from rcr.common.config import load_config
from rcr.common.data import load_rcr_inputs, split_inputs
from rcr.common.io import write_json
from rcr.common.runtime import numerical_runtime, resolve_device, seed_everything
from rcr.proposed.cache.build import check_cache_config, check_query_text_config
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.nn.encoders import QueryTextCache
from rcr.proposed.nn.model import RCRModel


def environment_report(cfg, device):
    try:
        a = torch.ones(16, 16, device=device)
        valid = bool((a @ a == 16).all())
        return {"runtime": numerical_runtime(device), "matmul": valid}
    except RuntimeError as error:
        return {"device": str(device), "error": str(error)}


@torch.inference_mode()
def cache_report(cfg, device, *, batches, repeats):
    paths = cfg["data"]
    data = load_rcr_inputs(paths["final_dir"], paths["image_root"])
    samples = split_inputs(data, "train")
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    check_cache_config(cache, cfg, current_detections=True)
    check_query_text_config(cache, cfg)
    text = QueryTextCache(paths["text_cache"])
    model = (
        RCRModel.from_config(
            cfg["model"],
            input_dim=cache.scene_dim,
            person_input_dim=cache.person_dim,
            text_input_dim=text.dim,
        )
        .to(device)
        .eval()
    )
    phases = []
    query = cfg["retrieval"]["query_batch_size"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(repeats):
        started = perf_counter()
        for start in range(0, min(len(samples), query * batches), query):
            rows = samples[start : start + query]
            indices = torch.tensor([cache.by_id[row["query_image_id"]] for row in rows])
            persons, mask = cache.load_persons(indices)
            batch = {
                key: value.to(device)
                for key, value in text.batch(rows, conditions=False).items()
            }
            model.encode_query(
                cache.load_evidence(indices).to(device),
                persons.to(device),
                mask.to(device),
                batch,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        phases.append(perf_counter() - started)
    return {
        "queries": min(len(samples), query * batches),
        "elapsed_seconds": phases,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/proposed.yaml")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--cache-batches", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", default="runs/gpu-diagnostics/report.json")
    args = parser.parse_args(argv)
    if args.cache_batches < 0 or min(args.repeats, args.threads) < 1:
        parser.error("invalid diagnostic work limits")
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    cfg["runtime"]["device"] = args.device
    seed_everything(cfg["train"]["seed"], deterministic=cfg["runtime"]["deterministic"])
    device = resolve_device(cfg)
    report = environment_report(cfg, device)
    if report.get("matmul") and args.cache_batches:
        report["cache"] = cache_report(
            cfg, device, batches=args.cache_batches, repeats=args.repeats
        )
    write_json(Path(args.output), report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
