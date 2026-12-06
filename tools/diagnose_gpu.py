"""Check the numerical runtime, frozen D + A4 caches and an optional checkpoint."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from rcr.common.config import load_config
from rcr.common.data import load_rcr_inputs, split_image_ids, split_inputs
from rcr.common.io import write_json
from rcr.common.runtime import numerical_runtime, resolve_device


def environment_report(device):
    try:
        a = torch.ones(16, 16, device=device)
        return {
            "runtime": numerical_runtime(device),
            "matmul": bool((a @ a == 16).all()),
        }
    except RuntimeError as error:
        return {"device": str(device), "error": str(error)}


def cache_report(cfg, split):
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.nn.encoders import NativeTextCache, QueryTextCache

    started = perf_counter()
    data = load_rcr_inputs(cfg["data"]["final_dir"], cfg["data"]["image_root"])
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    samples = split_inputs(data, split)
    gallery = [cache.by_id[image] for image in split_image_ids(data, split)]
    references = [cache.by_id[row["query_image_id"]] for row in samples]
    cache.require(gallery, references)
    QueryTextCache(cfg["data"]["text_cache"]).validate_samples(samples)
    prompts = NativeTextCache(cfg["data"]["native_text_cache"])
    from rcr.proposed.conditions import query_prompts

    missing = prompts.missing(text for row in samples for text in query_prompts(row))
    return {
        "split": split,
        "queries": len(samples),
        "gallery": len(gallery),
        "caches": cache.signature(),
        "missing_native_prompts": len(missing),
        "seconds": perf_counter() - started,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/proposed.yaml")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--caches", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    device = resolve_device(cfg)
    report = {"environment": environment_report(device)}
    if args.caches:
        report["caches"] = cache_report(cfg, args.split)
    if args.checkpoint:
        from rcr.proposed.nn.model import RCRModel
        from rcr.proposed.retrieve import load_checkpoint

        checkpoint, digest = load_checkpoint(args.checkpoint)
        model = RCRModel.from_checkpoint(checkpoint, device)
        report["checkpoint"] = {
            "sha256": digest,
            "architecture_version": model.architecture_version,
            "seed": model.seed,
            "mode": checkpoint["training"].get("mode"),
            "recipe": model.recipe,
        }
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.output:
        write_json(Path(args.output), report)
    return report


if __name__ == "__main__":
    main()
