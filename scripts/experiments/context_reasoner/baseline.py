"""Capture integrated D+A4 using the production feature and ranking paths."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from rcr.common.config import load_config
from rcr.common.data import load_rcr_data, split_image_ids, split_inputs, split_samples
from rcr.common.io import sha256_file
from rcr.common.runtime import configure_determinism, numerical_runtime
from rcr.evaluation.evaluate import evaluate_retrieval_output
from rcr.evaluation.provenance import digest_json, retrieval_metadata
from rcr.proposed.cache.build import cache_paths
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.conditions import query_prompts
from rcr.proposed.nn.encoders import (
    NATIVE_TEXT_POLICY,
    NativeTextCache,
    QueryTextCache,
    check_encoder_config,
    encode_native_text,
)
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.ranking import retrieve_rankings
from rcr.proposed.retrieve import check_checkpoint_inputs, load_checkpoint


def native_prompts(args, texts, device):
    """Keep verified native vectors and store newly encoded prompts once."""
    path = args.native_text_cache / "index.pt"
    if not path.exists():
        known = NativeTextCache(args.reuse_native) if args.reuse_native else None
        texts = sorted({text for text in texts if text})
        reused = [text for text in texts if known is not None and text in known]
        missing = sorted(set(texts) - set(reused))
        fresh = encode_native_text(missing, device)
        cached = known.get(reused) if reused else fresh[:0]
        runtime = numerical_runtime(device)
        identity = digest_json(
            {
                "texts": texts,
                "runtime": runtime,
                "policy": NATIVE_TEXT_POLICY,
                "reused_cache": known.cache_id if known else None,
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        # The campaign keeps results on the client. The server needs just this
        # small index and one temporary copy during the atomic publish.
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                torch.save(
                    {
                        "policy": NATIVE_TEXT_POLICY,
                        "cache_id": identity,
                        "runtime": runtime,
                        "texts": reused + missing,
                        "vectors": torch.cat((cached, fresh)),
                    },
                    handle,
                )
                handle.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    prompts = NativeTextCache(args.native_text_cache)
    if prompts.missing(texts):
        raise ValueError("native bank lacks required prompts")
    return prompts


def capture(args):
    started = perf_counter()
    torch.set_num_threads(args.threads)
    configure_determinism()
    device = torch.device(args.device)
    cfg = load_config(args.config)
    cfg["split"] = args.split
    cfg["runtime"] = {"device": str(device), "deterministic": True}
    for key in (
        "final_dir",
        "detection_cache",
        "crop_cache",
        "scene_cache",
        "text_cache",
        "native_text_cache",
    ):
        cfg["data"][key] = str(getattr(args, key))
    cache_paths(cfg)
    check_encoder_config(cfg)
    data = load_rcr_data(args.final_dir)
    public = split_inputs(data, args.split)
    if args.query_ids is not None:
        chosen = json.loads(args.query_ids.read_text())
        by_id = {row["sample_id"]: row for row in public}
        if len(set(chosen)) != len(chosen) or not set(chosen) <= by_id.keys():
            raise ValueError("invalid locked query IDs")
        public = [by_id[qid] for qid in chosen]
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    cache.detections.check_config(cfg["detector"], current=True)
    tokens = QueryTextCache(args.text_cache)
    tokens.validate_samples(public)
    texts = [text for row in public for text in query_prompts(row)]
    prompts = native_prompts(args, texts, device)
    checkpoint, digest = load_checkpoint(args.checkpoint)
    cfg["checkpoint"] = str(args.checkpoint)
    check_checkpoint_inputs(checkpoint, cfg, cache, tokens, prompts)
    model = RCRModel.from_checkpoint(checkpoint, device)
    rows = []
    output = retrieve_rankings(
        public,
        cache,
        model,
        prompts,
        tokens,
        device,
        gallery_ids=split_image_ids(data, args.split),
        description=args.split,
        settings=cfg["retrieval"],
        collect=rows,
    )
    output["target_slots"] = [row["target_slots"].to(torch.int16) for row in rows]
    output["minimum_similarity"] = torch.stack([row["minimum"] for row in rows])
    output["selector_eligible"] = torch.tensor([row["eligible"] for row in rows])
    inputs = {
        key: sha256_file(Path(cfg["data"][key]) / "index.pt")
        for key in (
            "detection_cache",
            "crop_cache",
            "scene_cache",
            "text_cache",
            "native_text_cache",
        )
    }
    if args.reuse_native is not None:
        inputs["reused_native_text_cache"] = sha256_file(args.reuse_native / "index.pt")
    provenance = retrieval_metadata(
        data,
        cfg,
        output,
        checkpoint,
        checkpoint_sha256=digest,
        device=device,
        elapsed_seconds=perf_counter() - started,
        caches={
            **cache.signature(),
            "token_text": tokens.signature,
            "native_text": prompts.signature,
            "index_sha256": inputs,
        },
    )
    provenance["source_sha256"] = args.source_sha256
    output["provenance"] = provenance
    labels = {s["sample_id"]: s for s in split_samples(data, args.split)}
    metrics = evaluate_retrieval_output(
        data, [labels[qid] for qid in output["sample_ids"]], output, split=args.split
    )
    print(
        json.dumps(
            {
                "seed": model.seed,
                "full_map": metrics["overall"]["full_map"],
                "query_count": len(public),
                "gallery_count": len(output["gallery_ids"]),
                "elapsed_seconds": provenance["elapsed_seconds"],
            }
        ),
        flush=True,
    )
    return {"output": output, "metrics": metrics}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/proposed.yaml"))
    cli.add_argument("--split", required=True, choices=("train", "val"))
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--threads", type=int, default=3)
    cli.add_argument("--source-sha256", required=True)
    for flag in (
        "final-dir",
        "detection-cache",
        "crop-cache",
        "scene-cache",
        "text-cache",
        "native-text-cache",
        "checkpoint",
    ):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--reuse-native", type=Path)
    cli.add_argument("--query-ids", type=Path)
    args = cli.parse_args()
    with redirect_stdout(sys.stderr):
        artifact = capture(args)
    torch.save(artifact, sys.stdout.buffer)


if __name__ == "__main__":
    main()
