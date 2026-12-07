"""In-memory GPU smoke of the production D + A4 path on the pilot export.

The GPU disk is full, so caches are read in place, native prompts are kept in
memory and every result is streamed to stdout as one torch payload.
"""

import argparse
import io
import sys
from time import perf_counter

import torch

from rcr.common.config import load_config, override_config, parse_overrides
from rcr.common.data import load_rcr_data, split_image_ids, split_inputs, split_samples
from rcr.common.runtime import configure_determinism, numerical_runtime, seed_everything
from rcr.evaluation.evaluate import evaluate_retrieval_output
from rcr.proposed.cache.build import split_prompts
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.nn.encoders import NativeTextCache, QueryTextCache, encode_native_text
from rcr.proposed.nn.model import RCRModel, build_checkpoint
from rcr.proposed.ranking import retrieve_rankings
from rcr.proposed.replay import replay_rankings
from rcr.proposed.retrieve import check_checkpoint_inputs, load_checkpoint


def log(*values):
    print(*values, file=sys.stderr, flush=True)


def evaluate(data, output):
    rows = split_samples(data, "val")
    metrics = evaluate_retrieval_output(data, rows, output, split="val")
    return {key: value for key, value in metrics.items() if key != "per_query"}


def retrieve(cfg, data, cache, model, prompts, text, device):
    started = perf_counter()
    output = retrieve_rankings(
        split_inputs(data, "val"),
        cache,
        model,
        prompts,
        text,
        device,
        gallery_ids=split_image_ids(data, "val"),
        settings=cfg["retrieval"],
    )
    seconds = perf_counter() - started
    keep = (
        "sample_ids",
        "gallery_ids",
        "query_image_indices",
        "coarse_rankings",
        "coarse_topm",
        "rankings",
        "components",
        "base_scores",
        "confidence",
        "context_support",
        "h_bound",
        "h_unbound",
        "context_center",
        "context_readout",
        "final_scores",
        "coverage",
        "routes",
        "selector_confidence",
        "score_schema_version",
        "score_config",
        "timings_seconds",
    )
    return {key: output[key] for key in keep}, seconds


def train_in_memory(cfg, data, cache, prompts, text, device):
    from rcr.proposed.grounding_training import fit_grounding
    from rcr.proposed.identity import (
        identity_training_slots,
        train_identity_projections,
    )
    from rcr.proposed.selector_training import Examples, fit_selector, selector_examples
    from rcr.proposed.supervision import TrainIdentityLabels, identity_codes
    from rcr.proposed.train import (
        _calibrate,
        contracts_record,
        train_slot_labels,
    )

    seed = cfg["train"]["seed"]
    seed_everything(seed, deterministic=True)
    labels = TrainIdentityLabels(data, cache.detections, settings=cfg["supervision"])
    codes = identity_codes(data)
    images = [cache.by_id[i] for i in split_image_ids(data, "train")]
    samples = split_samples(data, "train")
    started = perf_counter()
    grounding, grounding_report = fit_grounding(
        samples,
        cache,
        text,
        labels,
        seed,
        cfg["model"]["grounding"],
        cfg["train"]["grounding"],
        device,
    )
    slot_labels = train_slot_labels(cache, labels, codes, images)
    tables = identity_training_slots(cache.slots(images), slot_labels, cache.head_valid)
    weights, identity_report = train_identity_projections(
        cache.crops.body,
        cache.crops.head,
        slot_labels,
        tables,
        seed,
        cfg["train"]["identity"],
        device,
    )
    log("identity", identity_report, perf_counter() - started)
    rows = selector_examples(
        samples,
        cache,
        labels,
        cfg["train"]["selector"]["holdout_album_modulus"],
        lambda image: True,
    )
    state, report = fit_selector(
        Examples(rows, cache, prompts, device), seed, cfg["train"]["selector"]
    )
    log("selector", report["epoch"], report["calibration"])
    common = {
        "seed": seed,
        "encoder": {"image": cfg["image_encoder"], "text": cfg["text_encoder"]},
        "detector": cfg["detector"],
        "contracts": contracts_record(),
        "identity": weights,
        "selector": {
            "state": state,
            "null": report["calibration"]["null"],
            "null_offset": report["calibration"]["null_offset"],
            "epoch": report["epoch"],
        },
        "grounding": grounding,
        "recipe": cfg["recipe"],
    }
    provisional = build_checkpoint(
        **common,
        calibration={"confidence": None, "identity_margin": 1.0, "context_scale": 1.0},
        training={"mode": "provisional"},
        provenance={},
    )
    model = RCRModel.from_checkpoint(provisional, device)
    values, calibration_report = _calibrate(
        cfg, data, cache, model, prompts, text, labels, codes, device
    )
    log(
        "calibration",
        calibration_report,
        values["identity_margin"],
        values["context_scale"],
    )
    checkpoint = build_checkpoint(
        **common,
        calibration=values,
        training={
            "mode": "trained",
            "initialization": "random",
            "train_queries": len(samples),
            "grounding_report": grounding_report,
            "identity_report": identity_report,
            "selector_report": {k: v for k, v in report.items() if k != "history"},
            "calibration_report": calibration_report,
            "seconds": perf_counter() - started,
        },
        provenance={"scope": "GPU smoke on the configured TRAIN export"},
    )
    return checkpoint


def main():
    from no_legacy_run import BLOCKED, LEGACY, Block

    blocker = Block()
    sys.meta_path.insert(0, blocker)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True)
    cli.add_argument("--set", nargs="+", default=[])
    cli.add_argument("--checkpoints", nargs="*", default=[])
    cli.add_argument("--train", action="store_true")
    args = cli.parse_args()
    cfg = override_config(load_config(args.config), parse_overrides(args.set))
    configure_determinism(True)
    device = torch.device("cuda")
    data = load_rcr_data(cfg["data"]["final_dir"], cfg["data"]["image_root"])
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    text = QueryTextCache(cfg["data"]["text_cache"])
    _, texts = split_prompts(data, ["train", "val"])
    texts = list(dict.fromkeys(t for t in texts if t))
    started = perf_counter()
    vectors = encode_native_text(texts, device)
    prompts = NativeTextCache.from_vectors(
        texts, vectors, cache_id="in-memory", runtime=numerical_runtime(device)
    )
    payload = {
        "runtime": numerical_runtime(device),
        "native_prompts": len(texts),
        "native_seconds": perf_counter() - started,
        "caches": cache.signature(),
        "runs": {},
    }
    log("native prompts", len(texts))
    checkpoints = []
    for path in args.checkpoints:
        checkpoint, digest = load_checkpoint(path)
        checkpoints.append((f"imported-seed-{checkpoint['seed']}", checkpoint, digest))
    if args.train:
        checkpoint = train_in_memory(cfg, data, cache, prompts, text, device)
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        payload["trained_checkpoint"] = buffer.getvalue()
        checkpoints.append((f"trained-seed-{checkpoint['seed']}", checkpoint, None))
    for name, checkpoint, digest in checkpoints:
        check_checkpoint_inputs(checkpoint, cfg, cache, text, prompts)
        model = RCRModel.from_checkpoint(checkpoint, device)
        output, seconds = retrieve(cfg, data, cache, model, prompts, text, device)
        report = evaluate(data, output)
        payload["runs"][name] = {
            "checkpoint_sha256": digest,
            "fingerprint": checkpoint["fingerprint"],
            "output": output,
            "metrics": report,
            "seconds": seconds,
            "replay": replay_rankings(output),
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(device),
        }
        log(name, report["overall"]["full_map"], seconds)
    payload["legacy_modules_loaded"] = sorted(
        name for name in sys.modules if name.split(".")[0] in BLOCKED or name in LEGACY
    )
    torch.save(payload, sys.stdout.buffer)


if __name__ == "__main__":
    main()
