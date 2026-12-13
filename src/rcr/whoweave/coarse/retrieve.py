"""Rank complete galleries by the selected identity and caption scoring rule."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from rcr.common.config import save_config
from rcr.common.data import (
    load_rcr_data,
    load_rcr_inputs,
    split_fingerprint,
    split_image_ids,
    split_inputs,
)
from rcr.common.io import (
    coarse_output_directory,
    save_coarse_rankings,
    write_coarse_summary,
)
from rcr.common.protocol import require_test_access, test_gate_record
from rcr.common.provenance import artifact_provenance, record_artifact
from rcr.common.runtime import configure_determinism, resolve_device
from rcr.evaluation.provenance import retrieval_metadata
from rcr.whoweave import PUBLIC_TEXT_POLICY
from rcr.whoweave.coarse.contracts import SCORING_KEYS, validate_checkpoint_contract
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
from rcr.whoweave.coarse.model import CoarseRetrievalModel
from rcr.whoweave.coarse.ranking import retrieve_rankings
from rcr.whoweave.features.build import cache_paths
from rcr.whoweave.features.encoders import (
    PooledTextCache,
    check_encoder_config,
    image_encoder_record,
)
from rcr.whoweave.features.store import GalleryCache, gallery_cache_options

if TYPE_CHECKING:
    from rcr.common.data import RCRData


def load_checkpoint(path: str | Path) -> tuple[dict, str]:
    """Load a coarse checkpoint and hash the same serialized bytes."""
    path = Path(path)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
    validate_checkpoint_contract(checkpoint)
    return checkpoint, digest


def check_checkpoint_inputs(
    checkpoint: dict, cfg: dict, cache: GalleryCache, prompts: PooledTextCache
) -> None:
    """Reject a checkpoint whose encoders, detector or feature contracts differ."""
    from rcr.whoweave.coarse.contracts import contracts_record

    if checkpoint["encoder"] != {
        "image": cfg["image_encoder"],
        "text": cfg["text_encoder"],
    }:
        raise ValueError("checkpoint SigLIP 2 encoders differ from the configuration")
    if (
        checkpoint["detector"] != cfg["detector"]
        or cfg["detector"] != cache.detections.detector
    ):
        raise ValueError("checkpoint detector provenance differs from the caches")
    if checkpoint["scoring"] != cfg["coarse"]["scoring"]:
        raise ValueError(
            "configured S_init weights or shortlist size differ from selection"
        )
    if checkpoint["contracts"] != contracts_record():
        raise ValueError("checkpoint feature contracts differ from this source")
    if cache.encoder != image_encoder_record(cfg):
        raise ValueError("crop/scene image encoder differs from the checkpoint")
    if prompts.signature["policy"] != checkpoint["contracts"]["native_text_policy"]:
        raise ValueError("native text policy differs from the checkpoint")


def check_validation_selection(
    cfg: dict, checkpoint_sha256: str, scoring: dict, data: RCRData
) -> None:
    """Bind retrieval and evidence to the same VAL-selected checkpoint."""
    if (
        cfg.get("selected_checkpoint_sha256") != checkpoint_sha256
        or cfg.get("selected_validation_sha256") != split_fingerprint(data, "val")
        or cfg.get("selected_text_policy") != PUBLIC_TEXT_POLICY
        or cfg.get("selected_retrieval") != {key: scoring[key] for key in SCORING_KEYS}
    ):
        raise ValueError(
            "retrieval requires the unchanged validation-selected "
            "checkpoint, scoring and validation fingerprint"
        )


def retrieve(cfg: dict) -> dict:
    """Rank the full gallery with the VAL-selected identity checkpoint."""
    if cfg["split"] == "test":
        require_test_access(cfg)
    started = perf_counter()
    configure_determinism(cfg["runtime"]["deterministic"])
    device = resolve_device(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cache_paths(cfg)
    check_encoder_config(cfg)
    if cfg["split"] == "test":
        from rcr.whoweave.features.test_inputs import (
            test_input_config,
            verify_test_features,
        )

        cfg = test_input_config(cfg)
        verify_test_features(cfg)
    checkpoint, checkpoint_sha256 = load_checkpoint(cfg["coarse"]["checkpoint"])
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    model = CoarseRetrievalModel.from_checkpoint(checkpoint, memberships)
    data_cfg = cfg["data"]
    data = load_rcr_data(data_cfg["final_dir"], data_cfg["image_root"])
    if cfg["split"] == "test":
        public = load_rcr_inputs(
            data_cfg["final_dir"], data_cfg["image_root"], splits=("test",), cfg=cfg
        )
        data.samples_by_id.update(public.samples_by_id)
    split = cfg["split"]
    if split == "test":
        from rcr.whoweave.evidence import validate_splits

        validate_splits(cfg, [split])
    if split:
        check_validation_selection(cfg, checkpoint_sha256, model.scoring, data)
    samples = split_inputs(data, split)
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    cache.detections.check_config(cfg["detector"])
    if split == "test":
        from rcr.whoweave.evidence.candidate_bank import native_prompts

        prompts = native_prompts(cfg, samples, device)
    else:
        prompts = PooledTextCache(data_cfg["pooled_text_cache"])
    check_checkpoint_inputs(checkpoint, cfg, cache, prompts)
    output = retrieve_rankings(
        samples,
        cache,
        model,
        prompts,
        device,
        gallery_ids=split_image_ids(data, split),
    )
    if split == "test":
        data = load_rcr_data(
            data_cfg["final_dir"],
            data_cfg["image_root"],
            splits=("val", "test"),
            cfg=cfg,
        )
    metadata = retrieval_metadata(
        data,
        cfg,
        output,
        checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        device=device,
        elapsed_seconds=perf_counter() - started,
        caches={
            **cache.signature(),
            "membership_sha256": memberships.sha256,
            "native_text": prompts.signature,
        },
    )
    if device.type == "cuda":
        metadata.update(
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    output["provenance"] = metadata
    directory = coarse_output_directory(cfg)
    save_coarse_rankings(directory, output, metadata)
    provenance = artifact_provenance(
        cfg,
        device,
        seeds={"coarse": checkpoint["seed"]},
        membership_sha256=memberships.sha256,
    )
    if split == "test":
        provenance["test_gate"] = test_gate_record()
    for name in ("rankings.pt", "run.json"):
        record_artifact(directory / name, provenance)
    print(f"Saved {directory}/rankings.pt", flush=True)
    return output


def run_coarse_evaluation(cfg: dict, entrypoint: str | Path) -> list[dict]:
    """Retrieve, evaluate and export a coarse split with one effective config."""
    root = Path(cfg["coarse"]["output_dir"])
    path = root / "run_config.yaml"
    save_config(path, cfg)

    def stage(command, *options):
        print(f"Running {command}", flush=True)
        subprocess.run(
            [sys.executable, str(entrypoint), command, "--config", str(path), *options],
            check=True,
        )

    stage("retrieve-coarse")
    stage("evaluate-coarse")
    directory = coarse_output_directory(cfg)
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    rows = [
        {
            "method": "whoweave",
            "split": cfg["split"],
            "checkpoint": cfg["coarse"]["checkpoint"],
            **metrics["overall"],
        }
    ]
    write_coarse_summary(root, rows)
    return rows
