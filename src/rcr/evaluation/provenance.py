"""Small, shared provenance records; never used to choose hyperparameters."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from contextlib import suppress
from datetime import UTC, datetime
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import machine, python_version, release, system
from shutil import which
from subprocess import DEVNULL, PIPE, Popen

from rcr.common.data import split_fingerprint
from rcr.dataset.cases import CASE_TYPES

PROTOCOL = "rcr-id-full-v1"
BENCHMARK_FIELDS = (
    "dataset_version",
    "dataset_sha256",
    "split",
    "split_sha256",
    "sample_ids_sha256",
    "gallery_ids_sha256",
    "num_queries",
    "num_gallery",
    "case_counts",
    "evaluation_protocol",
    "self_exclusion",
    "ranking_scope",
)


def digest_json(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def benchmark_metadata(data, split, output) -> dict:
    """Fingerprint annotations and ordered inputs, independently of file paths.

    The dataset digest is for cross-run checks only. Model and weight selection
    use the validation split fingerprint.
    """
    counts = Counter(
        data.samples_by_id[sample_id]["case_type"] for sample_id in output["sample_ids"]
    )
    manifest = getattr(data, "manifest", {})
    return {
        "dataset_version": manifest.get("version"),
        "dataset_sha256": digest_json(
            {
                "manifest": manifest,
                "samples": data.samples,
                "images": data.images_by_id,
                "gallery": data.gallery_ids,
                "heads": data.gt_head_boxes_by_image,
                "splits": data.splits,
            }
        ),
        "split": split,
        "split_sha256": split_fingerprint(data, split),
        "sample_ids_sha256": digest_json(output["sample_ids"]),
        "gallery_ids_sha256": digest_json(output["gallery_ids"]),
        "num_queries": len(output["sample_ids"]),
        "num_gallery": len(output["gallery_ids"]),
        "case_counts": {case: counts[case] for case in CASE_TYPES},
        "evaluation_protocol": PROTOCOL,
        "self_exclusion": "query_image",
        "ranking_scope": "complete_split_gallery",
    }


def retrieval_metadata(
    data,
    cfg: dict,
    output: dict,
    checkpoint: dict,
    *,
    checkpoint_sha256: str,
    device,
    elapsed_seconds: float,
    caches: dict | None = None,
) -> dict:
    """Describe rankings from a validated checkpoint and its frozen inputs."""
    return {
        "method": "whoweave",
        "config": cfg,
        "retrieval": cfg.get("coarse", {}).get("retrieve", {}),
        "score_schema_version": output["score_schema_version"],
        "score_config": output["score_config"],
        "scoring": checkpoint["scoring"],
        "calibration": checkpoint["calibration"],
        "checkpoint": str(cfg["coarse"]["checkpoint"]),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_fingerprint": checkpoint["fingerprint"],
        "checkpoint_mode": checkpoint["training"].get("mode"),
        "checkpoint_seed": checkpoint["seed"],
        "architecture_version": checkpoint["architecture_version"],
        "checkpoint_provenance": checkpoint["provenance"],
        "validation_sha256": split_fingerprint(data, "val"),
        **benchmark_metadata(data, cfg["split"], output),
        **runtime_metadata(device),
        "caches": caches or {},
        "grounding_statuses": dict(Counter(output.get("grounding_statuses", []))),
        "query_subset": len(output["sample_ids"]) != len(data.splits[cfg["split"]]),
        "elapsed_seconds": elapsed_seconds,
        "timings_seconds": output.get("timings_seconds", {}),
    }


@lru_cache(maxsize=1)
def git_snapshot():
    """One source snapshot per process; all commands are read-only and spawn-safe."""
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        try:
            with Popen(
                [which("git") or "/usr/bin/git", "-C", str(root), *args],
                stdout=PIPE,
                stderr=DEVNULL,
                close_fds=False,
            ) as process:
                stdout, _ = process.communicate()
                return stdout.decode().strip() if process.returncode == 0 else None
        except OSError:
            return None

    return git("rev-parse", "HEAD"), git(
        "status", "--porcelain", "--untracked-files=normal"
    )


def runtime_metadata(device) -> dict:
    """Record the checkout and installed versions without importing models."""
    import torch

    packages = {}
    for name in (
        "torch",
        "torchvision",
        "numpy",
        "Pillow",
        "transformers",
        "scipy",
        "PyYAML",
    ):
        with suppress(PackageNotFoundError):
            packages[name] = version(name)
    commit, dirty = git_snapshot()
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": commit,
        "git_dirty": bool(dirty) if dirty is not None else None,
        "runtime": {
            "python": python_version(),
            "platform": f"{system()} {release()} {machine()}",
            "device": str(device),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
            "packages": packages,
        },
    }
