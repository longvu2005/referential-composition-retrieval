"""Recording-only provenance shared by grounding, coarse and frozen evidence."""

import hashlib
import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import numerical_runtime


@lru_cache(maxsize=1)
def source_digest() -> str:
    """Hash production Python sources by relative path and exact file contents."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if path.name.startswith("._") or "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    repository = root.parents[1]
    for name in (
        "tools/run.py",
        "tools/probes.py",
        "tools/sigir.py",
        "tools/sigir_report.py",
        "scripts/whoweave.bash",
        "configs/whoweave.yaml",
        "configs/sigir_matrix.json",
        "pyproject.toml",
        "src/rcr/common/config_schema.json",
        "requirements/whoweave-environment.json",
    ):
        digest.update(name.encode())
        digest.update((repository / name).read_bytes())
    return digest.hexdigest()


def config_digest(cfg: dict) -> str:
    """SHA-256 of the complete effective configuration, with sorted keys."""
    from rcr.common.config import scientific_config

    if cfg.get("schema") == "whoweave-config-5" and "data" in cfg:
        cfg = scientific_config(cfg)
    return hashlib.sha256(
        json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def artifact_provenance(
    cfg: dict, device, *, seeds: dict, membership_sha256: str | None = None
) -> dict:
    """Record the snapshot bytes and numerical environment without reading labels."""
    from rcr.common.config import runtime_config

    samples = Path(cfg["data"]["final_dir"]) / "samples.jsonl"
    with samples.open("rb") as handle:
        md5 = hashlib.file_digest(handle, "md5").hexdigest()
    from rcr.common.bpjdet import REVISION, SHA256
    from rcr.evaluation.provenance import runtime_metadata
    from rcr.whoweave.features.encoders import SIGLIP_REVISION

    directory = Path(cfg["data"]["final_dir"])
    files = [
        directory / name
        for name in (
            "manifest.json",
            "images.jsonl",
            "gallery.jsonl",
            "head_boxes.jsonl",
        )
    ]
    files += sorted((directory / "splits").glob("*.txt"))
    snapshot = {
        str(path.relative_to(directory)): sha256_file(path)
        for path in files
        if path.is_file()
    }
    pretrained = pretrained_hashes(SIGLIP_REVISION)
    return {
        **runtime_metadata(__import__("torch").device(device)),
        "resolved_config": cfg,
        "runtime_overrides": runtime_config(cfg),
        "config_digest": config_digest(cfg),
        "data_snapshot": {"sha256": sha256_file(samples), "md5": md5},
        "source_digest": source_digest(),
        "dataset_files_sha256": snapshot,
        "pretrained": {
            "bpjdet_revision": REVISION,
            "bpjdet_weights_sha256": SHA256,
            "siglip_revision": SIGLIP_REVISION,
            "siglip_files_sha256": pretrained,
        },
        "membership_sha256": membership_sha256,
        "seeds": seeds,
        "deterministic": cfg["runtime"]["deterministic"],
        "runtime": numerical_runtime(device),
        "created_at": datetime.now(UTC).isoformat(),
    }


@lru_cache(maxsize=4)
def pretrained_hashes(revision):
    """Pinned pretrained bytes are immutable for the lifetime of one process."""
    pretrained = {}
    repository = Path(__file__).resolve().parents[3]
    for root in (repository / "cache/hf-hub", Path.home() / ".cache/huggingface/hub"):
        location = (
            root / "models--google--siglip2-base-patch16-256/snapshots" / revision
        )
        if location.is_dir():
            pretrained = {
                path.name: sha256_file(path)
                for path in sorted(location.iterdir())
                if path.is_file() and not path.name.startswith("._")
            }
            break
    return pretrained


def record_artifact(path: str | Path, provenance: dict) -> None:
    """Write a sidecar so existing tensor/cache serialization remains unchanged."""
    path = Path(path)
    write_json(
        path.with_name(path.name + ".provenance.json"),
        {**provenance, "artifact_sha256": sha256_file(path)},
    )
