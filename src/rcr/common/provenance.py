"""Recording-only provenance shared by grounding, coarse and frozen evidence."""

import hashlib
import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import numerical_runtime

REPOSITORY = Path(__file__).resolve().parents[3]
# Pin the inventory itself. Editing the exception list or a reference hash must
# never make a changed training source look like the original campaign.
INVENTORY_SHA256 = "b64cbb490ed949b7736a32ef31cc29753ba61bdb30aaebf3b0a5bcdaad12c5e3"


def _inventory():
    path = REPOSITORY / "configs/main_source.json"
    if not path.is_file() or sha256_file(path) != INVENTORY_SHA256:
        return None
    return json.loads(path.read_text())


def _sources():
    root = REPOSITORY / "src/rcr"
    for path in sorted(root.rglob("*.py")):
        if not path.name.startswith("._") and "__pycache__" not in path.parts:
            yield str(path.relative_to(root)), path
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
        yield name, REPOSITORY / name


@lru_cache(maxsize=1)
def source_digest() -> str:
    """Keep the original path/byte stream as the fallback, including additions."""
    digest = hashlib.sha256()
    actual = {}
    for label, path in _sources():
        data = path.read_bytes()
        digest.update(label.encode())
        digest.update(data)
        actual[str(path.relative_to(REPOSITORY))] = hashlib.sha256(data).hexdigest()
    inventory = _inventory()
    if inventory:

        def protected(files):
            return {
                k: v
                for k, v in files.items()
                if not any(
                    k == p or (p.endswith("/") and k.startswith(p))
                    for p in inventory["extension"]
                )
            }

        if protected(actual) == protected(inventory["files"]):
            return inventory["source_digest"]
    return digest.hexdigest()


def extension_digest():
    inventory = _inventory()
    if not inventory or source_digest() != inventory["source_digest"]:
        raise ValueError("main source inventory or protected sources differ")
    digest = hashlib.sha256()
    for name in inventory["extension"]:
        root = REPOSITORY / name
        for path in sorted(root.rglob("*")) if name.endswith("/") else [root]:
            if (
                path.name.startswith("._")
                or "__pycache__" in path.parts
                or path.name == ".DS_Store"
                or path.is_dir()
            ):
                continue
            digest.update(str(path.relative_to(REPOSITORY)).encode() + b"\0")
            digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def fit_extension(directory, *, create=False):
    """Bind the extension before normalization/fit, never adopt an old output."""
    directory = Path(directory)
    path = directory / "extension.json"
    record = {"extension_digest": extension_digest()}
    if create and not path.exists():
        if any(p for p in directory.glob("*") if not p.name.startswith("._")):
            raise ValueError(f"unversioned ablation fit: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        write_json(path, record)
    if not path.exists() or json.loads(path.read_text()) != record:
        raise ValueError(f"ablation extension differs: {directory}")
    return path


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
