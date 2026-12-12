"""Save tensor artifacts atomically, check disk space and hash nested tensor content."""

import errno
import hashlib
import json
import shutil
from pathlib import Path

import torch


def tensor_bytes(value) -> int:
    """Count distinct tensor storages, including shared views, once."""
    storages = {}

    def visit(item):
        if isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            storages[(item.device, storage.data_ptr())] = storage.nbytes()
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, list | tuple):
            for child in item:
                visit(child)

    visit(value)
    return sum(storages.values())


def require_disk_space(directory: Path, size: int) -> None:
    """Keep a margin for serialization metadata, logs and filesystem overhead."""
    required = size + max(64 * 1024**2, size // 10)
    free = shutil.disk_usage(directory).free
    if free < required:
        raise OSError(
            errno.ENOSPC,
            f"Not enough disk space in {directory}: need about "
            f"{required / 1024**3:.2f} GiB free, found {free / 1024**3:.2f} GiB. "
            "Free space or move the cache/run before retrying.",
        )


def save_torch(value, path: Path) -> None:
    """Never replace a complete file with a partially written checkpoint/shard."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    try:
        require_disk_space(path.parent, tensor_bytes(value))
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def remove_shards(directory: Path) -> None:
    """Remove temporary files after publishing their packed cache index."""
    for shard in directory.iterdir():
        # macOS can remove a shard's AppleDouble sidecar with the shard.
        shard.unlink(missing_ok=True)
    directory.rmdir()


def tensor_digest(value):
    """Stable digest of nested tensors and JSON values, independent of paths."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous().reshape(-1)
            digest.update(f"T{tensor.dtype}{tuple(item.shape)}".encode())
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"{")
            for key in sorted(item):
                digest.update(json.dumps(str(key)).encode())
                visit(item[key])
            digest.update(b"}")
        elif isinstance(item, list | tuple):
            digest.update(b"[")
            for element in item:
                visit(element)
            digest.update(b"]")
        else:
            digest.update(json.dumps(item, sort_keys=True).encode())

    visit(value)
    return digest.hexdigest()


def epoch_checkpoint(model, optimizer, epoch, signature, *, generators=(), **extra):
    """Complete epoch boundary; interrupted epochs replay from this boundary."""
    from rcr.common.runtime import rng_state

    return {
        "training_format": 2,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": None,
        "amp_scaler_state_dict": None,
        "rng_state": rng_state(*generators),
        "epoch": epoch,
        "signature": signature,
        **extra,
    }


def resume_epoch(path, signature, model, optimizer, *, generators=()):
    from rcr.common.runtime import restore_rng_state

    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("training_format") != 2 or saved.get("signature") != signature:
        raise ValueError(
            "cannot resume: configuration, seed, upstream inputs or runtime differ"
        )
    model.load_state_dict(saved["model_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    restore_rng_state(saved["rng_state"], *generators)
    return saved
