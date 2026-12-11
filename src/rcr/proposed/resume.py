"""Stage-level resume: reuse completed training stages with identical inputs."""

import fcntl
import hashlib
from contextlib import contextmanager
from pathlib import Path

import torch

from rcr.common.torch_io import save_torch
from rcr.proposed.contracts import tensor_digest

SOURCE_ROOT = Path(__file__).resolve().parents[1]


def source_digest():
    """Digest of the production package that defines the training recipe."""
    digest = hashlib.sha256()
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        if path.name.startswith("._") or "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(SOURCE_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def require_new_run(output: Path) -> None:
    checkpoints = (output / "last.pt", output / "best.pt", output / "selected.yaml")
    stages = sorted((output / "stages").glob("*.pt"))
    for path in (*checkpoints, *stages):
        if path.exists():
            raise FileExistsError(
                f"{path} exists; use a new output.dir or train --resume"
            )


@contextmanager
def training_lock(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".train.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another training process uses {output}") from error
        yield


def stage_path(output: Path, name: str) -> Path:
    return output / "stages" / f"{name}.pt"


def load_stage(output: Path, name: str, signature: dict, *, resume: bool):
    """Return a completed stage only when resuming with the same signature."""
    path = stage_path(output, name)
    if not path.is_file():
        return None
    if not resume:
        raise FileExistsError(f"{path} exists; use train --resume or a new output.dir")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("signature") != tensor_digest(signature):
        raise ValueError(
            f"cannot resume stage {name}: its inputs, configuration or source differ"
        )
    return state["value"]


def save_stage(output: Path, name: str, signature: dict, value) -> None:
    path = stage_path(output, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_torch({"signature": tensor_digest(signature), "value": value}, path)
