"""Small runtime helpers shared by training and coarse.retrieve."""

import os
import random
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import torch

# cuBLAS needs a fixed workspace size to be reproducible on CUDA >= 10.2.
CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def resolve_device(cfg):
    name = cfg["runtime"]["device"]
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and cfg["runtime"]["deterministic"]:
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
        if workspace not in (CUBLAS_WORKSPACE_CONFIG, ":16:8"):
            raise ValueError(
                "deterministic CUDA runs require CUBLAS_WORKSPACE_CONFIG=:4096:8 "
                "or :16:8; set it before starting Python"
            )
    return device


def configure_determinism(deterministic: bool = True) -> None:
    """Request reproducible PyTorch kernels, shared by training and coarse.retrieve.

    Raise if an operation has no deterministic implementation.
    ``deterministic=False`` leaves the backend settings untouched.
    """
    if type(deterministic) is not bool:
        raise ValueError("runtime.deterministic must be true or false")
    if not deterministic:
        raise ValueError("WhoWeave requires runtime.deterministic=true")
    if torch.cuda.is_initialized() and os.environ.get(
        "CUBLAS_WORKSPACE_CONFIG"
    ) not in (CUBLAS_WORKSPACE_CONFIG, ":16:8"):
        raise RuntimeError(
            "configure CUBLAS_WORKSPACE_CONFIG before CUDA initialization"
        )
    # Read when cuBLAS is first used, so it must be set before any CUDA matmul.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (CUBLAS_WORKSPACE_CONFIG, ":16:8"):
        raise ValueError("invalid deterministic CUBLAS_WORKSPACE_CONFIG")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and every CUDA device) from one value."""
    configure_determinism(deterministic)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def rng_state(*generators):
    """All process RNGs plus explicitly owned samplers; safe with weights_only."""
    numpy = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy[0], torch.from_numpy(numpy[1].astype(np.int64)), *numpy[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        "generators": [
            g.get_state()
            if isinstance(g, torch.Generator)
            else deepcopy(g.bit_generator.state)
            for g in generators
        ],
    }


def restore_rng_state(state, *generators):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], n[1].numpy().astype(np.uint32), *n[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    for g, saved in zip(generators, state["generators"], strict=True):
        if isinstance(g, torch.Generator):
            g.set_state(saved)
        else:
            g.bit_generator.state = saved


@contextmanager
def isolated_evaluation(model=None, *generators):
    """Validation cannot advance training RNGs or leave modules in eval mode."""
    state = rng_state(*generators)
    modes = [(m, m.training) for m in model.modules()] if model is not None else []
    try:
        if model is not None:
            model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training
        restore_rng_state(state, *generators)


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def seed_feature_extraction(cfg: dict) -> None:
    """Seed frozen encoders independently of the coarse training seed."""
    seed_everything(0, deterministic=cfg["runtime"]["deterministic"])


def check_environment(cfg):
    """The canonical official run refuses an incomplete or mismatched host lock."""
    import json
    from pathlib import Path

    path = cfg["runtime"]["environment_lock"]
    if path is None:
        raise ValueError("production commands require the official environment lock")
    expected = json.loads(Path(path).read_text())
    keys = ("python", "torch", "cuda", "cudnn", "driver", "gpu", "packages")
    if any(expected.get(k) is None for k in keys) or any(
        value is None for value in expected["packages"].values()
    ):
        raise ValueError(
            "official environment lock is incomplete; "
            "pin the approved host versions before running"
        )
    if expected["gpu"] is not None and not torch.cuda.is_available():
        raise ValueError("official environment lock differs: CUDA host required")
    configure_determinism(cfg["runtime"]["deterministic"])
    current = numerical_runtime(resolve_device(cfg))
    from importlib.metadata import PackageNotFoundError, version

    from PIL import features

    installed = {}
    for name in expected["packages"]:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    current["packages"] = installed
    changed = [k for k in keys if expected[k] != current[k]]
    for name, actual in (
        ("libjpeg", features.version("jpg")),
        ("libjpeg_turbo", features.version_feature("libjpeg_turbo")),
    ):
        if expected[name] != actual:
            changed.append(name)
    if changed:
        raise ValueError(f"official environment lock differs: {changed}")


def numerical_runtime(device) -> dict:
    """Numerical settings that must match when continuing a partial run or cache."""
    device = torch.device(device)
    cuda = device.type == "cuda"
    import subprocess
    from importlib.metadata import PackageNotFoundError, version
    from platform import python_version

    packages = {}
    for name in (
        "numpy",
        "Pillow",
        "torchvision",
        "transformers",
        "scipy",
        "PyYAML",
        "huggingface-hub",
        "wandb",
        "tqdm",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    driver = None
    if cuda:
        driver = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            )
            .strip()
            .splitlines()
        )
    return {
        "python": python_version(),
        "packages": packages,
        "driver": driver,
        "device": str(device),
        "torch": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "cuda": torch.version.cuda if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if cuda
        else None,
    }
