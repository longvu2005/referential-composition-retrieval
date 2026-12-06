"""Shared test configuration and a cache-only D + A4 workflow fixture."""

import os

import pytest
import torch

from tests.helpers import prepared_workflow


@pytest.fixture(autouse=True)
def _restore_determinism_switches():
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    algorithms = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    yield
    torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn
    if workspace is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace


@pytest.fixture
def cached_workflow(tmp_path):
    return prepared_workflow(tmp_path)


@pytest.fixture
def saved_pipeline(cached_workflow):
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data
    from rcr.proposed.train import train

    cfg = cached_workflow
    checkpoint = train(cfg)
    selected = load_config(checkpoint.parent / "selected.yaml")
    return selected, load_rcr_data(cfg["data"]["final_dir"]), checkpoint
