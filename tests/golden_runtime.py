"""The historical golden is a regression for its recorded numerical runtime."""

import hashlib
import platform

import torch


def runtime_key():
    config = torch.__config__.show()
    return {
        "os": platform.system(),
        "platform": platform.platform(),
        "arch": platform.machine(),
        "torch": str(torch.__version__),
        "torch_build_sha256": hashlib.sha256(config.encode()).hexdigest(),
        "blas": config.split("BLAS_INFO=")[-1].split(",")[0],
        "threads": torch.get_num_threads(),
    }


def compare_historical(actual, golden, recorded):
    exact = runtime_key() == recorded["runtime"]
    assert actual.keys() == golden.keys()
    # Cross-platform BLAS/QR drift is amplified by training. Keep the historical
    # tolerance on frozen inputs/fresh outputs only, never widen it for training.
    portable = {"initial_scores", "pair_feature_mean", "pair_feature_std"}
    for key, value in actual.items():
        assert value.device.type == "cpu" and torch.isfinite(value).all(), key
        if exact:
            assert value.numpy().tobytes() == golden[key].numpy().tobytes(), key
        elif key in portable:
            assert torch.allclose(value, golden[key], rtol=1e-5, atol=1e-6), key
    return exact
