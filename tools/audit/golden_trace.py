"""Trace the immutable synthetic golden adapter, or compare two CPU trace dumps.

Requires the test dependencies. No benchmark data, pretrained download or tracking.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rcr.common.io import sha256_file
from rcr.common.provenance import source_digest
from rcr.whoweave.ablation import build_reranker

ROOT = Path(__file__).resolve().parents[2]
FORMAT = "whoweave-golden-trace-1"
LEGACY = {
    "main": None,
    "without-apsi": "no-apsi",
    "image-sentence-context": "image-context",
    "sentence-condition": "sentence-views",
    "without-bilinear-reader": "reader-rank0",
    "without-max-pooling": "pool-mean",
    "without-image-features": "no-image-scores",
    "reassigned-conditions": "binding-moved",
    "next-candidate-scene": "scene-shuffled",
    "separate-scene-channel": "apsi-channel",
    "without-position-logits": "no-position",
    "with-appearance-affinity": "person-term",
}

GOLDEN_ABLATIONS = tuple(k for k in LEGACY if k not in ("main", "sentence-condition"))


def tensor_bytes(value):
    return (
        value.detach()
        .cpu()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .numpy()
        .tobytes()
    )


def rng_digests():
    state = np.random.get_state()
    return {
        "torch": hashlib.sha256(tensor_bytes(torch.get_rng_state())).hexdigest(),
        "python": hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        "numpy": hashlib.sha256(
            state[1].tobytes() + repr((state[0], *state[2:])).encode()
        ).hexdigest(),
    }


def flatten(value, prefix=""):
    """Stable tensor/scalar leaves; never pickle a model, ndarray or live graph."""
    if isinstance(value, torch.nn.Module):
        value = value.state_dict()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        result = {}
        for key in sorted(value, key=str):
            result.update(flatten(value[key], f"{prefix}/{key}"))
        return result
    if isinstance(value, (list, tuple)):
        result = {f"{prefix}/length": len(value)}
        for index, item in enumerate(value):
            result.update(flatten(item, f"{prefix}/{index}"))
        return result
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().clone()
    elif not isinstance(value, (str, int, float, bool, type(None))):
        raise TypeError(f"unsupported trace leaf {prefix}: {type(value)}")
    return {prefix: value}


def tensor_difference(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return {
            "bitwise": False,
            "max_abs": None,
            "max_rel": None,
            "shape_or_dtype": True,
        }
    equal = tensor_bytes(left) == tensor_bytes(right)
    a, b = left.double(), right.double()
    delta = (a - b).abs()
    rel = delta / torch.maximum(a.abs(), b.abs()).clamp_min(
        torch.finfo(torch.float64).tiny
    )

    def maximum(t):
        value = float(t.max()) if t.numel() else 0.0
        return value if np.isfinite(value) else str(value)

    return {"bitwise": equal, "max_abs": maximum(delta), "max_rel": maximum(rel)}


def score_difference(left, right):
    result = tensor_difference(left, right)
    if left.shape == right.shape:
        a, b = (
            left.argsort(dim=-1, descending=True, stable=True),
            right.argsort(dim=-1, descending=True, stable=True),
        )
        result.update(
            rank_changed_positions=int((a != b).sum()),
            rank_changed_queries=int((a != b).any(-1).sum()),
            left_order=a.tolist(),
            right_order=b.tolist(),
        )
    return result


class Recorder:
    def __init__(self, root, cfg):
        self.root, self.stages, self.handles, self.cfg = root, [], [], cfg
        root.mkdir(parents=True)

    def record(self, name, value):
        payload = flatten({"values": value, "rng": rng_digests()})
        file = f"{len(self.stages):04d}.pt"
        torch.save(payload, self.root / file)
        self.stages.append(
            {"name": name, "file": file, "sha256": sha256_file(self.root / file)}
        )

    def __call__(self, name, value):
        self.record(name, value)
        if name == "fitted-moments":
            self.before_model = torch.get_rng_state()
        elif name == "initialization":
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(self.before_model)
                reference = build_reranker({**self.cfg, "ablation": None})
                self.record("shared-main-initialization", {"model": reference})
            model = value["model"]
            for key in (
                "scene_interaction",
                "person_encoder",
                "person_pooling",
                "fusion",
            ):

                def hook(module, args, output, key=key):
                    self.record(
                        f"first-forward/{key}", {"inputs": args, "output": output}
                    )

                # Fusion/scene args contain live evidence objects; capture only tensors.
                def tensors_hook(module, args, output, hook=hook):
                    hook(
                        module,
                        tuple(v for v in args if isinstance(v, torch.Tensor)),
                        output,
                    )

                self.handles.append(
                    getattr(model, key).register_forward_hook(tensors_hook)
                )
        elif name == "first-adam-step":
            for handle in self.handles:
                handle.remove()
            self.handles.clear()

    def close(self):
        (self.root / "stages.json").write_text(json.dumps(self.stages, indent=2) + "\n")


def dump(output, arms, threads=None):
    """Use the exact fixture builder and fit loop used by historical regression."""
    if output.resolve().is_relative_to(ROOT):
        raise ValueError("trace output must be outside the repository")
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(WANDB_MODE="disabled", WANDB_DISABLED="true")
    os.environ.pop("WANDB_API_KEY", None)
    if threads is not None:
        torch.set_num_threads(threads)
    sys.path.insert(0, str(ROOT / "tests"))
    fixture = importlib.import_module("test_whoweave")
    from historical_rerank import historical_reassignment_context

    with historical_reassignment_context():
        return _dump_historical(output, arms, threads, fixture)


def _dump_historical(output, arms, threads, fixture):
    from historical_rerank import old_score_shortlist as score_shortlist

    workspace = output / "fixture"
    workspace.mkdir()
    cfg = fixture.config.__wrapped__(workspace)
    golden_path = ROOT / "tests/data/rerank_golden.pt"
    golden = torch.load(golden_path, weights_only=True)
    summary = {}
    started = time.perf_counter()
    for arm in arms:
        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)
        settings = copy.deepcopy(cfg)
        settings["ablation"] = None if arm == "main" else arm
        ev = fixture._golden_evidence(settings)
        trace = Recorder(output / arm, settings)
        inputs = {
            key: getattr(ev, key)
            for key in (
                "body",
                "head",
                "head_valid",
                "condition_sentences",
                "banks",
                "scene_logit_scale",
            )
        }
        for key in ("scene_tokens", "image_vectors"):
            if hasattr(ev, key):
                value = getattr(ev, key)
                inputs[key] = vars(value) if key == "scene_tokens" else value
        trace.record("inputs", inputs)
        model, moments = fixture._historical_golden_fit(settings, ev, observe=trace)
        trained = torch.stack(
            [score_shortlist(ev, model, moments, run, 3) for run in ev.banks["val"]]
        )
        trace.record("trained-scores", {"scores": trained})
        # Prove observation hooks preserve the historical adapter's result.
        unobserved = fixture._capture(settings)
        trace.record("unobserved-adapter", unobserved)
        if not tensor_difference(trained, unobserved["trained_scores"])["bitwise"]:
            raise AssertionError(f"{arm}: tracing changed historical trained_scores")
        summary[arm] = score_difference(trained, golden[LEGACY[arm]]["trained"])
        legacy_keys = {
            "initial_scores": "fresh",
            "trained_scores": "trained",
            "reassigned_scores": "moved",
            "membership_swap_scores": "role",
            "pair_feature_mean": "pair_mean",
            "pair_feature_std": "pair_std",
        }
        summary[arm]["adapter_keys"] = {
            key: tensor_difference(value, golden[LEGACY[arm]][legacy_keys[key]])
            for key, value in unobserved.items()
        }
        summary[arm]["first_golden_key"] = next(
            (
                key
                for key, diff in summary[arm]["adapter_keys"].items()
                if not diff["bitwise"]
            ),
            None,
        )
        trace.record("historical-golden", {"scores": golden[LEGACY[arm]]["trained"]})
        trace.close()
        print(json.dumps({"arm": arm, **summary[arm]}), flush=True)
    metadata = {
        "format": FORMAT,
        "arms": arms,
        "torch": str(torch.__version__),
        "python": sys.version,
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "source_digest": source_digest(),
        "environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        "torch_config": torch.__config__.show(),
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "tree": subprocess.check_output(["git", "diff", "--stat"], cwd=ROOT, text=True),
        "trace_sha256": sha256_file(Path(__file__)),
        "adapter_sha256": sha256_file(ROOT / "tests/test_whoweave.py"),
        "golden_sha256": sha256_file(golden_path),
        "seconds": time.perf_counter() - started,
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "golden-comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def load_stage(root, entry):
    path = root / entry["file"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"corrupt trace stage: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def compare(left, right, arms=None):
    """Return the first differing stage/key per arm; also compare final rankings."""
    a_meta = json.loads((left / "manifest.json").read_text())
    b_meta = json.loads((right / "manifest.json").read_text())
    if a_meta["format"] != FORMAT or b_meta["format"] != FORMAT:
        raise ValueError("unsupported trace format")
    results = {}
    for arm in arms or list(dict.fromkeys(a_meta["arms"] + b_meta["arms"])):
        if arm not in a_meta["arms"] or arm not in b_meta["arms"]:
            results[arm] = {
                "first": {"stage": "manifest", "key": "arms", "bitwise": False}
            }
            continue
        a_root, b_root = left / arm, right / arm
        a_stages = json.loads((a_root / "stages.json").read_text())
        b_stages = json.loads((b_root / "stages.json").read_text())
        first = None
        for i in range(max(len(a_stages), len(b_stages))):
            if (
                i >= min(len(a_stages), len(b_stages))
                or a_stages[i]["name"] != b_stages[i]["name"]
            ):
                first = {"stage": i, "key": "stage-order", "bitwise": False}
                break
            a, b = load_stage(a_root, a_stages[i]), load_stage(b_root, b_stages[i])
            for key in sorted(a.keys() | b.keys()):
                if key not in a or key not in b:
                    diff = {"bitwise": False, "missing": True}
                elif isinstance(a[key], torch.Tensor) and isinstance(
                    b[key], torch.Tensor
                ):
                    diff = tensor_difference(a[key], b[key])
                else:
                    diff = {
                        "bitwise": type(a[key]) is type(b[key]) and a[key] == b[key]
                    }
                if not diff["bitwise"]:
                    first = {"stage": a_stages[i]["name"], "key": key, **diff}
                    break
            if first:
                break
        final = []
        for root, stages in ((a_root, a_stages), (b_root, b_stages)):
            entry = next(e for e in stages if e["name"] == "trained-scores")
            final.append(load_stage(root, entry)["/values/scores"])
        results[arm] = {"first": first, "final": score_difference(*final)}
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("dump")
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--threads", type=int)
    capture.add_argument("--arm", choices=["main", *GOLDEN_ABLATIONS], action="append")
    diff = commands.add_parser("compare")
    diff.add_argument("left", type=Path)
    diff.add_argument("right", type=Path)
    diff.add_argument("--arm", choices=["main", *GOLDEN_ABLATIONS], action="append")
    args = parser.parse_args(argv)
    if args.command == "dump":
        dump(args.output, args.arm or ["main", *GOLDEN_ABLATIONS], args.threads)
        return 0
    result = compare(args.left, args.right, args.arm)
    print(json.dumps(result, indent=2))
    return int(any(value["first"] is not None for value in result.values()))


if __name__ == "__main__":
    raise SystemExit(main())
