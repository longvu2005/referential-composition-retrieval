"""Fit small native-anchored readers on verified same-image TRAIN contrasts."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from rcr.common.io import sha256_file
from rcr.common.runtime import derived_generator, numerical_runtime, seed_everything
from scripts.experiments.context_reasoner.scorer import FEATURES, INDEX, weights

RESIDUALS = (
    "native_unary",
    "unary_margin",
    "role_native",
    "role_native_margin",
    "role_patch",
    "role_patch_margin",
    "role_parts",
    "role_parts_margin",
    "relation_global",
    "unary_patch",
    "unary_parts",
)


def split_albums(examples):
    """Balance the size of TRAIN calibration without splitting an album component."""
    counts = Counter(row["album_component"] for row in examples)
    target = max(1, round(len(examples) * 0.20))
    total = 0
    selected = set()
    for album in sorted(counts, key=lambda x: hashlib.sha256(x.encode()).digest()):
        size = counts[album]
        if size > target or size + total >= len(examples):
            continue
        selected.add(album)
        total += size
        if total >= target:
            break
    return (
        [row for row in examples if row["album_component"] not in selected],
        [row for row in examples if row["album_component"] in selected],
    )


def profile(examples, readout):
    result = {}
    for kind, mask in (
        ("all", torch.ones(len(examples), dtype=torch.bool)),
        ("pure_swap", torch.tensor([row["pure_swap"] for row in examples])),
        (
            "directed_predicate",
            torch.tensor([row["directed_predicate"] for row in examples]),
        ),
    ):
        result[kind] = {}
        if not mask.any():
            continue
        for field in ("visual", "visual_null", "text_only"):
            scores = (
                torch.stack([row[field] for row in examples])[:, :, 0] @ readout.cpu()
            )
            gap = (scores[:, 0] - scores[:, 1])[mask]
            result[kind][field] = {
                "pairs": len(gap),
                "correct": int(gap.gt(1e-6).sum()),
                "ties": int(gap.abs().le(1e-6).sum()),
                "mean_gap": float(gap.mean()),
            }
    return result


def fit(examples, *, strategy, seed, device, steps=120):
    seed_everything(seed)
    started = perf_counter()
    train, calibration = split_albums(examples)
    if strategy == "pure":
        train = [row for row in train if row["pure_swap"]]
    if not train or not calibration:
        raise ValueError(
            "verified TRAIN must supply separate fitting and calibration albums"
        )
    vectors = torch.stack([row["visual"] for row in train])[:, :, 0]
    deltas = (vectors[:, 0] - vectors[:, 1]).to(device)
    prior = weights("native_roles").to(device)
    indices = [INDEX[key] for key in RESIDUALS]
    spread = deltas[:, indices].square().mean(0).sqrt().clamp_min(0.05)
    inputs = deltas[:, indices] / spread
    anchor = deltas @ prior
    pair_weight = torch.ones(len(train), device=device)
    if strategy == "hard":
        pair_weight += (deltas[:, INDEX["a4"]] <= 0).float()
    pair_weight /= pair_weight.mean()
    residual = torch.nn.Parameter(torch.zeros(len(indices), device=device))
    optim = torch.optim.AdamW([residual], lr=0.015, weight_decay=0.02)
    gradient = torch.zeros_like(residual)
    for step in range(steps):
        generator = derived_generator(seed, f"verified-{strategy}", step)
        batch = torch.randperm(len(train), generator=generator)[:64].to(device)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            margin = anchor[batch] + inputs[batch] @ residual
        loss = (F.softplus(-margin.float() / 0.30) * pair_weight[batch]).mean()
        loss = loss + 0.15 * residual.square().sum()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(residual.grad).all():
            raise FloatingPointError(f"non-finite verified gradient at step {step}")
        gradient += residual.grad.detach().abs()
        optim.step()
    readout = prior.clone()
    readout[indices] += residual.detach() / spread
    report = {
        "seed": seed,
        "strategy": strategy,
        "steps": steps,
        "examples": len(train),
        "calibration_examples": len(calibration),
        "fitting_albums": len({r["album_component"] for r in train}),
        "calibration_albums": len({r["album_component"] for r in calibration}),
        "bf16": device.type == "cuda",
        "elapsed_seconds": perf_counter() - started,
        "mean_absolute_gradient": dict(
            zip(RESIDUALS, (gradient / steps).cpu().tolist(), strict=True)
        ),
        "coefficients": dict(zip(FEATURES, readout.cpu().tolist(), strict=True)),
        "calibration": {
            "A4": profile(calibration, weights("A4")),
            "native_roles": profile(calibration, prior),
            "learned": profile(calibration, readout),
        },
    }
    return readout.cpu(), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=("all", "pure", "hard"),
        default=["all", "pure", "hard"],
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    examples = torch.load(args.input, weights_only=True, map_location="cpu")["fit"]
    weights_by_seed, report = {}, {}
    with redirect_stdout(sys.stderr):
        for seed in args.seeds:
            weights_by_seed[seed], report[seed] = {}, {}
            for strategy in args.strategies:
                arm = f"learned_{strategy}"
                coef, summary = fit(
                    examples, strategy=strategy, seed=seed, device=device
                )
                weights_by_seed[seed][arm], report[seed][arm] = coef, summary
                print(json.dumps(summary), flush=True)
    torch.save(
        {
            "features": FEATURES,
            "weights": weights_by_seed,
            "fit": report,
            "input_sha256": sha256_file(args.input),
            "runtime": numerical_runtime(device),
        },
        sys.stdout.buffer,
    )


if __name__ == "__main__":
    main()
