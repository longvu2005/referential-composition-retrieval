"""Encode pinned SigLIP 2 prompts and fit context on verified TRAIN contrasts."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from diagnose import native_text
from inputs import load, read
from reasoner import LearnedReasoner, PairVisuals, features, fixed_scores

from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch


def collect(rows, visuals, language):
    positive, negative = [], []
    for row in rows:
        if not row["sample_id"].startswith("train__"):
            raise ValueError("Only verified TRAIN pairs may fit the learned reasoner")
        view = visuals.gather(
            torch.tensor([row["image"]]), torch.tensor([row["slots"]])
        )
        positive.append(features(language, row["positive"], view)[0])
        negative.append(features(language, row["negative"], view)[0])
    return torch.stack(positive), torch.stack(negative)


def accuracy(margins):
    return {
        "count": len(margins),
        "wins": int((margins > 1e-6).sum()),
        "ties": int((margins.abs() <= 1e-6).sum()),
        "accuracy_ties_half": float(
            ((margins > 1e-6).float() + 0.5 * (margins.abs() <= 1e-6).float()).mean()
        ),
        "mean_margin": float(margins.mean()),
    }


def scores(margins, pure, cal):
    return {
        "pure": accuracy(margins[cal & pure]),
        "rewrite": accuracy(margins[cal & ~pure]),
    }


def fit(positive, negative, pure, cal, config, seed, arm):
    torch.manual_seed(seed)
    model = LearnedReasoner().to(positive.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    usable = ~cal & (pure if arm == "learned_pure" else True)
    indices = usable.nonzero().flatten()
    history = []
    best, checkpoint = None, None
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        losses = []
        order = indices[torch.randperm(len(indices), device=positive.device)]
        for group in order.split(config["batch_size"]):
            p, n = positive[group], negative[group]
            valid, invalid = model(p), model(n)
            margin = valid - invalid
            loss = F.softplus(-margin / config["temperature"]).mean()
            drift = (
                (valid - fixed_scores(p, "hybrid")).square().mean()
                + (invalid - fixed_scores(n, "hybrid")).square().mean()
            ) / 2
            loss = loss + config["regularization"] * drift
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            margins = model(positive) - model(negative)
            result = scores(margins, pure, cal)
            pure_acc = result["pure"]["accuracy_ties_half"]
            rewrite_acc = result["rewrite"]["accuracy_ties_half"]
            quality = (
                pure_acc if arm == "learned_pure" else (pure_acc + rewrite_acc) / 2
            )
            current = {
                "epoch": epoch,
                "loss": float(torch.stack(losses).mean()),
                "calibration": result,
                "quality": quality,
            }
            history.append(current)
            if best is None or quality > best["quality"]:
                best = current
                checkpoint = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
    return checkpoint, {**best, "history": history, "train_count": len(indices)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "protocol", "output", "scene", "crops", "detections"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--embeddings-only", action="store_true")
    args = cli.parse_args()
    started = perf_counter()
    configure_determinism()
    torch.set_num_threads(3)
    req, config = read(args.input), read(args.protocol)
    scenes, crops = load(args.scene), load(args.crops)
    detector = DetectionCache(args.detections)
    assert req["detection_cache_id"] == detector.cache_id == crops["detection_cache_id"]
    assert req["crop_index_sha256"] == sha256_file(args.crops)
    assert req["encoder"] == crops["encoder"] == scenes["image_encoder"]
    assert detector.image_ids == scenes["image_ids"] == crops["image_ids"]
    assert torch.equal(detector.offsets, crops["offsets"])
    assert torch.equal(detector.offsets.diff(), scenes["counts"])
    scene = scenes["global_features"].half()
    vectors, _ = native_text(req["texts"])
    assert req["texts"][0] == ""
    vectors = vectors.clone()
    vectors[0].zero_()
    assert torch.isfinite(scene).all() and torch.isfinite(vectors).all()
    provenance = {
        "input_sha256": sha256_file(args.input),
        "protocol_sha256": sha256_file(args.protocol),
        "scene_index_sha256": sha256_file(args.scene),
        "detection_cache_id": detector.cache_id,
        "crop_index_sha256": req["crop_index_sha256"],
        "encoder": req["encoder"],
        "counts": req["counts"],
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    save_torch(
        {"text": vectors, "scene": scene, "provenance": provenance},
        args.output / "context-features.pt",
    )
    print("Encoded context", len(vectors), req["counts"], flush=True)
    if args.embeddings_only:
        return
    visuals = PairVisuals(SimpleNamespace(det=detector, crop=crops), scene)
    positive, negative = collect(req["train"], visuals, vectors)
    device = torch.device("cuda")
    positive, negative = positive.to(device), negative.to(device)
    pure = torch.tensor([row["kind"] == "pure" for row in req["train"]], device=device)
    modulus = config["fit"]["album_modulus"]
    cal = torch.tensor(
        [
            int(hashlib.sha256(row["album"].encode()).hexdigest(), 16) % modulus == 0
            for row in req["train"]
        ],
        device=device,
    )
    assert (cal & pure).any() and (cal & ~pure).any()
    models, reports = {}, {}
    for arm in config["fixed_arms"]:
        margins = fixed_scores(positive, arm) - fixed_scores(negative, arm)
        reports[arm] = scores(margins, pure, cal)
    for arm in config["learned_arms"]:
        for seed in (0, 21):
            key = f"{arm}/{seed}"
            models[key], reports[key] = fit(
                positive, negative, pure, cal, config["fit"], seed, arm
            )
            print(key, reports[key]["epoch"], reports[key]["calibration"], flush=True)
    save_torch(
        {"models": models, "provenance": provenance},
        args.output / "reasoner-models.pt",
    )
    write_json(
        args.output / "reasoner-fit.json",
        {
            "provenance": provenance,
            "elapsed_seconds": perf_counter() - started,
            "training_pairs": len(req["train"]),
            "calibration_pairs": int(cal.sum()),
            "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
            "reports": reports,
        },
    )


if __name__ == "__main__":
    main()
