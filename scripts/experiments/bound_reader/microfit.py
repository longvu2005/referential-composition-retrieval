"""One finite TRAIN-only oracle gradient diagnostic for the learned reader."""

import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from inputs import Paths, load, read
from models import Evidence
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import derived_generator, numerical_runtime, seed_everything
from rcr.common.torch_io import save_torch
from rcr.evaluation.provenance import digest_json
from rcr.proposed.losses import pairwise_context_loss
from score_unary import Native
from train_eval import CONFIG, DEVICE

from unary import NativeReader, extract, matrix, paired_readout


def training_groups(metadata, cache):
    chosen, fingerprints, rejected = [], {}, Counter()
    for qid, row in sorted(metadata["train"]["rows"].items(),
                           key=lambda item: hashlib.sha256(item[0].encode()).hexdigest()):
        if not row["primary"]:
            continue
        if row["oracle"] is None:
            rejected["unresolved_unique_detector_assignment"] += 1
            continue
        outputs = [extract(q)[0] for q in (row["positive"], row["paired"]["negative"])]
        captions = sorted(set(outputs[0].captions) | set(outputs[1].captions))
        indices = [[captions.index(x) for x in output.captions] for output in outputs]
        target = row["paired"]["target"]
        slots = row["oracle"]
        key = target, tuple(sorted(slots)), tuple(captions)
        positive = tuple(sorted(zip(slots, outputs[0].captions, strict=True)))
        if key in fingerprints:
            if fingerprints[key] != positive:
                raise ValueError(f"Opposite labels over one identical oracle input {qid}")
            rejected["exact_duplicate"] += 1
            continue
        fingerprints[key] = positive
        chosen.append({"sample_id": qid, "pair_id": row["paired"]["pair_id"], "target": target,
                       "component": row["component"], "image": cache.by_id[target],
                       "slots": slots, "captions": captions, "indices": indices})
    return chosen[:32], rejected


def tensors(groups, native):
    images = torch.tensor([g["image"] for g in groups])
    slots = torch.tensor([g["slots"] for g in groups])
    text = torch.stack([native.text(g["captions"]) for g in groups])
    indices = torch.tensor([g["indices"] for g in groups], device=DEVICE)
    people, _, valid = native.views(images, slots)
    patches = native.cache.gather("crop4", images, slots).to(DEVICE)
    return text, people, patches, valid, indices


def metrics(logits, norms):
    margin = (logits[:, 0] - logits[:, 1]).float()
    ties = margin.abs() <= 1e-6
    return {
        "accuracy": float(((margin > 1e-6).float() + .5 * ties).mean()),
        "wins": int((margin > 1e-6).sum()), "ties": int(ties.sum()), "losses": int((margin < -1e-6).sum()),
        "margins": margin.tolist(), "H": logits.tolist(),
        "unclipped_delta_norm_mean": float(norms.mean()), "unclipped_delta_norm_max": float(norms.max()),
        "saturation_fraction": float((norms >= 1).float().mean()),
        "per_group_saturation": (norms >= 1).float().flatten(1).mean(1).tolist(),
    }


def run_fit(data, seed, eps, cfg, checkpoint, source):
    seed_everything(seed)
    model = NativeReader(scene=True, epsilon=eps).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    text, people, patches, valid, indices = data
    updates = cfg["updates"]
    batch_width = min(8, len(text))
    generator = derived_generator(seed, "oracle_microfit_draws")
    draws = [torch.randperm(len(text), generator=generator)[:batch_width] for _ in range(updates)]
    positions = torch.arange(batch_width, device=DEVICE) * 2
    pairs = torch.stack((positions, positions + 1, torch.ones_like(positions)), -1)
    history, gradients = [], []
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    native = matrix(text, people, valid)
    native_scores = paired_readout(native, indices, bound=True)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        zero, zero_norm = model(text, people, patches, valid)
    assert torch.equal(zero, native) and not zero_norm.any(), "Zero residual must exactly reproduce N3"
    assert (paired_readout(zero, indices, bound=False).diff(dim=1) == 0).all()

    @torch.no_grad()
    def snapshot(update):
        model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, norm = model(text, people, patches, valid)
        scores = paired_readout(z, indices, bound=True)
        record = metrics(scores, norm)
        record["updates"] = update
        record["loss"] = float(torch.nn.functional.softplus(-(scores[:, 0] - scores[:, 1]) / cfg["temperature"]).mean())
        history.append(record)
        print("TRAIN oracle", seed, eps, "update", update, "wins", record["wins"], "losses", record["losses"],
              "norm saturation", record["saturation_fraction"], flush=True)

    snapshot(0)
    train_losses = []
    for i, batch in enumerate(draws, 1):
        model.train()
        batch = batch.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        cosine = .5 * (1. + math.cos(math.pi * (i - 1) / updates))
        optimizer.param_groups[0]["lr"] = CONFIG["lr"] * (CONFIG["min_lr_ratio"] + (1. - CONFIG["min_lr_ratio"]) * cosine)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m, norm = model(text[batch], people[batch], patches.index_select(batch), valid[batch])
            logits = paired_readout(m, indices[batch], bound=True)
            _, image, binding = pairwise_context_loss(logits.flatten(), pairs, cfg["temperature"])
        binding.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and torch.stack([grad.isfinite().all() for grad in grads]).all()
        assert torch.isfinite(binding) and not image
        if i in (1, 2, 10, updates):
            gradients.append({"updates": i, "output": float(model.output.weight.grad.norm()),
                              "text": float(model.text.weight.grad.norm()), "norm_max": float(norm.max().detach())})
        optimizer.step()
        train_losses.append({"loss": float(binding.detach()), "lr": optimizer.param_groups[0]["lr"]})
        if i in (1, 10, 50, 100, 158, updates):
            snapshot(i)
    assert gradients[0]["output"] > 0 and gradients[1]["text"] > 0
    final = history[-1]
    # Two unit-vector corrections can each move their native cosine by
    # at most the chord at angle asin(epsilon). Conservative role-margin bound.
    theoretical = 4 * math.sin(math.asin(eps) / 2) if eps < 1 else 4.
    unreachable = [i for i, m in enumerate(history[0]["margins"]) if m < -theoretical - 1e-6]
    blocked = [i for i in unreachable if final["margins"][i] < -1e-6 and final["per_group_saturation"][i] > .5]
    save_torch({"model": model.state_dict(), "seed": seed, "scene": True, "epsilon": eps,
                "source": source, "update": updates, "diagnostic": "TRAIN oracle L_bind only"}, checkpoint)
    exposure = torch.cat(draws).bincount(minlength=len(text))
    return {"seed": seed, "epsilon": eps, "parameters": sum(p.numel() for p in model.parameters()),
            "losses": train_losses, "history": history, "gradients": gradients,
            "max_margin_displacement": theoretical, "native_unreachable": unreachable,
            "at_ceiling": blocked, "batch_plan": [x.tolist() for x in draws],
            "batch_plan_sha256": digest_json([x.tolist() for x in draws]),
            "binding_exposure_by_group": exposure.tolist(), "image_exposures": 0,
            "seconds": perf_counter() - start, "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "checkpoint": checkpoint.name, "checkpoint_sha256": sha256_file(checkpoint)}


def run(args):
    torch.set_num_threads(2)
    seed_everything(0)
    output = args.output
    paths = Paths(args.root, args.scratch, args.prior)
    cfg = read(output / "analysis-lock.json")["microfit"]
    provenance = read(output / "p0-provenance.json")
    assert provenance["cohorts"]["train"]["exact_verified_false_image_links"] == 0
    metadata = read(output / "p0-inputs.json")
    bank = load(output / "native-text.pt")
    # Microfit has no DEV label/score path. Reuse the already-frozen embeddings
    # only for the archived TRAIN pairs chosen deterministically below.
    cache = Evidence(paths, {"crop4"})
    groups, rejected = training_groups(metadata, cache)
    if not cfg["groups_min"] <= len(groups) <= cfg["groups_max"]:
        write_json(output / "microfit.json", {"status": "BLOCKED_DATA", "groups": groups, "rejected": rejected})
        return
    assert all(len(g["captions"]) == 2 and len(g["slots"]) == 2 and min(g["slots"]) >= 0 for g in groups)
    native = Native(paths, output, cache, metadata)
    assert bank["parameters"] == native.parameters
    data = tensors(groups, native)
    source = {path: sha256_file(output / path) for path in
              ("analysis-lock.json", "p0-inputs.json", "native-text.pt")}
    source["script"] = sha256_file(Path(__file__))
    source["reader"] = sha256_file(Path(__file__).with_name("unary.py"))
    records = []
    for seed in (0, 21):
        eps = cfg["epsilon"]
        records.append(run_fit(data, seed, eps, cfg, output / f"microfit-oracle-{seed}.pt", source))
    if any(x["at_ceiling"] for x in records):
        eps = cfg["fallback_epsilon"]
        for seed in (0, 21):
            records.append(run_fit(data, seed, eps, cfg, output / f"microfit-oracle-fallback-{seed}.pt", source))
    fallback_used = len(records) == 4
    fallback_verified = fallback_used and all(
        more["history"][-1]["accuracy"] > original["history"][-1]["accuracy"]
        for more, original in zip(records[2:], records[:2], strict=True)
    )
    write_json(output / "microfit.json", {
        "status": "DIAGNOSTIC_TRAIN_ORACLE_ONLY", "joint_training": "BLOCKED_DATA",
        "source": source, "runtime": numerical_runtime(DEVICE), "groups": groups,
        "components": len({g["component"] for g in groups}), "rejected": rejected,
        "runs": records, "fallback_used": fallback_used, "fallback_verified": fallback_verified,
        "epsilon_for_future_test": cfg["fallback_epsilon"] if fallback_verified else cfg["epsilon"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "scratch", "prior", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
