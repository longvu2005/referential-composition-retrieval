"""Epoch-based training of the reranker on TRAIN."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from rcr.common.runtime import configure_determinism, resolve_device
from rcr.proposed.ablation import (
    build_evidence,
    build_model,
    moment_probe,
)
from rcr.proposed.rerank.evidence import Evidence
from rcr.proposed.rerank.metrics import listwise_loss
from rcr.proposed.rerank.provenance import evidence_fingerprint

CHECKPOINT_FORMAT = "rcr-rerank-v2"


def _device(cfg):
    configure_determinism(cfg["runtime"].get("deterministic", True))
    device = str(resolve_device(cfg))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("runtime.device is cuda but CUDA is not available")
    return device


def config_digest(cfg: dict) -> str:
    keys = ("ablation", "evidence", "rerank")
    text = json.dumps({k: cfg[k] for k in keys}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@torch.no_grad()
def moments(ev: Evidence, runs, pool: torch.Tensor, cfg: dict) -> dict:
    """TRAIN moments of frozen pair evidence and coarse image scores."""
    settings = cfg["rerank"]["train"]
    flat = torch.cat([run["image"][pool].flatten(0, 1) for run in runs])
    stats = {"image": (flat.mean(0), flat.std(0).clamp_min(1e-6))}
    probe = moment_probe(cfg).to(ev.device)
    total, square, count = 0.0, 0.0, 0.0
    limit, step = (
        min(len(pool), settings["moment_queries"]),
        settings["moment_batch_size"],
    )
    for run in runs:
        for start in range(0, limit, step):
            x, _, member, owner = probe.features(ev, run, pool[start : start + step])
            rows = x[member[owner]].double()
            total, square, count = (
                total + rows.sum(0),
                square + (rows**2).sum(0),
                count + len(rows),
            )
    mean = total / count
    std = (square / count - mean**2).clamp_min(0).sqrt().clamp_min(1e-6)
    stats["pair"] = (mean.float(), std.float())
    return stats


def _wandb(cfg: dict, seed: int):
    settings = cfg.get("wandb", {})
    if not settings.get("enabled", False):
        return None
    import wandb

    return wandb.init(
        project=settings["project"],
        name=f"{cfg['rerank']['run_name']}-seed{seed}",
        group=cfg["rerank"]["run_group"],
        mode=settings.get("mode", "online"),
        config={k: cfg[k] for k in ("ablation", "rerank", "evidence")} | {"seed": seed},
        dir=cfg["rerank"]["output_dir"],
        reinit=True,
    )


def fit(cfg: dict, ev: Evidence, seed: int, log=None):
    """Train one model on every TRAIN query; returns (model, stats, history)."""
    settings = cfg["rerank"]["train"]
    device = ev.device
    configure_determinism(cfg["runtime"].get("deterministic", True))
    runs = ev.runs["train"]
    n = len(runs[0]["sample_ids"])
    pool = torch.arange(n, device=device)
    torch.manual_seed(seed)
    stats = moments(ev, runs, pool, cfg)
    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(
        model.parameter_groups(
            settings["lr"], settings["reader_lr"], settings["weight_decay"]
        )
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    batch, history, step = settings["batch_size"], [], 0
    for epoch in range(settings["epochs"]):
        order = torch.randperm(n, generator=generator).to(device)
        started, losses, shares = time.time(), [], []
        model.train()
        for start in range(0, n, batch):
            pick = order[start : start + batch]
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            for run in runs:  # one list per coarse seed; gradients accumulate
                scores = run["base"][pick] + model(ev, run, pick, stats)
                loss = listwise_loss(scores, run["full"][pick])
                loss.backward()
                loss_value += float(loss.detach()) / len(runs)
                if model.scene.gate_stats is not None:
                    shares.append(model.scene.gate_stats)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            optimizer.step()
            losses.append(loss_value)
            step += 1
            if log is not None and step % settings["log_every_steps"] == 0:
                row = {
                    "train/loss": loss_value,
                    "train/grad_norm": float(grad),
                    "train/epoch": epoch + step / 1e9,
                }
                row.update(model.scene.diagnostics())
                if shares:
                    row["apsi/crop_share"] = shares[-1]
                log(row, step)
        record = {
            "epoch": epoch + 1,
            "loss": sum(losses) / len(losses),
            "seconds": round(time.time() - started, 1),
            "steps": step,
        }
        if shares:
            record["crop_share"] = sum(shares) / len(shares)
        history.append(record)
        print(json.dumps(record), flush=True)
        if log is not None:
            log({f"epoch/{k}": v for k, v in record.items()}, step)
    bad = [name for name, p in model.named_parameters() if not torch.isfinite(p).all()]
    if bad:
        raise FloatingPointError(f"non-finite parameters: {bad}")
    return model.eval(), stats, history


def train(cfg: dict):
    """Train and save one stage-2 checkpoint per seed in ``rerank.train.seeds``."""
    device = _device(cfg)
    output = Path(cfg["rerank"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(cfg, indent=1))
    ev = build_evidence(cfg, ("train",), device)
    for seed in cfg["rerank"]["train"]["seeds"]:
        path = output / f"seed-{seed}.pt"
        if path.exists() and not cfg["rerank"]["train"].get("overwrite", False):
            print(
                f"{path} exists; skipped (rerank.train.overwrite=true to retrain)",
                flush=True,
            )
            continue
        run = _wandb(cfg, seed)
        log = (
            (lambda row, step, run=run: run.log(row, step=step))
            if run is not None
            else None
        )
        started = time.time()
        model, stats, history = fit(cfg, ev, seed, log)
        torch.save(
            {
                "format": CHECKPOINT_FORMAT,
                "ablation": cfg["ablation"],
                "seed": seed,
                "model": model.state_dict(),
                "stats": {k: tuple(t.cpu() for t in v) for k, v in stats.items()},
                "config": {k: cfg[k] for k in ("ablation", "rerank", "evidence")},
                "config_digest": config_digest(cfg),
                "evidence": evidence_fingerprint(cfg),
                "history": history,
                "seconds": round(time.time() - started, 1),
            },
            path,
        )
        print(f"saved {path}", flush=True)
        if run is not None:
            run.summary["train_seconds"] = round(time.time() - started, 1)
            run.finish()
