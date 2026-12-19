"""Direct reranker: TRAIN normalization and listwise fits per fit seed."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn import Module

from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import pipeline_seed, selection_key
from rcr.common.provenance import (
    artifact_provenance,
    config_digest,
    record_artifact,
    source_digest,
)
from rcr.common.runtime import (
    configure_determinism,
    isolated_evaluation,
    numerical_runtime,
    resolve_device,
    seed_everything,
)
from rcr.common.torch_io import (
    epoch_checkpoint,
    resume_epoch,
    save_torch,
    tensor_digest,
)
from rcr.common.tracking import (
    Tracker,
    fitted_metrics,
    gpu_metrics,
    isolated_tracking,
    optimizer_metrics,
)
from rcr.whoweave import scorer_schema
from rcr.whoweave.ablation import (
    build_reranker,
    load_reranker_evidence,
    normalization_probe,
)
from rcr.whoweave.evidence.fitted import validate_image_moments
from rcr.whoweave.rerank.evidence import RerankerEvidence, public_evidence, scoring_run
from rcr.whoweave.rerank.metrics import listwise_loss
from rcr.whoweave.rerank.provenance import evidence_fingerprint

CHECKPOINT_FORMAT = "whoweave-direct-reranker-9"


def _device(cfg):
    configure_determinism(cfg["runtime"]["deterministic"])
    device = str(resolve_device(cfg))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("runtime.device is cuda but CUDA is not available")
    return device


def reranker_config_digest(cfg: dict) -> str:
    """16-character digest of the canonical reranker configuration and pipeline seed."""
    return tensor_digest(
        {"scientific_config": config_digest(cfg), "seed": cfg["pipeline"]["seed"]}
    )[:16]


class StreamingMoments:
    """Merge centered FP64 moments; population pairs, sample image deviation."""

    def __init__(self):
        self.count = 0
        self.mean = self.m2 = None

    def update(self, rows):
        rows = rows.detach().double()
        if not len(rows):
            return
        if not torch.isfinite(rows).all():
            raise ValueError("normalization evidence must be finite")
        n = len(rows)
        mean = rows.mean(0)
        m2 = (rows - mean).square().sum(0)
        if not self.count:
            self.mean, self.m2, self.count = mean, m2, n
            return
        delta = mean - self.mean
        total = self.count + n
        self.m2 = self.m2 + m2 + delta.square() * (self.count * n / total)
        self.mean = self.mean + delta * (n / total)
        self.count = total

    def finish(self, *, correction=0, empty_width=None, device="cpu"):
        if not self.count:
            if empty_width is None:
                raise ValueError("no valid rows for normalization")
            # No person evidence contributes: neutral normalization is explicit.
            return (
                torch.zeros(empty_width, device=device),
                torch.ones(empty_width, device=device),
            )
        std = (
            (self.m2 / max(1, self.count - correction))
            .clamp_min(0)
            .sqrt()
            .clamp_min(1e-6)
        )
        return self.mean.float(), std.float()


@torch.no_grad()
def fit_normalization_moments(ev, runs, pool, cfg, *, diagnostics=None):
    """Full TRAIN, valid frozen pre-APSI cosine pairs, streaming FP64 moments.

    All query IDs must occur once; chunk size and bank order cannot select a prefix.
    Image features retain sample std; pair features use population std and 1e-6 floor.
    """
    from rcr.common.protocol import require_training

    require_training(cfg)
    if any(run.get("split", "train") != "train" for run in runs):
        raise PermissionError("normalization fitting requires TRAIN, never VAL/TEST")
    step = cfg["rerank"]["train"]["normalization_batch_size"]
    probe = normalization_probe(cfg).to(ev.device)
    image, pair = StreamingMoments(), StreamingMoments()
    identity = (
        StreamingMoments() if cfg.get("ablation") == "image-level-fusion" else None
    )
    query_ids = []
    pair_width = None
    for run in runs:
        n = len(run["sample_ids"])
        if sorted(pool.cpu().tolist()) != list(range(n)):
            raise ValueError("normalization requires every TRAIN query exactly once")
        query_ids.append(sorted(run["sample_ids"]))
        for indices in pool.split(step):
            image.update(run["image_features"][indices].flatten(0, 1))
            if identity is not None:
                if "initial_z_id" not in run:
                    raise ValueError(
                        "rebuild the bank with initial_z_id for image fusion"
                    )
                identity.update(run["initial_z_id"][indices].reshape(-1, 1))
                continue
            x, _, member, owner = probe.features(
                public_evidence(ev), scoring_run(run), indices
            )
            pair_width = x.shape[-1]
            pair.update(x[member[owner]])
    stats = {
        "image_features": image.finish(correction=1),
        **(
            {"pair_features": pair.finish(empty_width=pair_width, device=ev.device)}
            if identity is None
            else {"initial_z_id": identity.finish(correction=1)}
        ),
    }
    validate_image_moments(stats)
    if diagnostics is not None:
        diagnostics.update(
            policy="full-train-streaming-fp64-v1",
            query_ids_sha256=tensor_digest(query_ids),
            queries=sum(map(len, query_ids)),
            pair_rows=pair.count,
            image_rows=image.count,
            empty_pair_policy="mean=0,std=1",
            pair_correction=0,
            image_correction=1,
        )
    return stats


def swap_loss(scores, swapped, columns, margin):
    """Mean softplus(m - [S(q, I+) - S(q_swap, I+)]) at each query's target column."""
    gap = (scores - swapped).gather(1, columns[:, None])
    return F.softplus(margin - gap).mean()


def fit_reranker(
    cfg: dict,
    ev: RerankerEvidence,
    seed: int,
    *,
    output: Path | None = None,
    signature: str = "",
    checkpoint_metadata: dict | None = None,
    normalization: dict,
    tracker: Tracker | None = None,
) -> tuple[Module, dict, list[dict]]:
    """Train one model on every TRAIN query; returns (model, stats, history)."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    settings = cfg["rerank"]["train"]
    device = ev.device
    configure_determinism(cfg["runtime"]["deterministic"])
    runs = ev.banks["train"]
    if len(runs) != 1 or seed != pipeline_seed(cfg):
        raise ValueError("reranker requires exactly its own pipeline seed")
    run = runs[0]
    n = len(run["sample_ids"])
    from rcr.common.runtime import restore_rng_state

    seed_everything(seed)
    stats = {
        k: tuple(t.to(device) for t in v) for k, v in normalization["moments"].items()
    }
    validate_image_moments(stats)
    restore_rng_state(normalization["rng_after_probe"])
    model = build_reranker(cfg).to(device)
    if getattr(model, "role_fit_mode", None) == "joint":
        from rcr.whoweave.rerank.role_term import estimate_sigma

        with isolated_evaluation():
            sigma, _ = estimate_sigma(ev, run, settings["batch_size"])
        model.role_sigma.copy_(sigma)
    optimizer = torch.optim.Adam(
        model.parameter_groups(
            settings["lr"], settings["condition_reader_lr"], settings["weight_decay"]
        )
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    batch, history, step = settings["batch_size"], [], 0
    first, table, best = 0, [], None
    if output is not None and (output / "last.pt").exists():
        saved = resume_epoch(
            output / "last.pt", signature, model, optimizer, generators=(generator,)
        )
        first, history, step, table, best = (
            saved["epoch"],
            saved["history"],
            saved["steps"],
            saved["selection_table"],
            saved["best"],
        )
        if tracker is not None:
            tracker.check_resume(saved.get("tracking"))
        stats = {
            k: tuple(t.to(device) for t in v)
            for k, v in saved["normalization_moments"].items()
        }
        validate_image_moments(stats)
        snapshot = output / f"epoch-{first}.pt"
        if first in settings["validation_epochs"] and not snapshot.exists():
            save_torch(saved, snapshot)
        if best is not None:
            selected = output / f"seed-{seed}.pt"
            if not selected.exists():
                candidate = torch.load(
                    output / f"epoch-{best['epoch']}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                if candidate["signature"] != signature:
                    raise ValueError("selected snapshot provenance differs")
                save_torch(candidate, selected)
        write_json(output / "selection.json", {"selected": best, "table": table})
        write_json(output / "history.json", history)
    swap_weight = getattr(model, "swap_weight", settings["swap_weight"])
    if swap_weight:
        from rcr.whoweave.reader.pairs import swap_columns, swap_memberships

        columns, coverage = swap_columns(cfg, run, ev.image_ids)
        swapped = swap_memberships(run)
        print(json.dumps({"swap_pairs": coverage}), flush=True)
    for epoch in range(first, settings["epochs"]):
        order = torch.randperm(n, generator=generator).to(device)
        started, losses, shares, gradients = time.time(), [], [], []
        ranks, swap_losses = [], []
        model.train()
        for start in range(0, n, batch):
            pick = order[start : start + batch]
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            scores = model(public_evidence(ev), scoring_run(run), pick, stats)
            crop_share = model.scene_interaction.mean_crop_share
            loss = listwise_loss(scores, run["full_positive_mask"][pick])
            rank_value = float(loss.detach())
            chosen = columns[pick] >= 0 if swap_weight else None
            if swap_weight and chosen.any():
                rows = pick[chosen]
                penalty = swap_loss(
                    scores[chosen],
                    model(
                        public_evidence(ev),
                        scoring_run(swapped),
                        rows,
                        stats,
                        swap=True,
                    ),
                    columns[rows],
                    settings["swap_margin"],
                )
                loss = loss + swap_weight * penalty
                swap_losses.append(float(penalty.detach()))
            loss.backward()
            loss_value = float(loss.detach())
            if crop_share is not None and math.isfinite(crop_share):
                shares.append(crop_share)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            if not math.isfinite(loss_value) or not torch.isfinite(grad):
                raise FloatingPointError("nonfinite reranker loss or gradient norm")
            optimizer.step()
            losses.append(loss_value)
            ranks.append(rank_value)
            step += 1
            gradients.append(float(grad))
            if tracker is not None:
                with isolated_tracking():
                    diagnostics = model.scene_interaction.diagnostics()
                tracker.step(
                    step,
                    {
                        "train/loss": loss_value,
                        "train/listwise_loss": rank_value,
                        **optimizer_metrics(optimizer, model.parameters()),
                        **gpu_metrics(device),
                        **diagnostics,
                        **(
                            {
                                "apsi/crop_share": shares[-1],
                                "apsi/scene_share": 1 - shares[-1],
                            }
                            if shares
                            else {}
                        ),
                    },
                )
        record = {
            "epoch": epoch + 1,
            "loss": sum(losses) / len(losses),
            "seconds": round(time.time() - started, 1),
            "steps": step,
        }
        if swap_losses:
            record["swap_loss"] = sum(swap_losses) / len(swap_losses)
        if shares:
            record["crop_share"] = sum(shares) / len(shares)
        history.append(record)
        improved, metrics, validation_seconds = False, {}, 0.0
        if "val" in ev.banks and epoch + 1 in settings["validation_epochs"]:
            from rcr.whoweave.rerank.evaluate import score_shortlist
            from rcr.whoweave.rerank.metrics import per_query_gallery_metrics
            from rcr.whoweave.rerank.results import metric_values

            validation_started = time.perf_counter()
            val = ev.banks["val"][0]
            with isolated_evaluation(model, generator):
                per_query = per_query_gallery_metrics(
                    val,
                    score_shortlist(
                        ev, model, stats, val, cfg["rerank"]["evaluate"]["batch_size"]
                    ),
                    diagnostics=True,
                )
                metrics = metric_values(per_query, val["case_types"])
            validation_seconds = time.perf_counter() - validation_started
            row = {"epoch": epoch + 1, **metrics}
            table.append(row)
            improved = best is None or selection_key(
                "rerank", row, epoch + 1
            ) > selection_key("rerank", best, best["epoch"])
            if improved:
                best = row
        if tracker is not None:
            tracker.epoch(
                epoch + 1,
                {
                    "train/loss": record["loss"],
                    "train/listwise_loss": sum(ranks) / len(ranks),
                    **optimizer_metrics(optimizer, model.parameters()),
                    "gradient_norm": sum(gradients) / len(gradients),
                    "time/train_seconds": record["seconds"],
                    "time/validation_seconds": validation_seconds,
                    **gpu_metrics(device),
                    **(
                        {
                            "apsi/crop_share": record["crop_share"],
                            "apsi/scene_share": 1 - record["crop_share"],
                        }
                        if shares
                        else {}
                    ),
                    **{f"val/{k}": v for k, v in metrics.items()},
                    **(
                        {
                            "selection/mean_full_macro_map": (
                                metrics["full_map"] + metrics["macro_full_map"]
                            )
                            / 2
                        }
                        if metrics
                        else {}
                    ),
                },
            )
        if output is not None:
            saved = epoch_checkpoint(
                model,
                optimizer,
                epoch + 1,
                signature,
                generators=(generator,),
                **(checkpoint_metadata or {}),
                seed=seed,
                history=history,
                steps=step,
                selection_table=table,
                best=best,
                tracking=tracker.state_dict() if tracker is not None else None,
                normalization_moments={
                    k: tuple(t.cpu() for t in v) for k, v in stats.items()
                },
            )
            save_torch(saved, output / "last.pt")
            if epoch + 1 in settings["validation_epochs"]:
                save_torch(saved, output / f"epoch-{epoch + 1}.pt")
            if improved:
                save_torch(saved, output / f"seed-{seed}.pt")
            write_json(output / "selection.json", {"selected": best, "table": table})
            write_json(output / "history.json", history)
        print(json.dumps(record), flush=True)
        if tracker is not None and best is not None and output is not None:
            tracker.selection(best, output / f"seed-{seed}.pt", table)
    if tracker is not None and best is not None and output is not None:
        tracker.selection(best, output / f"seed-{seed}.pt", table)
    bad = [name for name, p in model.named_parameters() if not torch.isfinite(p).all()]
    if bad:
        raise FloatingPointError(f"non-finite parameters: {bad}")
    return model.eval(), stats, history


def fit_normalization_phase(cfg, ev):
    """Fit once on TRAIN; later fits/resumes restore the recorded probe RNG state."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    from rcr.common.runtime import rng_state
    from rcr.whoweave.evidence.fitted import load_phase, phase_path, publish_phase

    if phase_path(cfg, "normalization").exists():
        return load_phase(cfg, "normalization")["values"]
    started = time.perf_counter()
    seed_everything(pipeline_seed(cfg))
    runs = ev.banks["train"]
    pool = torch.arange(len(runs[0]["sample_ids"]), device=ev.device)
    diagnostics = {}
    moments = fit_normalization_moments(ev, runs, pool, cfg, diagnostics=diagnostics)
    values = {
        "moments": {k: tuple(t.cpu() for t in v) for k, v in moments.items()},
        "rng_after_probe": rng_state(),
        "fit_diagnostics": diagnostics,
    }
    publish_phase(
        cfg,
        "normalization",
        values,
        [
            phase_path(cfg, p)
            for p in (
                "scene-basis",
                "identity",
                "pretrained",
                "role-reader",
                "position-reader",
            )
        ]
        + (
            [phase_path(cfg, "role-reader-refit")]
            if cfg["ablation"] in ("refit-views", "without-cross-fitting")
            else []
        )
        + [
            Path(cfg["evidence"]["candidate_bank_dir"])
            / f"candidate-bank-seed-{pipeline_seed(cfg)}-train.pt",
        ],
        details={"train_evidence": evidence_fingerprint(cfg), **diagnostics},
        tracking_metrics={
            "normalization/fit_seconds": time.perf_counter() - started,
            "normalization/train_queries": len(pool),
        },
    )
    return values


def train_reranker(cfg: dict) -> None:
    """Fit a single independent pipeline, resuming only matching epoch state."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    device, seed = _device(cfg), pipeline_seed(cfg)
    if cfg["ablation"] is not None:
        from rcr.common.protocol import require_locked_upstream

        require_locked_upstream(cfg)
        from rcr.common.provenance import fit_extension
        from rcr.whoweave.ablation import prepare_ablation

        fit_extension(cfg["rerank"]["output_dir"], create=True)

        prepare_ablation(cfg)
    output = Path(cfg["rerank"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    ev = load_reranker_evidence(cfg, ("train", "val"), device)
    fingerprint = evidence_fingerprint(cfg)
    signature = tensor_digest(
        {
            "seed": seed,
            "ablation": cfg["ablation"],
            "scorer_schema": scorer_schema(cfg),
            "model": cfg["rerank"]["model"],
            "train": cfg["rerank"]["train"],
            "train_evidence": fingerprint,
            "val_evidence": evidence_fingerprint(cfg, ("val",)),
            "source": source_digest(),
            "runtime": numerical_runtime(device),
        }
    )
    from rcr.whoweave.evidence.fitted import phase_path

    normalization = fit_normalization_phase(cfg, ev)
    metadata = {
        "normalization_sha256": sha256_file(phase_path(cfg, "normalization")),
        "config_digest": config_digest(cfg),
        "source_digest": source_digest(),
        "upstream_sha256": fingerprint,
        "format": CHECKPOINT_FORMAT,
        "scorer_schema": scorer_schema(cfg),
        "ablation": cfg["ablation"],
        "config": {
            k: cfg[k] for k in ("pipeline", "ablation", "rerank", "evidence", "coarse")
        },
        "reranker_config_digest": reranker_config_digest(cfg),
        "evidence_fingerprint": fingerprint,
    }
    write_json(output / "config.json", cfg)
    provenance = artifact_provenance(
        cfg, device, seeds={"pipeline": seed}, membership_sha256=ev.membership_sha256
    )
    provenance["scorer_schema"] = scorer_schema(cfg)
    with Tracker(
        cfg, output, "rerank", provenance={**metadata, "artifact": provenance}
    ) as tracker:
        tracker.summary(
            {
                "normalization": fitted_metrics(normalization["moments"]),
                "normalization_sha256": metadata["normalization_sha256"],
            }
        )
        fit_reranker(
            cfg,
            ev,
            seed,
            output=output,
            signature=signature,
            checkpoint_metadata=metadata,
            normalization=normalization,
            tracker=tracker,
        )
    for path in (
        output / f"seed-{seed}.pt",
        output / "last.pt",
        output / "selection.json",
        *sorted(output.glob("epoch-*.pt")),
    ):
        if path.exists():
            record_artifact(path, provenance)
