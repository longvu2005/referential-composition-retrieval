"""Role loss, per-epoch snapshots and exact resumable TRAIN optimization."""

from __future__ import annotations

import numpy as np
import torch

from rcr.common.io import write_json
from rcr.common.runtime import seed_everything
from rcr.common.torch_io import (
    epoch_checkpoint,
    resume_epoch,
    save_torch,
)
from rcr.whoweave.reader.model import RoleReader, role_loss, role_margin


def public_row(row):
    return {
        "sample_id": row["sample_id"],
        "final_change": row["final_change"],
        "subjects": [{"subject_id": s["subject_id"]} for s in row["subjects"]],
    }


def cached_vectors(ev, samples):
    rows = [ev.condition_sentence_index.get(s["sample_id"], -1) for s in samples]
    from rcr.whoweave.rerank.evidence import gather_condition_sentences

    return gather_condition_sentences(
        ev.condition_sentences, torch.tensor(rows, device=ev.device)
    )


def batches(model, ev, examples, indices):
    samples = [public_row(examples[i]["sample"]) for i in indices]
    target = torch.stack([examples[i]["target"] for i in indices])
    views = model(samples, cached_vectors(ev, samples))
    return views, target


@torch.no_grad()
def measure(model, ev, examples, indices):
    loss, accuracy, margins = [], [], []
    for start in range(0, len(indices), ev.cfg["role_reader"]["batch_size"]):
        chosen = indices[start : start + ev.cfg["role_reader"]["batch_size"]]
        views, target = batches(model, ev, examples, chosen)
        margin = role_margin(views, target)
        loss.extend(
            torch.nn.functional.softplus(-margin * ev.scene_logit_scale).tolist()
        )
        accuracy.extend(
            ((margin > 1e-6).float() + 0.5 * (margin.abs() <= 1e-6)).tolist()
        )
        margins.extend(margin.tolist())
    return {
        "loss": float(np.mean(loss)),
        "role_accuracy": float(np.mean(accuracy)),
        "mean_margin": float(np.mean(margins)),
    }


def stage(
    cfg,
    ev,
    examples,
    training,
    validation,
    epochs,
    seed,
    output,
    signature,
    *,
    keep_epochs=False,
):
    seed_everything(seed)
    model = RoleReader(cfg, ev.device, getattr(ev, "reader_resources", None))
    ev.reader_resources = model.resources
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["role_reader"]["lr"],
        weight_decay=cfg["role_reader"]["weight_decay"],
    )
    generator = torch.Generator().manual_seed(seed)
    output.mkdir(parents=True, exist_ok=True)
    history, first = [], 0
    if (output / "last.pt").exists():
        record = resume_epoch(
            output / "last.pt", signature, model, optimizer, generators=(generator,)
        )
        history, first = record["history"], record["epoch"]
        if keep_epochs:
            for epoch in range(1, first + 1):
                snapshot = torch.load(
                    output / f"epoch-{epoch}.pt", map_location="cpu", weights_only=True
                )
                if snapshot["epoch"] != epoch or snapshot["signature"] != signature:
                    raise ValueError("reader epoch snapshot signature differs")
    for epoch in range(first, epochs):
        order = torch.randperm(len(training), generator=generator).tolist()
        gradients, deltas = [], []
        if str(ev.device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for start in range(0, len(order), cfg["role_reader"]["batch_size"]):
            indices = [
                training[i]
                for i in order[start : start + cfg["role_reader"]["batch_size"]]
            ]
            optimizer.zero_grad(set_to_none=True)
            views, targets = batches(model, ev, examples, indices)
            loss = role_loss(views, targets, ev.scene_logit_scale) + sum(
                p.sum() * 0 for p in model.parameters()
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError("nonfinite role-reader loss/gradient")
            gradients.append(float(norm))
            deltas.extend(model.last_delta.abs().tolist())
            optimizer.step()
        record = {
            "epoch": epoch + 1,
            "train": measure(model, ev, examples, training),
            "inner": measure(model, ev, examples, validation) if validation else None,
            "grad_norm": float(np.mean(gradients)),
            "delta_abs_mean": float(np.mean(deltas)) if deltas else 0.0,
            "delta_abs_max": max(deltas, default=0.0),
            "peak_bytes": torch.cuda.max_memory_allocated()
            if str(ev.device).startswith("cuda")
            else None,
        }
        history.append(record)
        if keep_epochs:
            save_torch(
                {
                    "epoch": epoch + 1,
                    "signature": signature,
                    "model_state_dict": model.state_dict(),
                },
                output / f"epoch-{epoch + 1}.pt",
            )
        save_torch(
            epoch_checkpoint(
                model,
                optimizer,
                epoch + 1,
                signature,
                generators=(generator,),
                history=history,
            ),
            output / "last.pt",
        )
        write_json(output / "history.json", history)
    return model, history
