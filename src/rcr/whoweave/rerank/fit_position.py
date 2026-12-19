"""TRAIN-only cross-fitted position reader; full-TRAIN reader for public inference."""

import copy
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.crossfit import crossfit_folds
from rcr.common.protocol import (
    pipeline_seed,
    pipeline_seeds,
    require_training,
    seed_config,
)
from rcr.common.runtime import isolated_evaluation, resolve_device, seed_everything
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.evidence.fitted import load_phase, phase_path, publish_phase
from rcr.whoweave.reader.data import inputs_digest, load_targets
from rcr.whoweave.reader.fit import choose_epoch
from rcr.whoweave.reader.public import training_samples
from rcr.whoweave.rerank.position import PositionReader, relative_geometry, role_tokens


def fit_position(
    cfg, tokens, rows, change, index, held, epochs, reader_class=PositionReader
):
    seed = pipeline_seed(cfg)
    settings = cfg["position_reader"]
    seed_everything(seed)
    model = reader_class().to(rows.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    order = torch.Generator().manual_seed(seed)
    history, states = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        for pick in index[
            torch.randperm(len(index), generator=order).to(rows.device)
        ].split(settings["batch_size"]):
            loss = F.softplus(
                -(model(tokens, rows[pick], settings["dropout"]) * change[pick]).sum(
                    (1, 2)
                )
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            margin = (
                (model(tokens, rows[held]) * change[held]).sum((1, 2))
                if len(held)
                else torch.zeros(1)
            )
        history.append(
            {
                "epoch": epoch,
                "inner": {
                    "loss": float(F.softplus(-margin).mean()),
                    "accuracy": float((margin > 0).float().mean()),
                },
            }
        )
        states.append(
            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        )
    return history, states


def train_position_reader(cfg):
    from rcr.whoweave.ablation.position_controls import POSITION_CONTROLS, train_control

    if cfg["ablation"] in POSITION_CONTROLS:
        return train_control(cfg)
    if cfg["ablation"] is not None:
        raise ValueError("position reader is a shared main upstream phase")
    return fit_position_phase(cfg, PositionReader, training_geometry)


def training_geometry(ev, rows):
    people = ev.people[rows]
    return relative_geometry(people[:, 0], people[:, 1]), relative_geometry(
        people[:, 1], people[:, 0]
    )


def fit_position_phase(cfg, reader_class, geometry):
    from rcr.whoweave.rerank.evidence import RerankerEvidence

    require_training(cfg)
    if cfg["pipeline"]["seed"] is None:
        for seed in pipeline_seeds(cfg):
            fit_position_phase(seed_config(cfg, seed), reader_class, geometry)
        return
    if phase_path(cfg, "position-reader").exists():
        return load_phase(cfg, "position-reader")
    ev = RerankerEvidence(cfg, ("train",), resolve_device(cfg), load_position=False)
    ids = ev.banks["train"][0]["sample_ids"]
    assignment, fold_digest = crossfit_folds(training_samples(cfg, ids))
    if fold_digest != load_phase(cfg, "role-reader")["values"]["fold_digest"]:
        raise ValueError("position and role reader folds differ")
    strict = copy.deepcopy(cfg)
    strict["role_reader"]["targets"] = "single"
    examples, counts = load_targets(strict, ev, ids)
    tokens = role_tokens(ev.condition_views, ev.device)
    examples = [
        e
        for e in examples
        if int(tokens["row"][ev.condition_views.by_id[e["sample"]["sample_id"]]]) >= 0
    ]
    rows = torch.tensor(
        [
            int(tokens["row"][ev.condition_views.by_id[e["sample"]["sample_id"]]])
            for e in examples
        ],
        device=ev.device,
    )
    folds = torch.tensor(
        [assignment[e["sample"]["sample_id"]] for e in examples], device=ev.device
    )
    detections = torch.tensor(
        [e["detection_rows"] for e in examples], device=ev.device
    ).squeeze(-1)
    d12, d21 = geometry(ev, detections)
    change = torch.stack((d12 - d21, d21 - d12), 1)
    every = torch.arange(len(rows), device=ev.device)
    histories, snapshots, numbers = [], [], []
    if any(int((folds == f).sum()) == 0 for f in range(5)):
        raise ValueError(
            "position reader requires verified pairs in all five TRAIN folds"
        )
    with isolated_evaluation(), torch.enable_grad():
        for f in range(5):
            history, states = fit_position(
                cfg,
                tokens,
                rows,
                change,
                every[folds != f],
                every[folds == f],
                cfg["position_reader"]["epochs"],
                reader_class,
            )
            histories.append(history)
            snapshots.append(states)
            numbers.append(int((folds == f).sum()))
        epoch, losses = choose_epoch(histories, numbers)
        _, full = fit_position(
            cfg, tokens, rows, change, every, every[:0], epoch, reader_class
        )
    # VAL vectors use the selected full-TRAIN reader; TRAIN stays OOF.
    from rcr.whoweave.reader.public import public_samples
    from rcr.whoweave.reader.views import ViewTable

    val_ids = (Path(cfg["data"]["final_dir"]) / "splits/val.txt").read_text().split()
    samples = ev.condition_views.samples + public_samples(
        cfg, {"sample_ids": val_ids, "split": "val"}
    )
    table = ViewTable(
        ev.condition_views.reader,
        samples,
        torch.empty(len(samples), 2, 768, device=ev.device),
    )
    tokens = role_tokens(table, ev.device)
    vectors = torch.zeros(len(samples), 2, 5)
    with isolated_evaluation(), torch.no_grad():
        model = reader_class().to(ev.device).eval()
        for f in [None, *range(5)]:
            chosen = [
                q
                for q, sample in enumerate(samples)
                if assignment.get(sample["sample_id"]) == f
                and int(tokens["row"][q]) >= 0
            ]
            if chosen:
                model.load_state_dict(
                    full[-1] if f is None else snapshots[f][epoch - 1]
                )
                vectors[chosen] = torch.cat(
                    [model(tokens, r).cpu() for r in tokens["row"][chosen].split(256)]
                )
    values = {
        "sample_ids": [s["sample_id"] for s in samples],
        "vectors": vectors,
        "state": full[-1],
        "fold_states": [s[epoch - 1] for s in snapshots],
        "fold_digest": fold_digest,
        "selected_epochs": epoch,
        "held_out_loss_by_epoch": losses,
        "histories": histories,
        "held_out_pairs": numbers,
        "counts": counts,
        "pairs": len(rows),
        "supervision_digest": tensor_digest(
            {"rows": rows, "change": change, "folds": folds}
        ),
        "policy": "TRAIN-own-held-out-fold;non-TRAIN-full-fit;changed-text-full-fit",
    }
    inputs = [
        phase_path(cfg, p)
        for p in ("role-reader", "identity", "pretrained", "scene-basis")
    ]
    inputs += [Path(p) for p in inputs_digest(cfg)]
    inputs += [
        Path(cfg["evidence"]["candidate_bank_dir"]) / name
        for name in (
            "gallery-geometry.pt",
            f"candidate-bank-seed-{pipeline_seed(cfg)}-train.pt",
        )
    ]
    inputs += [
        Path(cfg["data"]["final_dir"]) / "splits" / f"{s}.txt" for s in ("train", "val")
    ]
    return publish_phase(
        cfg,
        "position-reader",
        values,
        inputs,
        details={"fold_digest": fold_digest, "selected_epochs": epoch},
    )
