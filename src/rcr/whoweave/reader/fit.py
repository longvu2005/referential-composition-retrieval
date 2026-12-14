"""TRAIN fold loss selects one epoch for frozen Subject views."""

import copy
import json
import math
from pathlib import Path

import torch

from rcr.common.crossfit import crossfit_folds
from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import (
    pipeline_seed,
    pipeline_seeds,
    require_training,
    seed_config,
)
from rcr.common.provenance import source_digest
from rcr.common.runtime import isolated_evaluation, resolve_device, seed_everything
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.reader.data import inputs_digest, load_targets
from rcr.whoweave.reader.model import POLICY, RoleReader, SubjectConditionReader
from rcr.whoweave.reader.public import public_samples, training_samples
from rcr.whoweave.reader.stage import stage
from rcr.whoweave.reader.views import ViewTable, read_views


def bind_json(path, value):
    canonical = json.loads(json.dumps(value))
    if path.exists() and json.loads(path.read_text()) != canonical:
        raise ValueError("saved reader selection/view binding differs")
    if not path.exists():
        write_json(path, canonical)


def choose_epoch(histories, counts):
    """Pair-weighted held-out mean loss, with the earliest exact tie."""
    if len(histories) != 5 or len(counts) != 5 or min(counts) <= 0:
        raise ValueError("five nonempty held-out reader folds required")
    budget = len(histories[0])
    if not budget or any(
        [r["epoch"] for r in h] != list(range(1, budget + 1)) for h in histories
    ):
        raise ValueError("reader epoch histories differ")
    losses = [
        sum(n * h[e]["inner"]["loss"] for n, h in zip(counts, histories, strict=True))
        / sum(counts)
        for e in range(budget)
    ]
    if not all(math.isfinite(loss) for loss in losses):
        raise ValueError("nonfinite held-out reader loss")
    return min(range(1, budget + 1), key=lambda e: (losses[e - 1], e)), losses


def snapshot_reader(cfg, ev, path, signature, epoch):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["signature"] != signature or saved["epoch"] != epoch:
        raise ValueError("reader epoch source/fold signature differs")
    seed_everything(pipeline_seed(cfg))
    reader = RoleReader(cfg, ev.device, ev.reader_resources)
    reader.load_state_dict(saved["model_state_dict"])
    return SubjectConditionReader(reader).eval()


def fit_readers(cfg, ev, output):
    """Restrict fitting and epoch selection to the TRAIN bank."""
    budget = cfg["role_reader"]["epochs"]
    seed = pipeline_seed(cfg)
    require_training(cfg)
    train_ev = copy.copy(ev)
    train_ev.banks = {"train": ev.banks["train"]}
    train_ev.cfg = cfg
    run = train_ev.banks["train"][0]
    ids = run["sample_ids"]
    assignment, fold_digest = crossfit_folds(training_samples(cfg, ids), 5)
    training_sets = [[s for s in ids if assignment[s] != f] for f in range(5)]
    examples, counts = load_targets(cfg, train_ev, ids)
    base = {
        "source": source_digest(),
        "policy": POLICY,
        "settings": cfg["role_reader"],
        "text_encoder": cfg["text_encoder"],
        "token_length": cfg["architecture"]["token_length"],
        "logit_scale": float(ev.scene_logit_scale),
        "seed": seed,
        "train_ids": ids,
        "assignment": assignment,
        "fold_digest": fold_digest,
        "budget": budget,
        "examples": [
            (r["pair"]["pair_id"], r["sample"]["sample_id"], tensor_digest(r["target"]))
            for r in examples
        ],
        "supervision": inputs_digest(cfg),
    }
    histories, numbers, inner = [], [], []
    with isolated_evaluation(), torch.enable_grad():
        for f, training_ids in enumerate(training_sets):
            allowed = set(training_ids)
            training = [
                i for i, r in enumerate(examples) if r["sample"]["sample_id"] in allowed
            ]
            held = [
                i
                for i, r in enumerate(examples)
                if assignment[r["sample"]["sample_id"]] == f
            ]
            if not training or not held:
                raise ValueError("reader fold lacks strict TRAIN pairs")
            signature = tensor_digest(
                {**base, "fold": f, "training": training, "held_out": held}
            )
            model, history = stage(
                cfg,
                train_ev,
                examples,
                training,
                held,
                budget,
                seed,
                output / f"inner-{f}",
                signature,
                keep_epochs=True,
            )
            del model
            histories.append(history)
            numbers.append(len(held))
            inner.append(
                {
                    "fold": f,
                    "train_ids": training_ids,
                    "held_out_ids": [s for s in ids if assignment[s] == f],
                    "held_out_pairs": len(held),
                    "signature": signature,
                }
            )
        epoch, losses = choose_epoch(histories, numbers)
        for entry in inner:
            entry["epoch_sha256"] = {
                str(e): sha256_file(output / f"inner-{entry['fold']}/epoch-{e}.pt")
                for e in range(1, budget + 1)
            }
        selection = {
            "selected_epochs": epoch,
            "held_out_loss_by_epoch": losses,
            "counts": counts,
            "signature_inputs": base,
            "inner": inner,
        }
        bind_json(output / "selection.json", selection)
        outer_signature = tensor_digest(
            {
                **base,
                "selected_epochs": epoch,
                "selection_sha256": sha256_file(output / "selection.json"),
                "stage": "full-train",
            }
        )
        outer, _ = stage(
            cfg,
            train_ev,
            examples,
            list(range(len(examples))),
            [],
            epoch,
            seed,
            output / "outer",
            outer_signature,
        )
        train_ev.reader_resources = outer.resources
        ev.reader_resources = outer.resources
        readers = {
            entry["fold"]: snapshot_reader(
                cfg,
                train_ev,
                output / f"inner-{entry['fold']}/epoch-{epoch}.pt",
                entry["signature"],
                epoch,
            )
            for entry in inner
        }
        outer = SubjectConditionReader(outer).eval()
    return readers, outer, assignment, selection


@torch.no_grad()
def assemble_views(cfg, ev, readers, outer, assignment):
    samples, parts = [], []
    for split, banks in ev.banks.items():
        rows = public_samples(cfg, banks[0])
        values = ev.condition_sentences.new_empty(len(rows), 2, 768)
        for f, reader in readers.items() if split == "train" else [(None, outer)]:
            positions = [
                q
                for q, row in enumerate(rows)
                if split != "train" or assignment[row["sample_id"]] == f
            ]
            if positions:
                values[positions] = read_views(reader, ev, [rows[q] for q in positions])
        samples.extend(rows)
        parts.append(values)
    if len({r["sample_id"] for r in samples}) != len(samples):
        raise ValueError("TRAIN/validation query IDs overlap")
    ev.condition_views = ViewTable(outer, samples, torch.cat(parts))


def train_role_reader(cfg):
    from rcr.whoweave.evidence.fitted import load_phase, phase_path, publish_phase
    from rcr.whoweave.rerank.evidence import RerankerEvidence

    require_training(cfg)
    if cfg["pipeline"]["seed"] is None:
        for seed in pipeline_seeds(cfg):
            train_role_reader(seed_config(cfg, seed))
        return
    if cfg["ablation"] is not None:
        raise ValueError("role reader is a shared main upstream stage")
    path = phase_path(cfg, "role-reader")
    if path.exists():
        return load_phase(cfg, "role-reader")
    ev = RerankerEvidence(cfg, ("train",), resolve_device(cfg), load_reader=False)
    output = path.parent.parent / "role-reader"
    readers, outer, assignment, selection = fit_readers(cfg, ev, output)
    grounding_folds = json.loads(
        (Path(cfg["grounding"]["predictions_path"]).parent / "folds.json").read_text()
    )
    if grounding_folds["sha256"] != selection["signature_inputs"]["fold_digest"]:
        raise ValueError("grounder and reader cross-fit assignments differ")
    validation_ids = (
        (Path(cfg["data"]["final_dir"]) / "splits/val.txt").read_text().split()
    )
    ev.banks["val"] = [{"sample_ids": validation_ids, "split": "val"}]
    assemble_views(cfg, ev, readers, outer, assignment)
    n = len(ev.banks["train"][0]["sample_ids"])
    values = {
        "sample_ids": ev.banks["train"][0]["sample_ids"],
        "train_views": ev.condition_views.vectors[:n].cpu(),
        "validation_ids": validation_ids,
        "validation_views": ev.condition_views.vectors[n:].cpu(),
        "samples": ev.condition_views.samples,
        "outer_state": {k: v.cpu() for k, v in outer.reader.state_dict().items()},
        "selection": selection,
        "fold_digest": selection["signature_inputs"]["fold_digest"],
    }
    inputs = [phase_path(cfg, p) for p in ("identity", "pretrained", "scene-basis")]
    inputs += [Path(p) for p in inputs_digest(cfg)]
    inputs += [
        Path(cfg["data"]["final_dir"]) / "splits" / f"{split}.txt"
        for split in ("train", "val")
    ]
    inputs += [
        Path(cfg["evidence"][k])
        for k in ("condition_sentences_path", "condition_sentence_index_path")
    ]
    inputs += [
        Path(cfg["evidence"]["candidate_bank_dir"])
        / f"candidate-bank-seed-{pipeline_seed(cfg)}-train.pt"
    ]
    inputs += [
        p for p in output.rglob("*") if p.is_file() and not p.name.startswith("._")
    ]
    return publish_phase(
        cfg,
        "role-reader",
        values,
        inputs,
        details={
            "fold_digest": values["fold_digest"],
            "selected_epochs": selection["selected_epochs"],
        },
    )
