"""Training objectives, sampling, memory equivalence and checkpoint recovery."""

import copy
import json
import math
import os
import random
import signal
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch import nn
from transformers import CLIPTextConfig, CLIPTextModelWithProjection

from rcr.common.config import (
    RENAMED_KEYS,
    load_config,
    override_config,
    validate_training_schedule,
)
from rcr.common.io import sha256_file
from rcr.common.runtime import configure_determinism, resolve_device
from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.runner import evaluate_run
from rcr.proposed import losses, ranking, retrieve, sampling
from rcr.proposed import train as training
from rcr.proposed.batch import build_batch, build_supervision, prepare_visual_batch
from rcr.proposed.contracts import SHARED_BINDING_ARCHITECTURE
from rcr.proposed.losses import (
    _context_scores,
    compute_loss,
    partial_matching_loss,
    rejection_hinge_loss,
    retrieval_loss,
)
from rcr.proposed.nn.encoders import TextEncoder
from rcr.proposed.resume import capture_rng, restore_rng, training_lock
from rcr.proposed.sampling import (
    CandidateIndex,
    annotation_candidate_pools,
    sample_candidates,
    sampling_settings,
)
from rcr.proposed.supervision import TrainSupervision
from tests.helpers import (
    TextBackbone,
    Tokenizer,
    _add_gallery_image,
    _fusion_example,
    _has_gradient,
    _only_loss,
    _sample,
)
from tools.run import main

# Objectives, warmup, validation and checkpoint selection.


def _enable_text_lora(cfg, monkeypatch):
    cfg["model"]["text_lora"].update(enabled=True, last_layers=2, rank=4)

    def load(*args, **kwargs):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(41)
            return CLIPTextModelWithProjection(
                CLIPTextConfig(
                    vocab_size=8,
                    hidden_size=8,
                    intermediate_size=16,
                    projection_dim=8,
                    num_hidden_layers=3,
                    num_attention_heads=2,
                    eos_token_id=2,
                )
            )

    monkeypatch.setattr(
        sys.modules["transformers"].CLIPTextModelWithProjection, "from_pretrained", load
    )


@pytest.mark.parametrize("empty", [False, True])
def test_bulk_supervision_preserves_member_labels_and_vocabulary_order(empty):
    ids = [[], []] if empty else [[None, "A", "B", "A"], ["C", None, "B", "D"]]
    subjects = [
        [{"identity_ids": ["A", "B", "A"]}, {"identity_ids": ["B"]}],
        [{"identity_ids": ["C", "D"]}, {"identity_ids": ["B"]}],
    ]
    vocabulary = {"B": 0}
    targets, labels = build_supervision(ids, subjects, vocabulary)
    if empty:
        assert labels.shape == (2, 0) and targets.shape == (2, 2, 0)
        assert vocabulary == {"B": 0}
    else:
        assert labels.tolist() == [[-1, 1, 0, 1], [2, -1, 0, 3]]
        assert targets.tolist() == [
            [[0, 1, 1, 1], [0, 0, 1, 0]],
            [[1, 0, 0, 1], [0, 0, 1, 0]],
        ]
        assert vocabulary == {"B": 0, "A": 1, "C": 2, "D": 3}


@pytest.fixture
def relational_partial_run(tiny_training_run):
    cfg, cache, _, _ = tiny_training_run
    data = training.load_rcr_data()
    sample = data.samples_by_id["train"]
    sample.update(
        case_type="RELATIONAL",
        final_desc="Identify Subject 1 as the man and Subject 2 as the woman",
        final_change="then retrieve images where Subject 1 is left of Subject 2",
    )
    sample["subjects"].append({"subject_id": 2, "identity_ids": ["p2"]})
    cache.boxes = torch.tensor([[0.0, 0, 0.45, 1], [0.55, 0, 1, 1]]).expand(6, 2, 4)
    cache.mask = torch.ones(6, 2, dtype=torch.bool)
    cache.persons = cache.persons[:2, 0].expand(6, -1, -1)
    for image in ("q", "a"):
        data.gt_head_boxes_by_image[image].append(
            {"identity_id": "p2", "x": 0.7, "y": 0.1, "width": 0.1, "height": 0.1}
        )
    return cfg, cache, data, sample


def _set_query_case(sample, case):
    sample["case_type"] = case
    if case in ("INDIVIDUAL", "GROUP"):
        ids = ["p1"] if case == "INDIVIDUAL" else ["p1", "p2"]
        sample.update(
            subjects=[{"subject_id": 1, "identity_ids": ids}],
            final_desc="Identify Subject 1 as the selected subject",
            final_change="then retrieve images where Subject 1 is standing",
        )


@pytest.mark.parametrize("case", CASE_TYPES)
@pytest.mark.parametrize(
    "target_state", ["verified", "undetected", "multi_head", "unknown_head"]
)
def test_partial_matching_uses_image_presence_before_crop_alignment(
    relational_partial_run, target_state, case
):
    _, cache, data, sample = relational_partial_run
    _set_query_case(sample, case)
    head = data.gt_head_boxes_by_image["q"][1]
    if target_state == "undetected":
        data.gt_head_boxes_by_image["n"][0]["x"] = 1.2
    if target_state == "unknown_head":
        data.gt_head_boxes_by_image["n"].append({**head, "identity_id": None})
    if target_state == "multi_head":
        data.gt_head_boxes_by_image["n"].append(
            {**head, "identity_id": "other", "x": 0.1}
        )
    supervision = TrainSupervision(data, cache)
    supervision.prepare([sample], all_train=True)
    _, partials = annotation_candidate_pools(data, [sample], ["a", "n"])
    options = dict(
        supervision=supervision,
        identity_image_ids=[{"a"}],
        partial_identity_pools=partials,
        load_target_context=False,
    )
    batch = training.prepare_visual_batch([sample], [["n", "a"]], cache, **options)
    if case == "INDIVIDUAL":
        assert "train" not in partials
        assert batch["partial_matching_rows"].shape == (0, 4)
        assert batch["partial_matching_absent_rows"] == 0
        return
    # The absent person competes even with the unknown second detection.
    rows, masks = (
        batch["partial_matching_rows"].tolist(),
        batch["partial_matching_mask"].tolist(),
    )
    if target_state == "unknown_head":
        # A remains verified. The unidentified head prevents a null label for B.
        assert rows == [[0, 0, 0, 0]] and masks == [[True, False]]
        assert batch["partial_matching_absent_rows"] == 0
        return
    assert rows[-1] == [0, 0, 1, 2] and masks[-1] == [True, True]
    assert batch["partial_matching_absent_rows"] == 1
    if target_state == "verified":
        assert rows[:-1] == [[0, 0, 0, 0]] and masks[:-1] == [[True, False]]
        assert batch["partial_matching_unverified_present"] == 0
    else:
        assert len(rows) == 1 and batch["partial_matching_unverified_present"] == 1
    assert batch["partial_matching_present_rows"] == len(rows) - 1
    assert batch["target_identity_labels"][0, 0].tolist() == [-1, -1]


def test_clean_crop_takes_priority_and_ambiguous_labels_stay_out_of_training(
    tiny_training_run,
):
    cfg, cache, _, _ = tiny_training_run
    data = training.load_rcr_data()
    sample = data.samples_by_id["train"]
    for img in ("q", "a"):
        data.gt_head_boxes_by_image[img] = [
            {"identity_id": "p1", "x": 4.5, "y": 0.5, "width": 1.0, "height": 1.0},
            {"identity_id": "other", "x": 7.5, "y": 3.5, "width": 1.0, "height": 1.0},
        ]
    cache.boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 6.0, 8.0]]).expand(
        len(cache.image_ids), -1, -1
    )
    cache.persons = cache.persons.expand(-1, 2, -1)
    cache.mask = cache.mask.expand(-1, 2)
    cache_path = Path(cfg["cache"]["supervision_file"])
    supervision = TrainSupervision(data, cache, cache_file=cache_path)
    supervision.prepare([sample], all_train=True)
    # Reopen the persisted labels to exercise both cache paths.
    supervision = TrainSupervision(data, cache, cache_file=cache_path)
    supervision.prepare([sample], all_train=True)
    assert supervision.load_ids(["q"]) == [["other", "p1"]]
    assert supervision.load_ids(["q"], supplemental=True) == [[None, "p1"]]
    assert supervision.identity_crops()["p1"][:2] == [("q", 1), ("a", 1)]

    batch = prepare_visual_batch(
        [sample],
        [["a", "n"]],
        cache,
        supervision=supervision,
        identity_image_ids=[{"a"}],
        audit_context_members=True,
    )
    assert batch["grounding_targets"].tolist() == [[[0.0, 1.0]]]
    assert batch["query_identity_labels"].tolist() == [[-1, 0]]
    assert batch["target_identity_labels"][0, 0].tolist() == [-1, 0]
    assert batch["context_query_multi_head_crops"].tolist() == [[True, False]]
    assert batch["context_target_multi_head_crops"][0, 0].tolist() == [True, False]


def test_partial_matching_loss_balances_rows_and_masks_padded_gradients():
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
    target = torch.tensor([[[[0.6, 0.8], [float("nan"), 0.0]]]], requires_grad=True)
    # Repeat one present row: its class must retain half the total weight.
    rows = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 2]])
    mask = torch.tensor([[True, False]]).expand(3, 2)
    loss = partial_matching_loss(query, target, rows, mask, 0.2, 0.1)
    per_class = torch.nn.functional.softplus(torch.tensor([-4.0, 6.0]))
    torch.testing.assert_close(loss, per_class.mean())
    loss.backward()
    assert query.grad[0, 0, 1] < 0 and query.grad[0, 1, 0] > 0
    assert torch.isfinite(target.grad).all() and not target.grad[0, 0, 1].any()
    for ix, expected in [(0, per_class[0]), (2, per_class[1])]:
        single = partial_matching_loss(
            query, target, rows[ix : ix + 1], mask[ix : ix + 1], 0.2, 0.1
        )
        torch.testing.assert_close(single, expected)
    empty = partial_matching_loss(query, target, rows[:0], mask[:0], 0.2, 0.1)
    assert empty.item() == 0 and empty.requires_grad
    empty.backward()


def test_partial_matching_training_and_warmup_snapshots(relational_partial_run):
    cfg, _, _, _ = relational_partial_run
    cfg["train"].update(epochs=3, context_warmup_epochs=1)
    cfg["train"]["identity_sampling"]["max_crops"] = 0
    cfg["evaluation"]["enabled"] = False
    cfg["loss"] = {**_only_loss("partial_matching"), "context_weight": 1.0}
    cfg["retrieval"]["coarse_beta"] = 0
    directory = training.train(cfg).parent
    history = [
        json.loads(line)
        for line in (directory / "history.jsonl").read_text().splitlines()
    ]
    assert [r["phase"] for r in history] == ["warmup", "joint", "joint"]
    for row in history:
        assert row["train_partial_matching"] > 0
        assert row["train_partial_matching_present_rows"] == 1
        assert row["train_partial_matching_absent_rows"] == 1
    for epoch in (1, 2):
        saved = torch.load(directory / f"epoch_{epoch:03d}.pt", weights_only=True)
        assert saved["epoch"] == epoch and saved["binding_shared"] == (epoch == 1)
        assert "training_state" not in saved
    assert not (directory / "epoch_003.pt").exists()


@pytest.mark.parametrize(
    ("warmup", "every_epochs", "evaluated_epochs"),
    [(0, 1, [1, 2, 3]), (1, 1, [1, 2, 3]), (2, 2, [2, 3])],
)
def test_training_warmup_and_validation_selected_checkpoint(
    tiny_training_run, monkeypatch, warmup, every_epochs, evaluated_epochs
):
    cfg, cache, wandb_run, _ = tiny_training_run
    cfg["train"].update(epochs=3, context_warmup_epochs=warmup)
    cfg["evaluation"]["every_epochs"] = every_epochs
    cfg["train"]["identity_sampling"]["max_crops"] = 0
    cfg["retrieval"]["context_weight"] = 0.23
    cfg["model"]["fine_matching"]["owner_mode"] = "crop_log_softmax"
    data = training.load_rcr_data()
    query = data.samples_by_id["train"]
    query["case_type"] = "DUAL"
    query["subjects"].append({"subject_id": 2, "identity_ids": ["p2"]})
    query["final_desc"] = (
        "Identify Subject 1 as the person standing and Subject 2 as the seated person"
    )
    query["final_change"] = "then retrieve images where Subject 1 is beside Subject 2"
    query["final_instruction"] = f"{query['final_desc']}; {query['final_change']}"
    for image_id in ("q", "a", "n"):
        data.gt_head_boxes_by_image[image_id].append(
            {"identity_id": "p2", "x": 1.2, "y": 0.1, "width": 0.2, "height": 0.2}
        )
    weights, native_tokens = [], []
    compute = training.compute_loss

    def observe(model, batch, *args, **settings):
        weights.append(settings)
        native_tokens.append("fafa_targets" in batch)
        assert batch["grounding_targets"].flatten().tolist() == [1.0, 0.0]
        assert model.fine_matching["owner_mode"] == "crop_log_softmax"
        return compute(model, batch, *args, **settings)

    monkeypatch.setattr(training, "compute_loss", observe)
    checkpoint = training.train(cfg)
    expected = [0.0 if epoch <= warmup else 1.0 for epoch in range(1, 4)]
    assert [row["context_weight"] for row in weights] == expected
    assert native_tokens == [bool(value) for value in expected]
    assert all(row["context_score_weight"] == 0.23 for row in weights)
    assert all(row["coverage_score_weight"] == 0.04 for row in weights)
    history = [
        json.loads(line)
        for line in (checkpoint.parent / "history.jsonl").read_text().splitlines()
    ]
    assert [row["phase"] for row in history] == [
        "warmup" if value == 0 else "joint" for value in expected
    ]
    assert all("train_context_fda_error" in row for row in history)
    assert all("train_fine_queries_dual" not in row for row in history[:warmup])
    for row in history[warmup:]:
        assert row["train_fine_queries_dual"] == 1
        assert row["train_fine_active_fraction_dual"] == 0.0
    evaluated = [row for row in history if "val_checkpoint_score" in row]
    assert [row["epoch"] for row in evaluated] == evaluated_epochs
    assert [
        row["epoch"] for row in wandb_run.logs if "val/checkpoint_score" in row
    ] == evaluated_epochs
    for epoch in evaluated_epochs:
        directory = checkpoint.parent / "evaluation" / f"epoch_{epoch:03d}"
        assert (directory / "val_metrics.json").is_file()
    for row in evaluated:
        assert not row["context_trained"] and row["val_context_weight"] == 0
        directory = checkpoint.parent / "evaluation" / f"epoch_{row['epoch']:03d}"
        summary = (directory / "summary.csv").read_text().splitlines()
        column = summary[0].split(",").index("context_weight")
        assert all(float(line.split(",")[column]) == 0 for line in summary[1:])
    eligible = [row for row in evaluated if row["epoch"] > warmup]
    best = max(eligible, key=lambda row: row["val_checkpoint_score"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    last = torch.load(
        checkpoint.parent / "last.pt", map_location="cpu", weights_only=True
    )
    assert checkpoint.name == "best.pt"
    assert saved["epoch"] == saved["best_epoch"] == best["epoch"]
    assert last["epoch"] == 3
    assert saved["config"]["retrieval"]["fine_score_mode"] == "linear"
    assert saved["config"]["retrieval"]["context_weight"] == 0.23
    assert not saved["context_trained"]
    selected = yaml.safe_load((checkpoint.parent / "selected.yaml").read_text())
    assert selected["retrieval"]["context_weight"] == 0
    for config in (saved["config"], last["config"], selected):
        assert config["model"]["fine_matching"]["owner_mode"] == "crop_log_softmax"
    assert saved["scene_cache_id"] == cache.scene_cache_id
    assert saved["detection_cache_id"] == cache.detection_cache_id
    assert saved["state_supervised_pairs"] > 0
    assert set(saved["text_encoder"]) == {"projection", "text_policy"}
    assert "optimizer" not in saved and "scaler" not in saved
    assert "training_state" not in saved
    assert last["training_state"]["progress"]["epoch"] == 3
    assert last["training_state"]["progress"]["phase"] == "epoch_end"
    cache_path = Path(cfg["cache"]["supervision_file"])
    supplemental = json.loads(cache_path.read_text())["supplemental_identities"]
    assert supplemental == {image: ["p1"] for image in ("q", "a", "n")}
    assert wandb_run.finished


@pytest.mark.parametrize(
    "component", ["grounding", "identity", "coarse", "context", "state"]
)
def test_each_objective_trains_its_intended_modules(objective_batch, component):
    model, batch = objective_batch
    total, parts = training.compute_loss(model, batch, (2, 2), **_only_loss(component))
    assert torch.isfinite(total)
    total.backward()
    if component == "grounding":
        assert _has_gradient(model.grounding.binding)
    elif component == "coarse":
        # With a single query person, normalized weighting can give zero gradient.
        assert model.grounding.binding.norm_out.weight.grad is not None
    else:
        assert all(p.grad is None for p in model.grounding.binding.parameters())
    if component == "context":
        assert _has_gradient(model.reasoning_binding)
    else:
        assert all(p.grad is None for p in model.reasoning_binding.parameters())
    assert _has_gradient(model.identity_head) == (component in ("identity", "coarse"))
    if component not in ("identity", "coarse"):
        assert all(p.grad is None for p in model.identity_head.parameters())
    assert _has_gradient(model.reasoner) == (component == "context")
    assert _has_gradient(model.composition) == (component == "context")
    assert _has_gradient(model.state_text_proj) == (component == "state")
    assert _has_gradient(model.state_image_proj) == (component == "state")
    assert model.binding_log_scale.grad is None
    assert not model.binding_log_scale.requires_grad
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
    if component == "context":
        assert parts["context_active_fraction"].item() == 1
        assert batch["target_persons"].grad[0, 2].count_nonzero() == 0
        assert batch["target_persons"].grad[0, :2].abs().sum() > 0
    if component == "state":
        assert batch["target_global"].grad[0, 2].count_nonzero() == 0
        assert batch["target_global"].grad[0, :2].abs().sum() > 0


def test_joint_objective_learns_on_a_fixed_supervised_batch(objective_batch):
    model, batch = objective_batch
    grounding_storage = {p.data_ptr() for p in model.grounding.binding.parameters()}
    assert grounding_storage.isdisjoint(
        p.data_ptr() for p in model.reasoning_binding.parameters()
    )
    settings = training.loss_settings({})
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3
    )
    losses = []
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        value, parts = training.compute_loss(model, batch, (2, 2), **settings)
        assert torch.isfinite(value)
        assert parts["context_active_fraction"].item() == 1
        losses.append(value.item())
        value.backward()
        assert all(
            p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
        )
        optimizer.step()
    assert losses[-1] < losses[0]
    assert model.binding_scale.item() == 1.0


def test_binding_split_copies_warmed_state_and_preserves_grounding_optimizer(
    objective_batch,
):
    _, batch = objective_batch
    model = training.RCRModel(
        dim=8, identity_dim=6, num_heads=2, dropout=0.1, shared_binding=True
    )
    binding = model.grounding.binding
    binding.register_buffer("warmup_updates", torch.tensor(3))
    text = TextEncoder(TextBackbone(), dim=8)
    optimizer = training.build_optimizer(
        model, text, {"lr": 1e-3, "text_lr": 1e-4, "weight_decay": 0.01}
    )
    assert model.reasoning_binding is binding
    loss, _ = compute_loss(model, batch, (2, 2), **_only_loss("grounding"))
    loss.backward()
    optimizer.step()
    warmed = deepcopy(binding.state_dict())
    original_parameters = list(binding.parameters())
    original_optimizer = deepcopy(
        {id(p): state for p, state in optimizer.state.items()}
    )
    rng = torch.get_rng_state().clone()
    model.eval()
    training.split_reasoning_binding(model, optimizer)

    assert model.grounding.binding is binding
    assert not model.binding_shared
    assert not model.reasoning_binding.training
    _equal(torch.get_rng_state(), rng)
    _equal(model.reasoning_binding.state_dict(), warmed)
    for source, cloned in zip(
        binding.parameters(), model.reasoning_binding.parameters(), strict=True
    ):
        assert source.data_ptr() != cloned.data_ptr()
        assert cloned.grad is None and cloned not in optimizer.state
    assert (
        binding.warmup_updates.data_ptr()
        != model.reasoning_binding.warmup_updates.data_ptr()
    )
    parameters = optimizer.param_groups[0]["params"]
    assert len(parameters) == len({id(p) for p in parameters})
    assert {id(p) for p in parameters} == {
        id(p) for p in model.parameters() if p.requires_grad
    }
    _equal({id(p): state for p, state in optimizer.state.items()}, original_optimizer)
    assert all(optimizer.state[p]["step"] == 1 for p in original_parameters)
    param_count = len(parameters)
    training.split_reasoning_binding(model, optimizer)
    assert len(parameters) == param_count
    _equal(model.reasoning_binding.state_dict(), warmed)

    optimizer.zero_grad(set_to_none=True)
    for p in model.reasoning_binding.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    _equal(binding.state_dict(), warmed)
    assert all(optimizer.state[p]["step"] == 1 for p in original_parameters)
    assert all(
        optimizer.state[p]["step"] == 1 for p in model.reasoning_binding.parameters()
    )


@pytest.mark.parametrize("warmup", [0, 1, 4])
def test_binding_splits_before_joint_mining_and_training(
    tiny_training_run, monkeypatch, warmup
):
    cfg, _, _, _ = tiny_training_run
    cfg["train"].update(epochs=warmup + 2, context_warmup_epochs=warmup)
    cfg["train"]["sampling"].update(
        warmup_epochs=warmup,
        refresh_every_epochs=1,
        identity_fraction=1.0,
        hard_fraction=0.0,
        semantic_hard_fraction=0.5,
    )
    cfg["evaluation"]["enabled"] = cfg["wandb"]["enabled"] = False
    build, compute, mine = (
        training.build_optimizer,
        training.compute_loss,
        training.mine_hard_negatives,
    )
    steps, mining = [], []
    optimizers, warmed_weights, warmed_optimizer = [], [], []

    def record_optimizer(model, text, options):
        assert model.binding_shared
        optimizer = build(model, text, options)
        optimizers.append(optimizer)
        warmed_weights.append(deepcopy(model.grounding.binding.state_dict()))

        def after_step(*_args):
            steps.append(model.binding_shared)
            if model.binding_shared:
                warmed_weights[0] = deepcopy(model.grounding.binding.state_dict())
                warmed_optimizer[:] = [
                    deepcopy({id(p): state for p, state in optimizer.state.items()})
                ]

        optimizer.register_step_post_hook(after_step)
        return optimizer

    def observe_mining(*args, **kwargs):
        model = args[4]
        assert not model.binding_shared
        if not mining:
            assert len(steps) == warmup
            _equal(model.grounding.binding.state_dict(), warmed_weights[0])
            _equal(model.reasoning_binding.state_dict(), warmed_weights[0])
            assert all(
                p not in optimizers[0].state
                for p in model.reasoning_binding.parameters()
            )
            _equal(
                {id(p): state for p, state in optimizers[0].state.items()},
                warmed_optimizer[0] if warmup else {},
            )
        mining.append(len(steps))
        return mine(*args, **kwargs)

    def observe_training(model, *args, **kwargs):
        assert model.binding_shared == (len(steps) < warmup)
        return compute(model, *args, **kwargs)

    monkeypatch.setattr(training, "build_optimizer", record_optimizer)
    monkeypatch.setattr(training, "mine_hard_negatives", observe_mining)
    monkeypatch.setattr(training, "compute_loss", observe_training)
    path = training.train(cfg)
    assert steps == [True] * warmup + [False, False]
    assert mining == [warmup, warmup + 1]
    assert torch.load(path, weights_only=True)["binding_shared"] is False


def test_zero_model_learning_rate_keeps_context_untrained(tiny_training_run):
    cfg, _, _, _ = tiny_training_run
    cfg["optimizer"]["lr"] = 0
    cfg["train"]["sampling"].update(identity_fraction=1.0, hard_fraction=0.0)
    cfg["model"]["fine_matching"].update(background_logit=-20, identity_threshold=-1)
    output = training.train(cfg).parent
    history = json.loads((output / "history.jsonl").read_text())
    assert history["train_context_active_fraction"] > 0
    assert not history["context_trained"] and history["val_context_weight"] == 0
    assert not history["state_trained"]
    assert load_config(output / "selected.yaml")["retrieval"]["coarse_beta"] == 0


def test_empty_reference_detections_allow_grounding_only_training(tiny_training_run):
    cfg, cache, _, _ = tiny_training_run
    cache.boxes, cache.mask, cache.persons = (
        value[:, :0] for value in (cache.boxes, cache.mask, cache.persons)
    )
    cfg["loss"] = _only_loss("grounding")
    cfg["retrieval"]["coarse_beta"] = 0
    cfg["evaluation"]["enabled"] = False
    path = training.train(cfg)
    row = json.loads((path.parent / "history.jsonl").read_text())
    assert row["train_loss"] == 0 and row["train_grounding"] == 0
    saved = torch.load(path.parent / "last.pt", weights_only=True)
    assert not saved["training_state"]["optimizer"]["state"]


@pytest.mark.parametrize("use_state_pairs", [True, False])
def test_state_shortlist_waits_for_supervised_optimizer_step(
    tiny_training_run, monkeypatch, use_state_pairs
):
    cfg, cache, _, _ = tiny_training_run
    cfg["train"].update(epochs=2, context_warmup_epochs=0)
    cfg["train"]["sampling"].update(identity_fraction=1.0, hard_fraction=0)
    if not use_state_pairs:
        data = training.load_rcr_data()
        _add_gallery_image(cache, data, "wrong", "train")
        data.gt_head_boxes_by_image["wrong"][0]["identity_id"] = "other"
        data.samples_by_id["train"]["positive_image_ids"] = ["a", "n"]

    class SkipFirst(_Scaler):
        def step(self, optimizer):
            if self.updates:
                super().step(optimizer)

    monkeypatch.setattr(torch.amp, "GradScaler", SkipFirst)
    path = training.train(cfg)
    history = [
        json.loads(line)
        for line in (path.parent / "history.jsonl").read_text().splitlines()
    ]
    assert [row["state_trained"] for row in history] == [False, use_state_pairs]
    saved = torch.load(path.parent / "last.pt", weights_only=True)
    assert saved["state_supervised_pairs"] == int(use_state_pairs)
    assert saved["validation"]["coarse_beta"] == (
        cfg["retrieval"]["coarse_beta"] if use_state_pairs else 0.0
    )
    selected = load_config(path.parent / "selected.yaml")
    assert selected["retrieval"]["coarse_beta"] == saved["validation"]["coarse_beta"]


def test_training_enables_identity_crop_mining_after_warmup(
    tiny_training_run, monkeypatch
):
    cfg, _, _, _ = tiny_training_run
    cfg["train"].update(epochs=2)
    cfg["retrieval"]["coarse_beta"] = 0  # This fixture has no same-ID state pair.
    cfg["train"]["sampling"].update(warmup_epochs=1, hard_fraction=0)
    cfg["train"]["identity_sampling"].update(max_crops=4, hard_negative_fraction=0.5)
    data = training.load_rcr_data(None)
    data.gt_head_boxes_by_image["n"][0]["identity_id"] = "p2"
    build, evaluate = training.build_batch, training._evaluate
    mining, backgrounds = [], []

    def observe_batch(*args, **kwargs):
        mining.append(kwargs["identity_sampling"] is not None)
        return build(*args, **kwargs)

    def observe_evaluate(*args, **kwargs):
        backgrounds.append(args[6].fine_matching["background_logit"])
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(training, "build_batch", observe_batch)
    monkeypatch.setattr(training, "_evaluate", observe_evaluate)
    checkpoint = training.train(cfg)
    assert mining == [False, True]
    assert backgrounds == [-3.5, -3.5]
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["config"]["model"]["fine_matching"]["background_logit"] == -3.5
    history = [
        json.loads(line)
        for line in (checkpoint.parent / "history.jsonl").read_text().splitlines()
    ]
    assert [row["train_identity_hard_crops"] for row in history] == [
        0,
        1,
    ]
    for row in history:
        assert row["train_identity_supplemental_crops"] <= 4
        assert row["train_identity_supplemental_crops"] == (
            row["train_identity_random_crops"] + row["train_identity_hard_crops"]
        )


@pytest.mark.parametrize("use_lora", [False, True])
def test_training_validation_matches_run_with_the_same_parameters(
    tiny_training_run, monkeypatch, use_lora
):
    cfg, cache, _, _ = tiny_training_run
    if use_lora:
        _enable_text_lora(cfg, monkeypatch)
    cfg["evaluation"]["candidate_ks"] = [1]
    checkpoint = training.train(cfg)
    data = training.load_rcr_data(None)
    monkeypatch.setattr(retrieve, "load_rcr_data", lambda *args: data)
    monkeypatch.setattr(retrieve, "GalleryCache", lambda *args, **kwargs: cache)
    monkeypatch.setattr(retrieve, "check_query_text_config", lambda *args: None)
    monkeypatch.setattr(retrieve, "check_cache_config", lambda *args: None)
    run = yaml.safe_load((checkpoint.parent / "selected.yaml").read_text())
    saved = torch.load(
        checkpoint.parent / "selected/val/rankings.pt", weights_only=True
    )
    ranking_output = retrieve.retrieve(run)
    for key in ("coarse_topm_scores", "context", "rankings"):
        torch.testing.assert_close(ranking_output[key], saved[key])
    result = evaluate_run(run, data=data)
    trained = json.loads(
        (checkpoint.parent / "evaluation/epoch_001/val_metrics.json").read_text()
    )
    assert f"candidate_recall_{cfg['retrieval']['top_m']}" in result["overall"]
    for key, value in result["overall"].items():
        assert trained["overall"][key] == pytest.approx(value, abs=1e-12), key


def test_training_is_independent_of_validation_frequency(
    tiny_training_run, tmp_path, monkeypatch
):
    cfg, _, _, _ = tiny_training_run
    _enable_text_lora(cfg, monkeypatch)
    cfg["train"].update(epochs=6, context_warmup_epochs=4)
    cfg["train"]["sampling"]["warmup_epochs"] = 6

    def train_with_validation(every):
        run_dir = tmp_path / f"val-every-{every}"
        cfg["output"]["dir"] = str(run_dir)
        cfg["evaluation"]["every_epochs"] = every
        training.train(cfg)
        last = torch.load(run_dir / "last.pt", weights_only=True)
        history = [
            json.loads(row)
            for row in (run_dir / "history.jsonl").read_text().splitlines()
        ]
        assert [row["epoch"] for row in history if "val_full_map" in row] == list(
            range(every, 7, every)
        )
        return last, history

    frequent, frequent_history = train_with_validation(2)
    sparse, sparse_history = train_with_validation(6)
    for key in ("model", "text_encoder"):
        _equal(frequent[key], sparse[key])
    _equal(
        frequent["training_state"]["optimizer"], sparse["training_state"]["optimizer"]
    )
    assert [row["train_loss"] for row in frequent_history] == [
        row["train_loss"] for row in sparse_history
    ]
    assert frequent_history[-1]["val_full_map"] == sparse_history[-1]["val_full_map"]


def test_training_selects_checkpoint_after_calibration_without_feedback(
    tiny_training_run, monkeypatch
):
    from rcr.evaluation.report import load_run

    cfg, cache, wandb_run, _ = tiny_training_run
    cfg["train"].update(epochs=2)
    cfg["model"]["fine_matching"].update(
        selection_threshold=0.0001, identity_threshold=-1.0
    )
    cfg["retrieval"]["top_m"] = 3
    data = training.load_rcr_data(None)
    _add_gallery_image(cache, data, "vx", "val")
    retrieve_rankings = training.retrieve_rankings
    calls = []

    def controlled(*args, **kwargs):
        calls.append(kwargs["fine_coarse_weight"])
        assert kwargs["context_trained"]
        source = retrieve_rankings(*args, **kwargs)
        context = [5.6, 6.2, 1.6] if len(calls) == 1 else [6.2, 5.6, 1.6]
        return _fusion_example(source, context)

    monkeypatch.setattr(training, "retrieve_rankings", controlled)
    checkpoint = training.train(cfg)
    best = torch.load(checkpoint, weights_only=True)
    last = torch.load(checkpoint.parent / "last.pt", weights_only=True)
    selected = yaml.safe_load((checkpoint.parent / "selected.yaml").read_text())
    history = [
        json.loads(line)
        for line in (checkpoint.parent / "history.jsonl").read_text().splitlines()
    ]
    assert calls == [0.15, 0.15]
    assert [row["val_calibration_reference_score"] for row in history] == [0.5, 1.0]
    assert [row["val_checkpoint_score"] for row in history] == [1.0, 1.0]
    assert [row["val_fine_coarse_weight"] for row in history] == [0.25, 0.15]
    assert best["epoch"] == best["best_epoch"] == 1
    assert last["epoch"] == 2 and last["best_epoch"] == 1
    assert not best["binding_shared"] and not last["binding_shared"]
    assert best["validation"]["fine_coarse_weight"] == 0.25
    assert last["validation"]["fine_coarse_weight"] == 0.15
    assert best["best_fine_coarse_weight"] == last["best_fine_coarse_weight"] == 0.25
    assert best["config"]["retrieval"] == cfg["retrieval"]
    assert selected["retrieval"]["fine_coarse_weight"] == 0.25
    assert selected["selected_retrieval"]["fine_coarse_weight"] == 0.25
    assert selected["selected_checkpoint_sha256"] == sha256_file(checkpoint)
    assert wandb_run.summary["best_fine_coarse_weight"] == 0.25
    assert wandb_run.summary["best_val_checkpoint_score"] == 1.0
    for epoch in (1, 2):
        directory = checkpoint.parent / "evaluation" / f"epoch_{epoch:03d}"
        assert (directory / "summary.csv").is_file()
        assert (directory / "selection.json").is_file()
    reported = load_run("proposed", checkpoint.parent / "selected/val", "val")
    assert reported["metrics"]["overall"]["full_map"] == 1.0
    metadata = json.loads((checkpoint.parent / "selected/val/run.json").read_text())
    assert metadata["checkpoint_epoch"] == metadata["selection"]["epoch"] == 1
    assert metadata["fine_coarse_weight"] == 0.25


@pytest.mark.parametrize("weights", [[], [0.1, 0.1], [-0.1], [float("nan")], [True]])
@pytest.mark.parametrize(
    "key", ["coverage_weights", "context_weights", "fine_coarse_weights"]
)
def test_training_rejects_invalid_calibration_before_reading_data(
    tiny_training_run, monkeypatch, weights, key
):
    cfg, _, _, _ = tiny_training_run
    cfg["evaluation"]["calibration"][key] = weights
    monkeypatch.setattr(
        training, "load_rcr_data", lambda *args: pytest.fail("read training data")
    )
    with pytest.raises(ValueError, match=key):
        training.train(cfg)


# Sampling, mining and fine-score supervision.


def _partial_index(subjects, images, *, excluded=(), positives=("p",)):
    sample = _sample("train", "q", positives[0])
    sample["positive_image_ids"] = list(positives)
    sample["case_type"] = "GROUP" if len(subjects) == 1 else "RELATIONAL"
    sample["subjects"] = [
        {"subject_id": i + 1, "identity_ids": list(ids)}
        for i, ids in enumerate(subjects)
    ]
    sample["final_desc"] = "Identify " + " and ".join(
        f"Subject {i + 1} as the people" for i in range(len(subjects))
    )
    sample["final_change"] = "retrieve images where " + " and ".join(
        f"Subject {i + 1} is standing" for i in range(len(subjects))
    )
    data = SimpleNamespace(
        gt_head_boxes_by_image={
            image: [{"identity_id": identity} for identity in ids]
            for image, ids in images.items()
        }
    )
    identity, partial = annotation_candidate_pools(data, [sample], list(images))
    index = CandidateIndex(
        [sample], list(images), identity, {"train": excluded}, partial_pools=partial
    )
    return sample, index, identity["train"]


def test_partial_pools_distinguish_group_members_subjects_and_extra_people():
    sample, index, identity = _partial_index(
        [("A", "B", "A"), ("C",)],
        {
            "q": "ABC",
            "p": "ABC",
            "unused_positive": "ABCD",
            "extra_person": "AABCD",
            "missing_member": "AC",
            "missing_subject": "AB",
            "only_c": "C",
            "no_overlap": "D",
            "disputed": "BC",
        },
        positives=("p", "unused_positive"),
        excluded=("disputed",),
    )
    assert set(identity) == {"p", "unused_positive", "extra_person"}
    assert index.rows["train"][2] == ["extra_person"]
    partial = index.partial["train"]
    assert set(partial) == {"missing_member", "missing_subject", "only_c"}
    assert partial["missing_member"].missing_ids == {"B"}
    assert partial["missing_member"].missing_subjects == set()
    assert partial["missing_subject"].missing_ids == {"C"}
    assert partial["missing_subject"].missing_subjects == {1}
    assert partial["only_c"].missing_ids == {"A", "B"}
    assert partial["only_c"].missing_subjects == {0}
    assert partial["missing_member"].overlap == partial["missing_subject"].overlap == 2
    sampled = sample_candidates(
        [sample],
        5,
        torch.Generator().manual_seed(4),
        index=index,
        positives_per_query=1,
        partial_id_quota=6,
    )
    row = set(sampled.images[0])
    assert len(row & {"p", "unused_positive"}) == 1
    assert row - {"p", "unused_positive"} == {
        "extra_person",
        "missing_member",
        "missing_subject",
        "only_c",
    }
    assert sampled.partial_id_count == 3
    assert sampled.hard_identity_ids == [set()]


def test_mined_partial_ids_count_once_before_top_up_and_keep_provenance(monkeypatch):
    images = {"q": "ABC", "p": "ABC"}
    images.update({f"s{i}": "ABCD" for i in range(20)})
    images.update({f"pa{i}": "AC" for i in range(8)})
    images.update({f"pb{i}": "AB" for i in range(8)})
    images.update({f"pc{i}": "BC" for i in range(8)})
    images.update({f"multi{i}": "C" for i in range(4)})
    images.update({f"r{i}": "D" for i in range(80)})
    sample, index, _ = _partial_index([("A", "B"), ("C",)], images)
    before_random = []
    random_negatives = sampling._random_negatives

    def observe(gallery, forbidden, count, generator):
        partial = index.partial["train"]
        chosen = [partial[i] for i in forbidden if i in partial]
        before_random.append((chosen, count))
        return random_negatives(gallery, forbidden, count, generator)

    monkeypatch.setattr(sampling, "_random_negatives", observe)
    sampled = sample_candidates(
        [sample],
        32,
        torch.Generator().manual_seed(8),
        index=index,
        identity_fraction=0.45,
        hard_fraction=0.1,
        identity_rejection=True,
        partial_id_quota=6,
        rejection_mining_context_weight=0.005,
        hard_pools={
            "train": {
                "rejection_context": ["pa0"],
                "identity": ["pa0", "pa1", "r0"],
            }
        },
    )
    assert sampled.hard_identity_ids == [{"pa0", "pa1", "r0"}]
    assert sampled.identity_hard_count == 3 and sampled.rejection_context_count == 1
    chosen, remaining = before_random[0]
    assert len(chosen) == 6 and remaining == 11  # Two mined, four added.
    assert sum(len(info.missing_ids) == 1 for info in chosen) >= 4
    assert any(info.missing_subjects for info in chosen)
    assert any(not info.missing_subjects for info in chosen)
    assert any(info.missing_ids == {"A"} for info in chosen)
    row = sampled.images[0]
    assert len(row) == len(set(row)) == 32
    assert sampled.partial_id_count == sum(i in index.partial["train"] for i in row)


@pytest.mark.parametrize("size", [0, 2, 20])
def test_one_subject_group_partial_sampling_handles_small_pools(size, monkeypatch):
    images = {"q": "AB", "p": "AB", **{f"r{i}": "D" for i in range(40)}}
    images.update({f"part{i}": "A" if i % 2 else "B" for i in range(size)})
    sample, index, _ = _partial_index([("A", "B")], images)
    random_negatives = sampling._random_negatives
    reserved = []

    def observe(gallery, forbidden, count, generator):
        reserved.append(len(set(index.partial["train"]) & forbidden))
        return random_negatives(gallery, forbidden, count, generator)

    monkeypatch.setattr(sampling, "_random_negatives", observe)
    sampled = sample_candidates(
        [sample],
        32,
        torch.Generator().manual_seed(2),
        index=index,
        identity_fraction=0,
        partial_id_quota=6,
    )
    assert reserved == [min(6, size)]
    assert len(sampled.images[0]) == len(set(sampled.images[0])) == 32
    assert sampled.hard_identity_ids == [set()]


def test_partial_slots_cover_multi_id_errors_and_balance_single_id_omissions():
    images = {"q": "ABCD", "p": "ABCD", "absent_subject": "AB"}
    images.update({f"member{i}": "ACD" for i in range(8)})
    sample, index, _ = _partial_index([("A", "B"), ("C", "D")], images)
    constrained = sampling._partial_negatives(
        sample, index.partial["train"], [], 1, 6, torch.Generator().manual_seed(1)
    )
    assert len(index.partial["train"][constrained[0]].missing_ids) == 1
    selected = sampling._partial_negatives(
        sample, index.partial["train"], [], 6, 6, torch.Generator().manual_seed(1)
    )
    assert len(selected) == 6 and "absent_subject" in selected
    assert sum(len(index.partial["train"][i].missing_ids) == 1 for i in selected) == 5

    images = {"q": "AB", "p": "AB"}
    images.update({f"a{i}": "A" for i in range(8)})
    images.update({f"b{i}": "B" for i in range(8)})
    sample, index, _ = _partial_index([("A",), ("B",)], images)
    selected = sampling._partial_negatives(
        sample,
        index.partial["train"],
        ["a0", "a1"],
        2,
        6,
        torch.Generator().manual_seed(2),
    )
    assert selected[0].startswith("b")
    assert selected[1].startswith("b")  # B is already missing twice.
    assert any(0 in index.partial["train"][i].missing_subjects for i in selected)
    assert len(selected) == len(set(selected)) == 2


def test_partial_diversity_weights_overlap_groups_instead_of_pool_sizes(monkeypatch):
    images = {"q": "ABCD", "p": "ABCD"}
    images.update({f"single{i}": "ABC" for i in range(4)})
    images.update({f"low{i}": "A" for i in range(10)})
    images.update({f"high{i}": "AB" for i in range(2)})
    sample, index, _ = _partial_index([("A", "B", "C", "D")], images)
    weights = []
    multinomial = torch.multinomial

    def observe(values, *args, **kwargs):
        weights.append(values.clone())
        return multinomial(values, *args, **kwargs)

    monkeypatch.setattr(torch, "multinomial", observe)
    selected = sampling._partial_negatives(
        sample,
        index.partial["train"],
        [f"single{i}" for i in range(4)],
        2,
        6,
        torch.Generator().manual_seed(2),
    )
    assert len(selected) == len(set(selected)) == 2
    torch.testing.assert_close(weights[0], torch.tensor([0.5, 1.0]))


@pytest.mark.parametrize(
    "key,value",
    [
        ("semantic_context_quota", -1),
        ("semantic_context_quota", True),
        ("semantic_top_quota", -1),
        ("semantic_top_quota", True),
        ("partial_id_quota", -1),
        ("partial_id_quota", 1.5),
        ("partial_id_quota", True),
        ("partial_id_quota", "6"),
        ("rejection_mining_context_weight", -0.1),
        ("rejection_mining_context_weight", float("nan")),
        ("rejection_mining_context_weight", float("inf")),
        ("rejection_mining_context_weight", True),
    ],
)
def test_new_sampling_settings_reject_invalid_values(key, value):
    with pytest.raises(ValueError, match=key):
        sampling_settings({key: value})


def test_new_sampling_settings_preserve_old_config_defaults():
    defaults = sampling_settings({})
    assert defaults["semantic_top_quota"] == 0
    assert defaults["semantic_context_quota"] == 0
    assert defaults["partial_id_quota"] == 0
    assert defaults["rejection_mining_context_weight"] == 0.0
    assert sampling_settings({"partial_id_quota": 6})["partial_id_quota"] == 6
    assert (
        sampling_settings({"rejection_mining_context_weight": 0.005})[
            "rejection_mining_context_weight"
        ]
        == 0.005
    )


@pytest.mark.parametrize("explicit_zero", [False, True])
def test_zero_sampling_features_preserve_baseline_candidates_and_rng(explicit_zero):
    sample = _sample("train", "q", "p0")
    sample["positive_image_ids"] = ["p0", "p1"]
    semantic = [f"s{i}" for i in range(8)]
    wrong = [f"w{i}" for i in range(16)]
    index = CandidateIndex(
        [sample],
        ["q", "p0", "p1", *semantic, *wrong],
        {"train": ["p0", "p1", *semantic]},
        partial_pools={
            "train": {
                "w0": sampling.PartialIdentity(frozenset({"A"}), frozenset({0}), 1)
            }
        },
    )
    generator = torch.Generator().manual_seed(37)
    result = sample_candidates(
        [sample],
        8,
        generator,
        index=index,
        identity_fraction=0.5,
        hard_fraction=1 / 3,
        semantic_hard_fraction=0.5,
        identity_rejection=True,
        hard_pools={
            "train": {
                "semantic": semantic,
                "identity": wrong,
                "rejection_context": ["w15"],
            }
        },
        **(
            {"partial_id_quota": 0, "rejection_mining_context_weight": 0.0}
            if explicit_zero
            else {}
        ),
    )
    # Captured from main at 60b497b, including the next RNG draws.
    assert result.images == [["p1", "w1", "w0", "s0", "s2", "s3", "p0", "w3"]]
    assert result.hard_identity_ids == [{"w1", "w3"}]
    assert result.semantic_hard_count == result.identity_hard_count == 2
    assert result.rejection_context_count == 0
    assert torch.randint(1000000, (5,), generator=generator).tolist() == [
        598371,
        734402,
        999155,
        149980,
        588835,
    ]


def test_candidate_quotas_keep_provenance_after_shuffle_and_exclusions():
    sample = _sample("train", "q", "p0")
    sample["positive_image_ids"] = positives = [f"p{i}" for i in range(3)]
    semantic = [f"s{i}" for i in range(30)]
    wrong = [f"w{i}" for i in range(30)]
    index = CandidateIndex(
        [sample],
        ["q", *positives, *semantic, *wrong, "disputed"],
        {"train": [*positives, *semantic]},
        {"train": {"disputed"}},
    )
    pools = {
        "train": {
            "semantic": ["w29", *semantic],
            "identity": ["p0", "s0", "disputed", *wrong],
        }
    }
    options = dict(
        index=index,
        positives_per_query=2,
        identity_fraction=0.5,
        hard_fraction=0.1,
        semantic_hard_fraction=0.3,
        identity_rejection=True,
        hard_pools=pools,
    )
    first = sample_candidates([sample], 32, torch.Generator().manual_seed(3), **options)
    second = sample_candidates(
        [sample], 32, torch.Generator().manual_seed(3), **options
    )
    assert first == second
    row = set(first.images[0])
    assert len(first.images[0]) == len(row) == 32
    assert len(row & set(positives)) == 2
    assert len(row & set(semantic)) >= 15
    assert first.semantic_hard_count == 5
    assert len(row & set(semantic[:10])) >= 5
    assert first.identity_hard_count == 3
    assert first.hard_identity_ids[0] <= row & set(wrong[:6])
    assert len(first.hard_identity_ids[0]) == 3
    assert not row & {"q", "disputed"}


def test_top_quota_keeps_first_eligible_and_samples_within_original_window():
    sample = _sample("train", "q", "p")
    same = [f"s{i}" for i in range(30)]
    index = CandidateIndex([sample], ["q", "p", *same], {"train": same})
    pools = {"train": {"semantic": ["q", "s0", "p", "s0", "missing", *same[1:]]}}
    selections = set()
    for seed in range(12):
        result = sample_candidates(
            [sample],
            8,
            torch.Generator().manual_seed(seed),
            index=index,
            hard_pools=pools,
            identity_fraction=1.0,
            semantic_hard_fraction=1.0,
            semantic_top_quota=2,
        )
        row = frozenset(result.images[0])
        assert len(row) == 8 and result.semantic_hard_count == 7
        assert {"p", "s0", "s1"} <= row <= {"p", *same[:14]}
        selections.add(row)
    assert len(selections) > 1


@pytest.mark.parametrize("top_quota", [0, 2, 6, 7, 9])
@pytest.mark.parametrize("available", [0, 1, 2])
def test_context_slots_replace_only_base_same_id_draws(available, top_quota):
    sample = _sample("train", "q", "p")
    same = [f"s{i}" for i in range(80)]
    wrong = [f"w{i}" for i in range(80)]
    index = CandidateIndex([sample], ["q", "p", *same, *wrong], {"train": same})
    pools = {"train": {"semantic": same, "identity": wrong}}
    options = dict(
        index=index,
        identity_fraction=0.45,
        semantic_hard_fraction=0.5,
        semantic_top_quota=top_quota,
        hard_fraction=0.1,
        hard_pools=pools,
        identity_rejection=True,
    )

    def draw(quota):
        return sample_candidates(
            [sample],
            32,
            torch.Generator().manual_seed(21),
            semantic_context_quota=quota,
            **options,
        )

    baseline = draw(0)
    old = set(baseline.images[0])
    additions = [i for i in reversed(same) if i not in old][:available]
    pools["train"]["semantic_context"] = additions + ["p", "w0", *additions]
    result = draw(2)
    new = set(result.images[0])
    expected_count = min(available, max(0, 7 - top_quota))
    assert len(new - old) == expected_count
    assert new - old == result.semantic_context_ids[0] <= set(additions)
    assert set(same[: min(7, top_quota)]) <= new
    assert len(new) == 32 and old - new <= set(same[:14])
    assert result.semantic_hard_count == baseline.semantic_hard_count == 7
    assert result.hard_identity_ids == baseline.hard_identity_ids
    assert not result.hard_identity_ids[0].intersection(additions)
    if not expected_count:
        assert result == baseline


@pytest.mark.parametrize("pair_mining", [False, True])
def test_training_logs_replaced_and_verified_context_negatives(
    tiny_training_run, pair_mining
):
    cfg, cache, _, _ = tiny_training_run
    data = training.load_rcr_data(None)
    for n in range(40):
        _add_gallery_image(cache, data, f"s{n}", "train")
    cfg["train"].update(epochs=2, candidates=8)
    cfg["train"]["sampling"].update(
        warmup_epochs=0,
        refresh_every_epochs=1,
        identity_fraction=0.75,
        hard_fraction=0.0,
        semantic_hard_fraction=0.8,
        semantic_context_quota=2,
        relational_pair_mining=pair_mining,
    )
    cfg["model"]["fine_matching"].update(
        selection_threshold=0.0001, background_logit=-20, identity_threshold=-1
    )
    directory = training.train(cfg).parent
    pool = json.loads((directory / "hard_negatives.json").read_text())["pools"]["train"]
    assert set(pool["semantic_context"]) == set(pool["semantic"])
    history = [
        json.loads(s) for s in (directory / "history.jsonl").read_text().splitlines()
    ]
    selected = sum(row["train_candidate_semantic_context"] for row in history)
    if pair_mining:
        # The repeated gallery features give tied margins for all verified negatives.
        # Existing verified draws already satisfy the quota, without replacement.
        assert selected == 0
        assert history[-1]["train_candidate_relational_pairs_used"] > 0
    else:
        assert selected > 0
    assert (
        sum(row["train_candidate_semantic_context_used"] for row in history) == selected
    )


def test_rejection_adds_wrong_id_gradient_without_changing_other_targets(
    objective_batch,
):
    model, batch = objective_batch
    batch["hard_identity_negative_mask"][0, 2] = True
    settings = _only_loss("context")
    semantic_only, semantic_parts = compute_loss(model, batch, (2, 2), **settings)
    semantic_grad = torch.autograd.grad(semantic_only, batch["target_persons"])[0]
    total, parts = compute_loss(
        model, batch, (2, 2), **{**settings, "context_rejection_weight": 0.2}
    )
    total.backward()
    torch.testing.assert_close(parts["context_semantic"], semantic_parts["context"])
    torch.testing.assert_close(
        total.detach(), semantic_only.detach() + 0.2 * parts["context_rejection"]
    )
    assert semantic_grad[0, 2].count_nonzero() == 0
    assert batch["target_persons"].grad[0, 2].abs().sum() > 0
    assert parts["context_rejection_active_fraction"] == 1
    assert all(p.grad is None for p in model.identity_head.parameters())
    assert batch["identity_positive_mask"].tolist() == [[True, True, False]]


def test_fine_mining_uses_common_union_filters_and_restores_modes(
    tiny_ranker, monkeypatch
):
    cache, model, text, samples, settings = tiny_ranker
    sample = samples[0]
    second = {**deepcopy(sample), "sample_id": "train2"}
    samples = [sample, second]
    cache.scenes[:, 0, 0] = torch.arange(6)
    scored = []
    native = cache.native_queries

    def public_queries(rows, width):
        for row in rows:
            assert "positive_image_ids" not in row and "case_type" not in row
            assert all(set(s) == {"subject_id"} for s in row["subjects"])
        return native(rows, width)

    def identities(cache, model, device, batch_size, image_indices, **kwargs):
        features = image_indices.float()[:, None, None].expand(-1, 1, 6)
        return [(features, torch.ones(len(image_indices), 1, dtype=torch.bool))], None

    def coarse(query, logits, gallery, *a, **kw):
        return (10 - gallery[:, 0, 0])[None].expand(len(query), -1)

    def fine(query, scene, *args, **kwargs):
        assert not model.training and not text.training and not torch.is_grad_enabled()
        assert kwargs["context_weight"] == 0
        ids = scene[:, 0, 0].long()
        scored.extend(ids.tolist())
        values = torch.tensor([9, 9, 0.1, 0.7, 0.8, 0.3])[ids]
        return {
            "context": context_sign
            * torch.tensor([0, 0, -3000, 5000, 20000, 1000])[ids],
            "coverage": (ids != 4).float(),
            **{f"binding_{mode}": values for mode in ranking.POOLING_MODES},
        }

    monkeypatch.setattr(cache, "native_queries", public_queries)
    monkeypatch.setattr(ranking, "_encode_gallery", identities)
    monkeypatch.setattr(ranking, "identity_scores_batched", coarse)
    monkeypatch.setattr(model, "score_target", fine)
    model.train()
    text.eval()
    options = dict(
        gallery_ids=cache.image_ids,
        pool_size=2,
        identity_image_ids={r["sample_id"]: {"q", "a", "n", "vq"} for r in samples},
        semantic_hard=True,
        identity_rejection=True,
    )
    results = []
    scored_sizes = []
    score_components = ranking.fine_score_components

    def observe_scores(binding, context, coverage, *args, **kwargs):
        scored_sizes.append(len(binding))
        result = score_components(binding, context, coverage, *args, **kwargs)
        torch.testing.assert_close(
            result["fine_scores"], binding + 0.04 * coverage, rtol=0, atol=0
        )
        assert result["context_contribution"].count_nonzero() == 0
        return result

    monkeypatch.setattr(ranking, "fine_score_components", observe_scores)
    for batch_size in (1, 4):
        context_sign = 1.0 if batch_size == 1 else -1.0
        results.append(
            ranking.mine_hard_negatives(
                samples,
                cache,
                Tokenizer(),
                text,
                model,
                torch.device("cpu"),
                retrieval={
                    **settings,
                    "coarse_beta": 0,
                    "fine_batch_size": batch_size,
                    "context_weight": 0.1 if batch_size == 1 else 10000.0,
                },
                query_batch_size=1 if batch_size == 1 else 2,
                **options,
            )
        )
    assert results[0] == results[1]
    assert scored_sizes == [4, 4, 4, 4]
    assert set(scored) == {2, 3, 4, 5}  # Self/Full positives were never fine-scored.
    for pools in results[0].values():
        assert pools["semantic"] == ["vq", "n"]
        assert pools["identity"] == ["vn"]  # High FDA with zero coverage is excluded.
    assert model.training and not text.training

    # Only the first query has a replaceable same-ID pool. With negative
    # context_sign, raw H reverses its base ranking on exactly those two images.
    mined = ranking.mine_hard_negatives(
        samples,
        cache,
        Tokenizer(),
        text,
        model,
        torch.device("cpu"),
        retrieval={**settings, "coarse_beta": 0},
        semantic_context_queries={"train"},
        **options,
    )
    assert mined["train"]["semantic_context"] == ["n", "vq"]
    assert mined["train"]["semantic"] == mined["train2"]["semantic"] == ["vq", "n"]
    assert "semantic_context" not in mined["train2"]

    scored.clear()
    empty = ranking.mine_hard_negatives(
        samples[:1],
        cache,
        Tokenizer(),
        text,
        model,
        torch.device("cpu"),
        retrieval={**settings, "coarse_beta": 0},
        excluded={"train": {"n", "vq", "va", "vn"}},
        **options,
    )
    assert empty["train"] == {"semantic": [], "identity": []}
    assert scored == []


@pytest.mark.parametrize("context_effect", [True, False])
def test_rejection_context_mining_reuses_evidence_and_ranks_only_wrong_ids(
    tiny_ranker, monkeypatch, context_effect
):
    cache, model, text, samples, settings = tiny_ranker
    sample = samples[0]
    sample["subjects"] = [
        {"subject_id": 1, "identity_ids": ["A", "B"]},
        {"subject_id": 2, "identity_ids": ["C"]},
    ]
    sample["final_desc"] = "Identify Subject 1 as the group and Subject 2 as the person"
    sample["final_change"] = "Subject 1 stands near Subject 2"
    data = SimpleNamespace(images_by_id={}, gt_head_boxes_by_image={})
    wrong = [f"w{i}" for i in range(15)]
    for image in wrong:
        _add_gallery_image(cache, data, image, "train")
    gallery = ["q", "a", "n", *wrong]
    data.gt_head_boxes_by_image.update(
        {
            "q": [{"identity_id": i} for i in "ABC"],
            "a": [{"identity_id": i} for i in "ABC"],
            "n": [{"identity_id": i} for i in "ABCD"],
            "w0": [{"identity_id": "D"}],  # Zero overlap is still wrong ID.
            "w1": [{"identity_id": i} for i in "AC"],
        }
    )
    identity, partial = annotation_candidate_pools(data, [sample], gallery)
    assert "w0" not in partial["train"] and "w1" in partial["train"]
    assert set(identity["train"]) == {"a", "n"}
    with torch.no_grad():
        model.binding_log_scale.copy_(torch.log(torch.expm1(torch.tensor(2.0))))
    binding = {
        "n": 100.0,
        "w0": -1.0,
        "w1": -1.1,
        "w2": 0.0,
        **{f"w{i}": 3.1 - i / 10 for i in range(3, 13)},
        "w13": -2.0,
        "w14": -3.0,
    }
    context = {"n": 1e6, "w0": 2000.0, "w1": 1800.0, "w2": 3000.0, "w14": 800.0}
    scored, fusions = [], []

    def identities(cache, model, device, batch_size, image_indices, **kwargs):
        features = image_indices.float()[:, None, None].expand(-1, 1, 6)
        return [(features, torch.ones(len(image_indices), 1, dtype=torch.bool))], None

    def coarse(query, logits, gallery, *args, **kwargs):
        return (10 - 0.01 * gallery[:, 0, 0])[None].expand(len(query), -1)

    def evidence(
        query,
        cache,
        model,
        device,
        indices,
        batch_size,
        pooling,
        context_weight,
        coverage_weight,
        *,
        compute_context,
        **kwargs,
    ):
        images = [cache.image_ids[i] for i in indices.tolist()]
        assert not model.training and not text.training and not torch.is_grad_enabled()
        assert compute_context == (context_weight > 0)
        if compute_context:
            assert set(images) <= set(wrong) and len(images) <= 64
            assert context_weight == 0.005
        scored.extend((image, compute_context) for image in images)
        return {
            "context": torch.tensor(
                [
                    context.get(i, 0.0) if compute_context and context_effect else 0.0
                    for i in images
                ]
            ),
            "coverage": torch.tensor([0.0 if i == "w2" else 1.0 for i in images]),
            **{
                f"binding_{mode}": torch.tensor([binding[i] for i in images])
                for mode in ranking.POOLING_MODES
            },
        }

    fuse = ranking.fuse_fine_coarse_scores

    def observe_fusion(fine, coarse, weight, *args):
        result = fuse(fine, coarse, weight, *args)
        # A separate population-z oracle includes even the zero-coverage image.
        expected = (fine - fine.mean()) / fine.std(unbiased=False).clamp_min(1e-6)
        expected += weight * (coarse - coarse.mean()) / coarse.std(unbiased=False)
        torch.testing.assert_close(result, expected)
        fusions.append((fine.clone(), coarse.clone(), result.clone()))
        return result

    monkeypatch.setattr(ranking, "_encode_gallery", identities)
    monkeypatch.setattr(ranking, "identity_scores_batched", coarse)
    monkeypatch.setattr(ranking, "_score_target_components", evidence)
    monkeypatch.setattr(ranking, "fuse_fine_coarse_scores", observe_fusion)
    options = dict(
        gallery_ids=gallery,
        retrieval={**settings, "coarse_beta": 0},
        pool_size=64,
        identity_image_ids={"train": set(identity["train"])},
        semantic_hard=True,
        identity_rejection=True,
    )
    model.train()
    text.train()
    mined = ranking.mine_hard_negatives(
        [sample],
        cache,
        Tokenizer(),
        text,
        model,
        torch.device("cpu"),
        rejection_mining_context_weight=0.005,
        **options,
    )["train"]
    assert model.training and text.training
    assert len(scored) == len(set(i for i, _ in scored)) == 16
    assert set(i for i, active in scored if active) == set(wrong)
    assert ("n", False) in scored  # Semantic scoring skips the reasoner.
    assert [len(row[0]) for row in fusions] == [16, 15, 15]
    torch.testing.assert_close(
        fusions[0][0],
        torch.tensor([2 * binding[i] + 0.04 * (i != "w2") for i in ["n", *wrong]]),
    )
    assert torch.equal(fusions[1][1], fusions[2][1])
    assert mined["semantic"] == ["n"]
    assert mined["rejection_context"] == (["w0", "w1"] if context_effect else [])
    assert not {"n", "w2", "w3", "w14"} & set(mined["rejection_context"])
    # w14 improves rank but remains below the top ten; zero C never ranks.
    covered = torch.tensor([i != "w2" for i in wrong])
    ranks = []
    for _, _, values in fusions[1:]:
        order = values.argsort(descending=True, stable=True)
        ranks.append([wrong[i] for i in order[covered[order]].tolist()])
    if context_effect:
        assert ranks[1].index("w14") < ranks[0].index("w14")
        assert ranks[1].index("w14") >= 10
    # Toggling H never changes either base pool, even with nonzero retrieval b.
    fusions.clear()
    base = ranking.mine_hard_negatives(
        [sample],
        cache,
        Tokenizer(),
        text,
        model,
        torch.device("cpu"),
        **options,
    )["train"]
    assert {k: mined[k] for k in ("semantic", "identity")} == base


@pytest.mark.parametrize(
    "context_pool,base_pool,expected_h,expected_hard",
    [
        (["w0", "w1"], [f"w{i}" for i in range(6)], 1, 3),
        ([], [f"w{i}" for i in range(6)], 0, 3),
        (["q", "same"], [f"w{i}" for i in range(6)], 0, 3),
        (["missing", "disputed"], [f"w{i}" for i in range(6)], 0, 3),
        (["w0", "w1"], [], 1, 1),
        ([], ["w0"], 0, 1),
    ],
)
def test_rejection_context_slot_falls_back_and_tags_only_mined_choices(
    context_pool, base_pool, expected_h, expected_hard
):
    sample = _sample("train", "q", "p")
    index = CandidateIndex(
        [sample],
        ["q", "p", "same", "disputed", *[f"w{i}" for i in range(30)]],
        {"train": ["p", "same"]},
        {"train": {"disputed"}},
    )
    sampled = sample_candidates(
        [sample],
        12,
        torch.Generator().manual_seed(5),
        index=index,
        identity_fraction=0.25,
        hard_fraction=0.3,
        identity_rejection=True,
        rejection_mining_context_weight=0.005,
        hard_pools={
            "train": {"identity": base_pool, "rejection_context": context_pool}
        },
    )
    assert sampled.rejection_context_count == expected_h
    assert sampled.identity_hard_count == expected_hard
    assert len(sampled.hard_identity_ids[0]) == expected_hard
    assert sampled.hard_identity_ids[0] <= set(sampled.images[0])
    assert len(sampled.images[0]) == len(set(sampled.images[0])) == 12
    assert not {"q", "disputed", "missing"} & set(sampled.images[0])


def test_partial_sampling_keeps_gt_masks_and_prefetch_mined_provenance(tiny_ranker):
    cache, _, text, _, _ = tiny_ranker
    sample, index, identity = _partial_index(
        [("A", "B"), ("C",)],
        {"q": "ABC", "a": "ABC", "n": "ABCD", "vq": "AC", "va": "AB", "vn": "D"},
        positives=("a",),
    )
    sampled = sample_candidates(
        [sample],
        5,
        torch.Generator().manual_seed(3),
        index=index,
        identity_fraction=0.25,
        hard_fraction=0.5,
        identity_rejection=True,
        partial_id_quota=6,
        rejection_mining_context_weight=0.005,
        hard_pools={"train": {"rejection_context": ["vn"], "identity": ["vq"]}},
    )
    assert sampled.hard_identity_ids == [{"vn", "vq"}]
    assert sampled.partial_id_count == 2
    options = dict(
        supervision=SimpleNamespace(
            load_ids=lambda ids, width=None, supplemental=False: [
                [None if supplemental and image == "n" else "A"] * (width or 1)
                for image in ids
            ]
        ),
        identity_image_ids=[set(identity)],
        hard_identity_image_ids=sampled.hard_identity_ids,
        fafa_pooling="subject_mean",
        defer_native_targets=True,
        defer_target_scenes=True,
        audit_context_members=True,
    )
    visual = prepare_visual_batch([sample], sampled.images, cache, **options)
    batch = build_batch(
        [sample],
        sampled.images,
        cache,
        Tokenizer(),
        text,
        "cpu",
        **options,
        prepared_visual=visual,
    )
    for col, image in enumerate(sampled.images[0]):
        assert bool(batch["positive_mask"][0, col]) == (image == "a")
        assert bool(batch["identity_positive_mask"][0, col]) == (image in {"a", "n"})
        assert bool(batch["hard_identity_negative_mask"][0, col]) == (
            image in {"vq", "vn"}
        )
        assert bool(batch["target_identity_mask"][0, col, 0]) == (image == "a")
        assert (batch["context_target_identity_labels"][0, col, 0] >= 0) == (
            image in {"a", "n"}
        )
        assert batch["context_target_multi_head_crops"][0, col, 0] == (image == "n")
    rejected = batch["context_layout"]["rejection_rows"].tolist()
    assert {sampled.images[0][i] for i in rejected} == {"a", "n", "vq", "vn"}


@pytest.mark.parametrize("context_rejection_mode", ["softplus", "hinge"])
@pytest.mark.parametrize("variant", ["both", "semantic", "rejection"])
def test_train_runs_mining_and_validation_after_warmup(
    tiny_training_run, monkeypatch, variant, context_rejection_mode
):
    cfg, cache, wandb, _ = tiny_training_run
    data = training.load_rcr_data(None)
    data.gt_head_boxes_by_image["n"][0]["identity_id"] = "p2"
    for name in ("s0", "s1", "s2"):
        cache.by_id[name] = len(cache.image_ids)
        cache.image_ids.append(name)
        cache.scenes = torch.cat((cache.scenes, cache.scenes[:1].clone() + 0.1))
        cache.persons = torch.cat((cache.persons, cache.persons[:1].clone()))
        cache.boxes = torch.cat((cache.boxes, cache.boxes[:1].clone()))
        cache.mask = torch.cat((cache.mask, cache.mask[:1].clone()))
        data.images_by_id[name] = {"path": f"train/{name}.jpg"}
        data.gt_head_boxes_by_image[name] = deepcopy(data.gt_head_boxes_by_image["q"])
    cfg["train"].update(epochs=3, context_warmup_epochs=1, candidates=4)
    cfg["train"]["sampling"].update(
        warmup_epochs=1,
        refresh_every_epochs=1,
        semantic_hard_fraction=0.5 if variant != "rejection" else 0,
        hard_fraction=0.34 if variant != "semantic" else 0,
    )
    cfg["model"]["fine_matching"].update(
        selection_threshold=0.0001, identity_threshold=-1
    )
    rejection_weight = 0.2 if variant != "semantic" else 0
    cfg["loss"].update(
        context_rejection_weight=rejection_weight,
        context_rejection_mode=context_rejection_mode,
    )
    mine, observed = training.mine_hard_negatives, []
    hinge_calls = []

    def observe_hinge(*args, **kwargs):
        value = rejection_hinge_loss(*args, **kwargs)
        hinge_calls.append(value.detach())
        return value

    def observe_mining(*args, **kwargs):
        assert set(kwargs["gallery_ids"]) == {"q", "a", "n", "s0", "s1", "s2"}
        result = mine(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(training, "mine_hard_negatives", observe_mining)
    monkeypatch.setattr(losses, "rejection_hinge_loss", observe_hinge)
    checkpoint = training.train(cfg)
    history = [
        json.loads(s)
        for s in (checkpoint.parent / "history.jsonl").read_text().splitlines()
    ]
    assert len(observed) == 2
    assert len(hinge_calls) == (
        2 if context_rejection_mode == "hinge" and rejection_weight else 0
    )
    assert all(
        pools["train"].get("identity", []) == (["n"] if rejection_weight else [])
        for pools in observed
    )
    assert [row["context_rejection_weight"] for row in history] == [
        0,
        rejection_weight,
        rejection_weight,
    ]
    semantic_count, identity_count = (
        int(variant != "rejection"),
        int(rejection_weight > 0),
    )
    assert [row["train_candidate_semantic_hard"] for row in history] == [
        0,
        semantic_count,
        semantic_count,
    ]
    assert [row["train_candidate_identity_hard"] for row in history] == [
        0,
        identity_count,
        identity_count,
    ]
    assert [row["train_context_rejection_active_fraction"] for row in history] == [
        0,
        identity_count,
        identity_count,
    ]
    for row in history[1:]:
        assert row["train_context"] == pytest.approx(
            row["train_context_semantic"]
            + rejection_weight * row["train_context_rejection"]
        )
        assert "val_checkpoint_score" in row
    mined = json.loads((checkpoint.parent / "hard_negatives.json").read_text())
    assert mined["epoch"] == 3 and mined["mining"] == "coarse_then_fine"
    assert mined["retrieval"]["context_weight"] == 0
    assert mined["retrieval"]["coverage_weight"] == cfg["retrieval"]["coverage_weight"]
    assert (
        mined["retrieval"]["fine_coarse_weight"]
        == cfg["retrieval"]["fine_coarse_weight"]
    )
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["config"]["method"] == "proposed"
    assert saved["config"]["loss"]["context_rejection_weight"] == rejection_weight
    assert saved["config"]["loss"]["context_rejection_mode"] == context_rejection_mode
    assert saved["config"]["retrieval"]["context_weight"] == 0.1
    assert wandb.finished


def _encode(model, batch):
    return model.encode_query(
        batch["query_scene"],
        batch["query_persons"],
        batch["query_boxes"],
        batch["selections"],
        batch["change"],
        batch["subject_pos"],
        (2, 2),
        selection_mask=batch.get("selection_mask"),
        change_mask=batch.get("change_mask"),
        query_person_mask=batch.get("query_person_mask"),
        subject_mask=batch.get("subject_mask"),
        subject_token_mask=batch.get("subject_token_mask"),
        subject_ids=batch.get("subject_ids"),
        fafa_query=batch["fafa_query"],
    )


@pytest.mark.parametrize(
    "delta,residual,temperature,expected",
    [
        (0.08, 0.03, 0.1, 0.0),
        (0.08, 0.11, 0.1, 0.30),
        (-0.08, -0.03, 0.1, 0.0),
        (-0.08, 0.03, 0.1, 0.30),
        (0.0, 0.03, 0.1, 0.30),
        (0.0, -0.03, 0.1, 0.0),
        (0.08, 0.11, 0.2, 0.15),
    ],
)
def test_rejection_hinge_values_and_detached_margin(
    delta, residual, temperature, expected
):
    base = torch.tensor([[delta, 0.0]], requires_grad=True)
    raw_context = torch.tensor([[0.0, residual / 0.1]], requires_grad=True)
    positive = torch.tensor([[True, False]])
    value = rejection_hinge_loss(
        base, 0.1 * raw_context, positive, torch.ones_like(positive), temperature
    )
    assert value.item() == pytest.approx(expected, abs=1e-7)
    value.backward()
    assert base.grad is None
    expected_grad = torch.tensor([[-0.1, 0.1]]) / temperature
    if expected == 0:
        expected_grad.zero_()
    torch.testing.assert_close(raw_context.grad, expected_grad)


def test_rejection_hinge_reduction_counts_zero_pairs_and_queries_and_masks_nonfinite():
    positive = torch.tensor(
        [[1, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=torch.bool
    )
    valid = torch.tensor(
        [[1, 1, 1, 1, 0], [1, 1, 0, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool
    )
    base = torch.zeros(3, 5).masked_fill(~valid, torch.nan).requires_grad_()
    context = torch.tensor(
        [
            [0.0, 0.2, 0.1, 0.3, torch.nan],
            [0.2, 0.1, torch.inf, torch.nan, -torch.inf],
            [10.0, 20.0, torch.nan, torch.inf, -torch.inf],
        ],
        requires_grad=True,
    )
    value = rejection_hinge_loss(base, context, positive, valid)
    # Query 0: (1 + 3 + 0 + 1) / 4; query 1: 0; query 2: no valid positive.
    assert value.item() == pytest.approx(0.625)
    value.backward()
    torch.testing.assert_close(
        context.grad,
        torch.tensor([[-2.5, -1.25, 1.25, 2.5, 0], [0.0] * 5, [0.0] * 5]),
    )
    assert base.grad is None


@pytest.mark.parametrize(
    "positive,valid",
    [
        ([True, False, False], [False, False, False]),
        ([True, True, True], [True, True, True]),
        ([False, False, False], [True, True, True]),
        ([True, False, False], [True, False, False]),
    ],
)
def test_rejection_hinge_empty_pairs_backward(positive, valid):
    valid = torch.tensor([valid])
    base = torch.zeros(1, 3).masked_fill(~valid, torch.inf).requires_grad_()
    context = torch.zeros(1, 3).masked_fill(~valid, torch.nan).requires_grad_()
    value = rejection_hinge_loss(base, context, torch.tensor([positive]), valid)
    assert value.item() == 0 and value.requires_grad
    value.backward()
    torch.testing.assert_close(context.grad, torch.zeros_like(context))
    assert base.grad is None


@pytest.mark.parametrize("mode", ["invalid", "HINGE", "", None, True, 1, []])
def test_loss_settings_reject_invalid_rejection_modes(mode):
    with pytest.raises(ValueError, match="loss.context_rejection_mode"):
        losses.loss_settings({"context_rejection_mode": mode})


def test_semantic_gradient_uses_detached_base_margin(objective_batch, monkeypatch):
    model, batch = objective_batch
    # Raw H prefers the positive. Its same-ID negative wins on binding and coverage.
    context = torch.tensor([[0.8, 0.3, 1.0]], requires_grad=True)
    binding = torch.tensor([[0.2, 0.5, 0.7]], requires_grad=True)
    coverage = torch.tensor([[0.5, 1.0, 0.0]], requires_grad=True)
    with torch.no_grad():
        model.binding_log_scale.fill_(math.log(math.expm1(2)))
    model.binding_log_scale.requires_grad_(True)
    monkeypatch.setattr(
        losses,
        "_context_scores",
        lambda *args, **kwargs: (context, coverage, binding, torch.full((1, 3, 1), -1)),
    )
    value, parts = compute_loss(
        model,
        batch,
        (2, 2),
        **{**_only_loss("context"), "context_temperature": 0.2},
        context_score_weight=0.1,
        coverage_score_weight=0.04,
    )
    gap = torch.tensor((2 * (0.5 - 0.2) + 0.04 * (1 - 0.5) + 0.1 * (0.3 - 0.8)) / 0.2)
    torch.testing.assert_close(
        parts["context_semantic"], torch.nn.functional.softplus(gap)
    )
    value.backward()
    torch.testing.assert_close(
        context.grad, gap.sigmoid() * torch.tensor([[-0.5, 0.5, 0.0]])
    )
    assert binding.grad is None and coverage.grad is None
    assert model.binding_log_scale.grad is None


def test_archived_swap_setting_is_only_accepted_when_disabled():
    archived = {"context_swap_weight": 0.0}
    assert losses.loss_settings(archived) == losses.loss_settings({})
    assert archived == {"context_swap_weight": 0.0}
    with pytest.raises(ValueError, match="context_swap_weight was removed"):
        losses.loss_settings({"context_swap_weight": 0.2})


def test_legacy_rejection_mode_matches_explicit_softplus(objective_batch):
    model, batch = objective_batch
    batch["hard_identity_negative_mask"][0, 2] = True
    legacy = {**_only_loss("context"), "context_rejection_weight": 0.5}
    legacy.pop("context_rejection_mode")
    resolved = losses.loss_settings(legacy)
    explicit = losses.loss_settings({**legacy, "context_rejection_mode": "softplus"})
    assert resolved == explicit and resolved["context_rejection_mode"] == "softplus"
    reference, reference_parts = compute_loss(model, batch, (2, 2), **explicit)
    reference_grad = torch.autograd.grad(reference, batch["target_persons"])[0]
    for settings in (legacy, resolved):
        value, parts = compute_loss(model, batch, (2, 2), **settings)
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
        for key in reference_parts:
            torch.testing.assert_close(parts[key], reference_parts[key], rtol=0, atol=0)
        gradient = torch.autograd.grad(value, batch["target_persons"])[0]
        torch.testing.assert_close(gradient, reference_grad, rtol=0, atol=0)


@pytest.mark.parametrize("weight,temperature", [(0.1, 0.1), (0.2, 0.15), (0.0, 0.1)])
@pytest.mark.parametrize("covered", ["both", "positive_only", "hard_only", "unmined"])
def test_context_hinge_reuses_scores_and_detaches_binding_and_coverage(
    objective_batch, monkeypatch, weight, temperature, covered
):
    model, batch = objective_batch
    batch["hard_identity_negative_mask"][0, 2] = covered != "unmined"
    with torch.no_grad():
        model.binding_log_scale.fill_(math.log(math.expm1(2)))
    model.binding_log_scale.requires_grad_(True)
    context = torch.tensor([[0.8, 9.0, 1.9]], requires_grad=True)
    binding = torch.tensor([[0.02, 9.0, 0.0]], requires_grad=True)
    coverage = torch.tensor(
        [
            [
                0.0 if covered == "hard_only" else 0.75,
                0.25,
                0.0 if covered == "positive_only" else 0.25,
            ]
        ],
        requires_grad=True,
    )
    calls = []

    def score(*args, **kwargs):
        calls.append(kwargs)
        return context, coverage, binding, torch.full((1, 3, 1), -1)

    monkeypatch.setattr(losses, "_context_scores", score)
    value, parts = compute_loss(
        model,
        batch,
        (2, 2),
        **{
            **_only_loss("context"),
            "context_rejection_mode": "hinge",
            "context_rejection_weight": 0.5,
            "context_temperature": temperature,
        },
        context_score_weight=weight,
        coverage_score_weight=0.07,
    )
    assert len(calls) == 1
    torch.testing.assert_close(
        calls[0]["eligible"],
        batch["identity_positive_mask"] | batch["hard_identity_negative_mask"],
    )
    semantic_gap = 2 * (9.0 - 0.02) + 0.07 * (0.25 - 0.75) + weight * (9.0 - 0.8)
    semantic = (
        torch.nn.functional.softplus(torch.tensor(semantic_gap / temperature))
        if covered != "hard_only"
        else torch.tensor(0.0)
    )
    # D(p)-D(n) = 2*0.02 + 0.07*(0.75-0.25) = 0.075.
    rejection = max(weight * (1.9 - 0.8) - 0.075, 0) / temperature
    if covered != "both":
        rejection = 0.0
    torch.testing.assert_close(parts["context_semantic"], semantic)
    assert parts["context_rejection"].item() == pytest.approx(
        rejection, rel=1e-6, abs=1e-7
    )
    torch.testing.assert_close(value, semantic + 0.5 * rejection)
    value.backward()
    assert binding.grad is None and coverage.grad is None
    assert model.binding_log_scale.grad is None
    assert bool(context.grad[0, 2] > 0) == (rejection > 0)
    assert torch.isfinite(context.grad).all()


@pytest.mark.parametrize("weight,temperature", [(0.1, 0.1), (0.2, 0.15), (0.0, 0.1)])
def test_context_loss_uses_scaled_context_and_full_score_for_rejection(
    objective_batch, weight, temperature
):
    model, batch = objective_batch
    batch["fafa_targets"][:, 0].neg_()
    batch["hard_identity_negative_mask"][0, 2] = True
    query = _encode(model, batch)
    raw_context, coverage, binding, _ = _context_scores(model, query, batch, (2, 2), 64)
    details = model.score_target(
        query.repeat_candidates(3),
        batch["target_scene"].flatten(0, 1),
        batch["target_persons"].flatten(0, 1),
        batch["target_boxes"].flatten(0, 1),
        (2, 2),
        batch["target_mask"].flatten(0, 1),
        fafa_targets=batch["fafa_targets"].flatten(0, 1),
        pooling=batch["fafa_pooling"],
        context_weight=weight,
        coverage_weight=0.07,
        return_details=True,
    )
    torch.testing.assert_close(
        raw_context.flatten(), details["context"], rtol=0, atol=0
    )
    full_score = model.binding_scale * binding + 0.07 * coverage + weight * raw_context
    torch.testing.assert_close(full_score.flatten(), details["score"], rtol=0, atol=0)
    settings = {
        **_only_loss("context"),
        "context_temperature": temperature,
        "context_rejection_weight": 0.5,
    }
    total, parts = training.compute_loss(
        model,
        batch,
        (2, 2),
        **settings,
        context_score_weight=weight,
        coverage_score_weight=0.07,
    )
    valid = batch["identity_positive_mask"] & (coverage > 0)
    semantic = retrieval_loss(full_score / temperature, batch["positive_mask"], valid)
    rejection_valid = (
        batch["positive_mask"] | batch["hard_identity_negative_mask"]
    ) & (coverage > 0)
    rejection = retrieval_loss(
        full_score / temperature, batch["positive_mask"], rejection_valid
    )
    torch.testing.assert_close(parts["context_semantic"], semantic)
    torch.testing.assert_close(parts["context_rejection"], rejection)
    torch.testing.assert_close(total, semantic + 0.5 * rejection)
    assert not binding.requires_grad
    assert parts["context_fda_error"].item() == 1


@pytest.mark.parametrize("covered_hard", [True, False])
def test_context_losses_receive_the_exact_semantic_and_rejection_logits(
    objective_batch, monkeypatch, covered_hard
):
    model, batch = objective_batch
    batch["hard_identity_negative_mask"][0, 2] = True
    context = torch.tensor([[0.8, 0.3, -0.4]], requires_grad=True)
    binding = torch.tensor([[0.7, 0.2, 0.1]])
    coverage = torch.full((1, 3), 0.5)
    if not covered_hard:
        coverage[0, 2] = 0
    assignments = torch.full((1, 3, 1), -1, dtype=torch.long)
    monkeypatch.setattr(
        losses,
        "_context_scores",
        lambda *args, **kwargs: (context, coverage, binding, assignments),
    )
    observed = []

    def read_loss(scores, positive, valid):
        observed.append((scores.detach().clone(), valid.detach().clone()))
        return retrieval_loss(scores, positive, valid)

    monkeypatch.setattr(losses, "retrieval_loss", read_loss)
    total, parts = compute_loss(
        model,
        batch,
        (2, 2),
        **{
            **_only_loss("context"),
            "context_temperature": 0.1,
            "context_rejection_weight": 0.5,
        },
        context_score_weight=0.1,
        coverage_score_weight=0.04,
    )
    assert len(observed) == 2
    torch.testing.assert_close(observed[0][0], observed[1][0])
    assert observed[1][0][0, 0].item() == pytest.approx(8.0)
    assert (observed[1][0][0, 0] * 0.1).item() == pytest.approx(0.80)
    assert observed[0][1].tolist() == [[True, True, False]]
    assert observed[1][1].tolist() == [[True, False, covered_hard]]
    semantic = torch.nn.functional.softplus(torch.tensor(2.5 - 8.0))
    rejection = (
        torch.nn.functional.softplus(torch.tensor(0.8 - 8.0))
        if covered_hard
        else torch.tensor(0.0)
    )
    torch.testing.assert_close(parts["context_semantic"], semantic)
    torch.testing.assert_close(parts["context_rejection"], rejection)
    torch.testing.assert_close(total, semantic + 0.5 * rejection)
    total.backward()
    assert context.grad is not None and context.grad.abs().sum() > 0
    assert bool(context.grad[0, 2] != 0) == covered_hard
    assert not binding.requires_grad and not coverage.requires_grad


@pytest.mark.parametrize("mode", ["softplus", "hinge"])
@pytest.mark.parametrize("corruption", ["incorrect_id", "unknown_id", "multi_head"])
def test_verified_members_filter_only_semantic_loss_and_log_pair_counts(
    objective_batch, monkeypatch, mode, corruption
):
    model, batch = objective_batch
    roles = torch.tensor([[[1, 1, 0, 0], [0, 0, 1, 0]]] * 2).bool()
    memberships = roles.clone()
    memberships[1, 0, 3] = True  # Bystander is selected, even when unmatched.
    query = SimpleNamespace(
        logits=memberships.float(),
        identity=torch.ones(2, 4, 8),
        membership=memberships.float(),
        subjects=torch.ones(2, 2, dtype=torch.bool),
    )
    monkeypatch.setattr(model, "encode_query", lambda *args, **kwargs: query)
    raw = torch.tensor([[0.4, 0.6, 0.2, 0.3, 1.0, 1.2]] * 2, requires_grad=True)
    # Each role has a match in every image, even the corrupt negative.
    assignment = torch.tensor(
        [
            [0, -1, 2, -1],
            [0, 1, 2, -1],
            [0, -1, 2, -1],
            [0, 1, 2, -1],
            [0, 1, 2, -1],
            [0, 1, 2, -1],
        ]
    ).expand(2, -1, -1)
    monkeypatch.setattr(
        losses,
        "_context_scores",
        lambda *args, **kwargs: (
            raw,
            torch.ones_like(raw),
            torch.zeros_like(raw),
            assignment,
        ),
    )
    multi_head = torch.zeros(2, 6, 4, dtype=torch.bool)
    multi_head[0, 4, 1] = corruption == "multi_head"
    target_labels = torch.tensor([[[0, 1, 2, 3]] * 5 + [[-1] * 4]] * 2)
    target_labels[0, 4, 1] = {"incorrect_id": 3, "unknown_id": -1, "multi_head": 1}[
        corruption
    ]
    batch.update(
        query_identity_labels=torch.tensor([[0, 1, 2, 3]] * 2),
        grounding_targets=roles,
        context_required_member_counts=torch.tensor([[2, 1]] * 2),
        context_target_identity_labels=target_labels,
        context_query_multi_head_crops=torch.zeros(2, 4, dtype=torch.bool),
        context_target_multi_head_crops=multi_head,
        positive_mask=torch.tensor([[True, True, False, False, False, False]] * 2),
        identity_positive_mask=torch.tensor(
            [[True, True, True, True, True, False]] * 2
        ),
        hard_identity_negative_mask=torch.tensor(
            [[False, False, False, False, False, True]] * 2
        ),
    )
    batch["semantic_context_mask"] = torch.tensor(
        [[False, False, True, True, True, False]] * 2
    )
    settings = {
        **_only_loss("context"),
        "context_rejection_weight": 0.5,
        "context_rejection_mode": mode,
    }
    baseline, before = compute_loss(model, batch, (2, 2), **settings)
    filtered, after = compute_loss(
        model, batch, (2, 2), **{**settings, "context_verify_members": True}
    )
    expected = torch.nn.functional.softplus(raw[0, 2:4] - raw[0, :2]).mean()
    torch.testing.assert_close(after["context_semantic"], expected)
    assert before["context_active_fraction"] == 1
    assert after["context_active_fraction"] == 0.5
    torch.testing.assert_close(before["context_rejection"], after["context_rejection"])
    baseline_grad = torch.autograd.grad(baseline, raw)[0]
    filtered_grad = torch.autograd.grad(filtered, raw)[0]
    torch.testing.assert_close(baseline_grad[:, 5], filtered_grad[:, 5])
    assert (filtered_grad[:, 5] > 0).all()
    assert (filtered_grad[:, 4] == 0).all()

    assert before["semantic_context_used"].item() == 6
    assert after["semantic_context_used"].item() == 2
    original_fields = [
        index
        for index, name in enumerate(losses.FINE_COUNT_FIELDS)
        if not name.startswith("fine_effective_")
    ]
    torch.testing.assert_close(
        before["fine_pair_counts"][:, original_fields],
        after["fine_pair_counts"][:, original_fields],
    )
    totals = {}
    training._record_fine_counts(
        totals,
        [{"case_type": "DUAL"}, {"case_type": "RELATIONAL"}],
        after["fine_pair_counts"],
    )
    reported = training._fine_epoch_metrics(totals)
    assert reported["fine_active_fraction"] == 0.5
    assert reported["fine_active_fraction_dual"] == 1.0
    assert reported["fine_active_fraction_relational"] == 0.0
    assert reported["fine_unfiltered_pairs_dual"] == 6
    assert reported["fine_matched_pairs_dual"] == 4
    assert reported["fine_owner_pairs_relational"] == 0
    assert reported["fine_full_pairs_dual"] == reported["fine_partial_pairs_dual"] == 1
    assert reported["fine_multi_head_query_crops_dual"] == 0
    assert reported["fine_multi_head_target_matches_dual"] == (
        corruption == "multi_head"
    )


def _recovery_annotations():
    roles = torch.tensor([[[True, True, False], [False, False, True]]])
    query = SimpleNamespace(
        membership=roles.flip(1).float(), subjects=torch.ones(1, 2, dtype=torch.bool)
    )
    batch = {
        "query_identity_labels": torch.tensor([[10, 20, 30]]),
        "query_person_mask": torch.ones(1, 3, dtype=torch.bool),
        "grounding_targets": roles,
        "context_required_member_counts": torch.tensor([[2, 1]]),
        "context_query_multi_head_crops": torch.zeros(1, 3, dtype=torch.bool),
        "context_target_identity_labels": torch.tensor([[[30, 10, 20]] * 2]),
        "context_target_multi_head_crops": torch.zeros(1, 2, 3, dtype=torch.bool),
        "target_mask": torch.ones(1, 2, 3, dtype=torch.bool),
    }
    return query, batch


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        "query_unknown",
        "query_duplicate",
        "query_multi_head",
        "query_overlap",
        "query_padded",
        "group_incomplete",
        "target_duplicate",
        "target_multi_head",
        "target_unknown",
        "target_padded",
    ],
)
def test_context_recovery_requires_unique_complete_group_correspondences(invalid):
    query, batch = _recovery_annotations()
    if invalid == "query_unknown":
        batch["query_identity_labels"][0, 1] = -1
    elif invalid == "query_duplicate":
        batch["query_identity_labels"][0, 1] = 10
    elif invalid == "query_multi_head":
        batch["context_query_multi_head_crops"][0, 1] = True
    elif invalid == "query_overlap":
        batch["grounding_targets"][0, 1, 1] = True
    elif invalid == "query_padded":
        batch["query_person_mask"][0, 1] = False
    elif invalid == "group_incomplete":
        batch["context_required_member_counts"][0, 0] = 3
    elif invalid == "target_duplicate":
        batch["context_target_identity_labels"][0, 0, 2] = 10
    elif invalid == "target_multi_head":
        batch["context_target_multi_head_crops"][0, 0, 1] = True
    elif invalid == "target_unknown":
        batch["context_target_identity_labels"][0, 0, 1] = -1
    elif invalid == "target_padded":
        batch["target_mask"][0, 0, 1] = False
    membership, indices, complete = losses._recovered_context_members(query, batch)
    if invalid is None:
        torch.testing.assert_close(membership.bool(), batch["grounding_targets"])
        assert complete.tolist() == [[True, True]]
        assert indices.tolist() == [[[1, 2, 0], [1, 2, 0]]]
    elif invalid.startswith("target"):
        assert complete.tolist() == [[False, True]]
        assert indices.tolist() == [[[-1, -1, -1], [1, 2, 0]]]
    else:
        assert not complete.any() and not membership.any()
        assert (indices == -1).all()


def test_context_routes_average_pairs_within_queries_without_cross_route_scores():
    predicted = torch.tensor([[1.0, 2.0, 9.0], [4.0, 2.0, 3.0]], requires_grad=True)
    recovered = torch.tensor([[3.0, 99.0, 1.0], [0.0, 2.0, 3.0]], requires_grad=True)
    pairs = torch.zeros(2, 3, 3, dtype=torch.bool)
    pairs[0, 0, 1] = True
    pairs[1, 0, 1:] = True
    recovered_pairs = torch.zeros_like(pairs)
    recovered_pairs[0, 0, 2] = True
    value = losses._routed_retrieval_loss(predicted, pairs, recovered, recovered_pairs)
    expected = (
        torch.nn.functional.softplus(torch.tensor([1.0, -2.0])).mean()
        + torch.nn.functional.softplus(torch.tensor([-2.0, -1.0])).mean()
    ) / 2
    torch.testing.assert_close(value, expected)
    value.backward()
    assert predicted.grad[0, 2] == 0
    assert recovered.grad[0, 1] == 0 and not recovered.grad[1].any()
    with pytest.raises(ValueError, match="disjoint"):
        losses._routed_retrieval_loss(predicted, pairs, recovered, pairs)


def test_context_recovery_handles_empty_detections_and_rejects_missing_safety_labels():
    query, batch = _recovery_annotations()
    for name in (
        "context_target_identity_labels",
        "context_target_multi_head_crops",
        "target_mask",
    ):
        batch[name] = batch[name][..., :0]
    _, indices, complete = losses._recovered_context_members(query, batch)
    assert not complete.any() and (indices == -1).all()
    del batch["context_query_multi_head_crops"]
    with pytest.raises(ValueError, match="context_query_multi_head_crops"):
        losses._recovered_context_members(query, batch)


def _two_subject_context_batch(batch):
    batch = dict(batch)
    persons = torch.randn(1, 2, 8)
    boxes = torch.tensor([[[0.0, 0, 0.4, 1], [0.6, 0, 1, 1]]])
    batch.update(
        query_persons=persons,
        query_boxes=boxes,
        query_person_mask=torch.ones(1, 2, dtype=torch.bool),
        query_identity_labels=torch.tensor([[0, 1]]),
        grounding_targets=torch.eye(2).bool()[None],
        selections=torch.randn(1, 2, 3, 8),
        selection_mask=torch.ones(1, 2, 3, dtype=torch.bool),
        change=torch.randn(1, 5, 8),
        change_mask=torch.ones(1, 5, dtype=torch.bool),
        subject_pos=torch.tensor([[1, 3]]),
        subject_token_mask=torch.tensor(
            [[[False, True, False, False, False], [False, False, False, True, False]]]
        ),
        subject_ids=torch.tensor([[1, 2]]),
        subject_mask=torch.ones(1, 2, dtype=torch.bool),
        target_persons=torch.stack((persons[0], persons[0].flip(0), persons[0]), 0)[
            None
        ].requires_grad_(),
        target_boxes=boxes[:, None].expand(-1, 3, -1, -1),
        target_mask=torch.ones(1, 3, 2, dtype=torch.bool),
        context_required_member_counts=torch.tensor([[1, 1]]),
        context_target_identity_labels=torch.tensor([[[0, 1], [1, 0], [-1, -1]]]),
        context_query_multi_head_crops=torch.zeros(1, 2, dtype=torch.bool),
        context_target_multi_head_crops=torch.zeros(1, 3, 2, dtype=torch.bool),
        positive_mask=torch.tensor([[True, False, False]]),
        identity_positive_mask=torch.tensor([[True, True, False]]),
        hard_identity_negative_mask=torch.tensor([[False, False, True]]),
        fafa_query=torch.randn(1, 2, 2, 5),
        fafa_targets=torch.randn(1, 3, 2, 3, 5),
    )
    return batch


@pytest.mark.parametrize("failure", ["ownership", "matching"])
@pytest.mark.parametrize("person_tokens", [False, True])
def test_context_recovery_rebuilds_reference_and_learns_when_prediction_is_wrong(
    objective_batch, monkeypatch, failure, person_tokens
):
    model, original = objective_batch
    if person_tokens:
        model = training.RCRModel(
            dim=8,
            identity_dim=6,
            num_heads=2,
            context_person_tokens=True,
            native_input_dim=5,
            fine_matching={"identity_threshold": -1.0},
        ).eval()
    batch = _two_subject_context_batch(original)
    logits = torch.tensor([[[20.0, -20.0], [-20.0, 20.0]]])
    if failure == "ownership":
        logits = logits.flip(1)
    else:
        model.fine_matching["identity_threshold"] = 1.0
        batch["target_persons"] = torch.randn_like(
            batch["target_persons"]
        ).requires_grad_()
    monkeypatch.setattr(model.grounding, "forward", lambda *args, **kwargs: logits)
    settings = {
        **_only_loss("context"),
        "context_verify_members": True,
        "context_rejection_weight": 0.5,
        "context_batch_size": 1,
    }
    query = _encode(model, batch)
    predicted = _context_scores(model, query, batch, (2, 2), 1)
    _, before = compute_loss(model, batch, (2, 2), **settings)
    total, after = compute_loss(
        model, batch, (2, 2), **{**settings, "context_recover_members": True}
    )
    assert before["context_semantic"] == 0 and before["context_active_fraction"] == 0
    assert after["context_semantic"] > 0 and after["context_active_fraction"] == 1
    torch.testing.assert_close(after["context_rejection"], before["context_rejection"])
    counts = dict(
        zip(losses.FINE_COUNT_FIELDS, after["fine_pair_counts"][0], strict=True)
    )
    assert counts["fine_recovered_pairs"] == counts["fine_effective_pairs"] == 1
    assert counts["fine_active_queries"] == 0

    # Verify the objective against a complete reassignment of both endpoints,
    # including FDA and coverage; predicted base margins are not reused.
    recovered = model.reassign_query(
        query,
        batch["query_persons"],
        batch["query_person_mask"],
        batch["grounding_targets"].float(),
        **{
            key: batch[key]
            for key in (
                "change",
                "subject_pos",
                "change_mask",
                "subject_token_mask",
                "subject_ids",
            )
        },
    )
    if failure == "ownership":
        assert not torch.equal(recovered.reference, query.reference)
    assignments = torch.tensor([[[0, 1], [1, 0], [-1, -1]]])
    context, coverage, binding, _ = _context_scores(
        model,
        recovered,
        batch,
        (2, 2),
        1,
        eligible=batch["identity_positive_mask"],
        assignments=assignments,
    )
    expected_scores = model.binding_scale * binding + 0.04 * coverage + 0.1 * context
    expected = retrieval_loss(
        expected_scores / 0.1,
        batch["positive_mask"],
        batch["identity_positive_mask"],
    )
    torch.testing.assert_close(after["context_semantic"], expected)
    total.backward()
    assert _has_gradient(model.reasoner) and _has_gradient(model.reasoning_binding)
    if person_tokens:
        assert model.context_token_output.weight.grad.abs().sum() > 0
    assert batch["target_persons"].grad[0, :2].abs().sum() > 0
    after_prediction = _context_scores(model, _encode(model, batch), batch, (2, 2), 1)
    for first, second in zip(predicted, after_prediction, strict=True):
        torch.testing.assert_close(first, second)


def test_recovered_person_token_context_has_finite_checkpointed_cpu_amp_gradients(
    objective_batch, monkeypatch
):
    _, original = objective_batch
    model = training.RCRModel(
        dim=8,
        identity_dim=6,
        num_heads=2,
        context_person_tokens=True,
        native_input_dim=5,
        fine_matching={"identity_threshold": 1.0},
    ).eval()
    batch = _two_subject_context_batch(original)
    monkeypatch.setattr(
        model.grounding,
        "forward",
        lambda *args, **kwargs: torch.tensor([[[-20.0, 20.0], [20.0, -20.0]]]),
    )
    settings = {
        **_only_loss("context"),
        "context_verify_members": True,
        "context_recover_members": True,
        "context_batch_size": 1,
    }
    with torch.autocast("cpu", dtype=torch.bfloat16):
        value, parts = compute_loss(model, batch, (2, 2), **settings)
    assert torch.isfinite(value) and value > 0
    assert parts["context_active_fraction"] == 1
    value.backward()
    assert _has_gradient(model.reasoner)
    assert model.context_token_output.weight.grad.abs().sum() > 0
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_context_recovery_adds_only_missing_pairs_and_keeps_each_route_gradient(
    objective_batch, monkeypatch
):
    model, original = objective_batch
    batch = _two_subject_context_batch(original)
    batch["target_persons"] = batch["target_persons"].detach().clone()
    batch["target_persons"][:, 2] = batch["target_persons"][:, 1]
    batch["target_persons"].requires_grad_()
    batch["context_target_identity_labels"][:, 2] = torch.tensor([0, 1])
    batch["identity_positive_mask"].fill_(True)
    batch["hard_identity_negative_mask"].fill_(False)
    monkeypatch.setattr(
        model.grounding,
        "forward",
        lambda *args, **kwargs: torch.tensor([[[20.0, -20.0], [-20.0, 20.0]]]),
    )
    routes = []
    routed_loss = losses._routed_retrieval_loss

    def observe(scores, pairs, recovered_scores, recovered_pairs):
        scores.retain_grad()
        recovered_scores.retain_grad()
        routes.append((scores, pairs, recovered_scores, recovered_pairs))
        return routed_loss(scores, pairs, recovered_scores, recovered_pairs)

    monkeypatch.setattr(losses, "_routed_retrieval_loss", observe)
    value, parts = compute_loss(
        model,
        batch,
        (2, 2),
        **{
            **_only_loss("context"),
            "context_verify_members": True,
            "context_recover_members": True,
            "context_batch_size": 1,
        },
    )
    assert len(routes) == 1
    scores, pairs, recovered_scores, recovered_pairs = routes[0]
    assert pairs.nonzero().tolist() == [[0, 0, 1]]
    assert recovered_pairs.nonzero().tolist() == [[0, 0, 2]]
    expected = torch.nn.functional.softplus(
        torch.stack(
            (
                scores[0, 1] - scores[0, 0],
                recovered_scores[0, 2] - recovered_scores[0, 0],
            )
        )
    ).mean()
    torch.testing.assert_close(parts["context_semantic"], expected)
    value.backward()
    assert scores.grad[0, 1] > 0 and scores.grad[0, 2] == 0
    assert recovered_scores.grad[0, 1] == 0 and recovered_scores.grad[0, 2] > 0


@pytest.mark.parametrize("context_rejection_mode", ["softplus", "hinge"])
def test_context_schedule_warms_up_then_enables_semantic_and_rejection(
    tiny_training_run, monkeypatch, context_rejection_mode
):
    cfg, cache, _, _ = tiny_training_run
    data = training.load_rcr_data(None)
    sample = data.samples_by_id["train"]
    sample["subjects"][0]["identity_ids"] = ["p1", "p2"]
    sample["case_type"] = "GROUP"
    for image in ("q", "a"):
        data.gt_head_boxes_by_image[image].append(
            {**data.gt_head_boxes_by_image[image][0], "identity_id": "p2", "x": 0.7}
        )
    for index in range(34):
        image = f"extra{index}"
        _add_gallery_image(cache, data, image, "train")
        if index % 3 == 0:
            data.gt_head_boxes_by_image[image].append(
                {**data.gt_head_boxes_by_image[image][0], "identity_id": "p2", "x": 0.7}
            )
        elif index % 3 == 2:
            data.gt_head_boxes_by_image[image][0]["identity_id"] = "other"
    cfg["train"].update(epochs=20, context_warmup_epochs=4, candidates=32)
    cfg["train"]["sampling"].update(
        warmup_epochs=6, refresh_every_epochs=4, semantic_hard_fraction=0.5
    )
    cfg["train"]["identity_sampling"]["max_crops"] = 0
    cfg["evaluation"]["enabled"] = cfg["wandb"]["enabled"] = False
    cfg["loss"]["context_rejection_weight"] = 0.5
    assert cfg["loss"]["context_rejection_mode"] == "hinge"
    cfg["loss"]["context_rejection_mode"] = context_rejection_mode
    assert cfg["retrieval"]["coverage_weight"] == 0.04
    assert cfg["retrieval"]["context_weight"] == 0.1
    assert cfg["train"]["sampling"]["partial_id_quota"] == 6
    assert cfg["train"]["sampling"]["rejection_mining_context_weight"] == 0.005
    compute, mine = training.compute_loss, training.mine_hard_negatives
    schedule, mining = [], []

    def observe(*args, **settings):
        assert settings["context_rejection_mode"] == context_rejection_mode
        schedule.append(
            (
                settings["context_weight"],
                settings["context_rejection_weight"],
            )
        )
        return compute(*args, **settings)

    def observe_mining(*args, **kwargs):
        mining.append((len(schedule) + 1, kwargs["rejection_mining_context_weight"]))
        return mine(*args, **kwargs)

    monkeypatch.setattr(training, "compute_loss", observe)
    monkeypatch.setattr(training, "mine_hard_negatives", observe_mining)
    checkpoint = training.train(cfg)
    assert schedule == ([(0.0, 0.0)] * 4 + [(1.0, 0.0)] * 2 + [(1.0, 0.5)] * 14)
    history = [
        json.loads(s)
        for s in (checkpoint.parent / "history.jsonl").read_text().splitlines()
    ]
    assert mining == [
        (epoch, 0.005 if history[epoch - 2]["context_trained"] else 0.0)
        for epoch in (7, 11, 15, 19)
    ]
    assert mining[0][1] == 0 and mining[-1][1] > 0
    assert all(row["train_candidate_partial_id"] >= 6 for row in history)
    mined = json.loads((checkpoint.parent / "hard_negatives.json").read_text())
    assert mined["epoch"] == 19 and mined["rejection_mining_context_weight"] == 0.005
    assert mined["retrieval"]["context_weight"] == 0
    assert "rejection_context" in mined["pools"]["train"]


def test_context_mining_waits_for_active_context_and_rejection(
    tiny_training_run, monkeypatch
):
    cfg, cache, _, _ = tiny_training_run
    data = training.load_rcr_data(None)
    for i in range(4):
        _add_gallery_image(cache, data, f"extra{i}", "train")
    data.gt_head_boxes_by_image["n"][0]["identity_id"] = "other"
    cfg["train"].update(epochs=3, context_warmup_epochs=2, candidates=4)
    cfg["train"]["sampling"].update(
        warmup_epochs=0, refresh_every_epochs=1, hard_fraction=0.34
    )
    cfg["train"]["identity_sampling"]["max_crops"] = 0
    cfg["loss"]["context_rejection_weight"] = 0.5
    cfg["evaluation"]["enabled"] = cfg["wandb"]["enabled"] = False
    mine, weights, pools = training.mine_hard_negatives, [], []

    def observe(*args, **kwargs):
        weights.append(kwargs["rejection_mining_context_weight"])
        result = mine(*args, **kwargs)
        pools.append(result["train"])
        return result

    monkeypatch.setattr(training, "mine_hard_negatives", observe)
    training.train(cfg)
    assert weights == [0, 0, 0]
    assert all("rejection_context" not in pool for pool in pools)


def test_model_forward_uses_the_requested_linear_coefficients(objective_batch):
    model, batch = objective_batch
    query = _encode(model, batch)
    weight = 0.27
    target = {
        "target_scene": batch["target_scene"][:, 0],
        "target_persons": batch["target_persons"][:, 0],
        "target_boxes": batch["target_boxes"][:, 0],
        "fafa_targets": batch["fafa_targets"][:, 0],
    }
    _, actual = model(
        **{
            key: batch[key]
            for key in (
                "query_scene",
                "query_persons",
                "query_boxes",
                "selections",
                "change",
                "subject_pos",
                "selection_mask",
                "change_mask",
                "query_person_mask",
                "subject_mask",
                "subject_token_mask",
                "subject_ids",
                "fafa_query",
            )
            if key in batch
        },
        **target,
        target_mask=batch["target_mask"][:, 0],
        patch_hw=(2, 2),
        pooling=batch["fafa_pooling"],
        context_weight=weight,
        coverage_weight=0.07,
    )
    expected = model.score_target(
        query,
        target["target_scene"],
        target["target_persons"],
        target["target_boxes"],
        (2, 2),
        batch["target_mask"][:, 0],
        fafa_targets=target["fafa_targets"],
        pooling=batch["fafa_pooling"],
        context_weight=weight,
        coverage_weight=0.07,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# Chunked losses, gradients and activation checkpointing.


def _expanded_batch(batch):
    rows = {}
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor):
            rows[key] = value
            continue
        if value.ndim and value.shape[0] == 1:
            value = value.repeat(3, *([1] * (value.ndim - 1)))
        rows[key] = value.detach().clone().requires_grad_(value.requires_grad)
    rows["query_scene"][1] += 0.3
    rows["target_mask"][1, 1] = False
    rows["hard_identity_negative_mask"][:, 2] = True
    rows["change"].requires_grad_()
    rows["selections"].requires_grad_()
    return rows


def _backward(model, batch, size, settings, *, amp=False):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        total, parts = losses.compute_loss(
            model, batch, (2, 2), context_batch_size=size, **settings
        )
    total.backward()
    gradients = {
        key: None if p.grad is None else p.grad.clone()
        for key, p in model.named_parameters()
    }
    gradients.update(
        (f"batch.{key}", value.grad.clone())
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
        and value.requires_grad
        and value.grad is not None
    )
    return total.detach(), parts, gradients


def _assert_same(actual, expected):
    torch.testing.assert_close(actual[0], expected[0], rtol=2e-5, atol=2e-6)
    assert actual[1].keys() == expected[1].keys()
    for key in actual[1]:
        torch.testing.assert_close(
            actual[1][key], expected[1][key], rtol=2e-5, atol=2e-6
        )
    assert actual[2].keys() == expected[2].keys()
    for key, gradient in actual[2].items():
        other = expected[2][key]
        if gradient is None:
            assert other is None, key
        else:
            torch.testing.assert_close(gradient, other, rtol=3e-4, atol=2e-6, msg=key)


@pytest.mark.parametrize("chunk_size", [2, 4])
def test_chunked_context_matches_full_loss_and_all_gradients(
    objective_batch, chunk_size
):
    model, batch = objective_batch
    settings = losses.loss_settings({"context_rejection_weight": 0.2})
    expected = _backward(deepcopy(model), _expanded_batch(batch), 64, settings)
    actual = _backward(deepcopy(model), _expanded_batch(batch), chunk_size, settings)
    _assert_same(actual, expected)
    assert actual[2]["batch.change"].abs().sum() > 0
    assert actual[2]["batch.selections"].abs().sum() > 0


@pytest.mark.parametrize("amp", [False, True])
def test_checkpoint_preserves_chunked_dropout_gradients_and_rng(
    objective_batch, monkeypatch, amp
):
    model, batch = objective_batch
    model.train()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.2
        elif isinstance(module, nn.MultiheadAttention):
            module.dropout = 0.1
    settings = _only_loss("context")
    torch.manual_seed(100)
    actual = _backward(deepcopy(model), _expanded_batch(batch), 4, settings, amp=amp)
    actual_rng = torch.rand(5)
    monkeypatch.setattr(
        losses, "checkpoint", lambda function, *args, **kwargs: function(*args)
    )
    torch.manual_seed(100)
    expected = _backward(deepcopy(model), _expanded_batch(batch), 4, settings, amp=amp)
    _assert_same(actual, expected)
    torch.testing.assert_close(actual_rng, torch.rand(5), rtol=0, atol=0)


# Checkpoint resume, RNG state and process recovery.


def _equal(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            _equal(actual[key], expected[key])
    elif isinstance(actual, (tuple, list)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _equal(left, right)
    else:
        assert actual == expected


class _Scaler:
    def __init__(self, *args, **kwargs):
        self.updates = 0

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        pass

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        self.updates += 1

    def state_dict(self):
        return {"updates": self.updates, "scale": 65536.0}

    def load_state_dict(self, state):
        self.updates = state["updates"]


def _pause(cfg, monkeypatch):
    compute = training.compute_loss

    def stop(*args, **kwargs):
        result = compute(*args, **kwargs)
        signal.raise_signal(signal.SIGTERM)
        return result

    with monkeypatch.context() as interrupted:
        interrupted.setattr(training, "compute_loss", stop)
        training.train(cfg)


def _configure(cfg, data):
    cfg["train"].update(epochs=4, context_warmup_epochs=1)
    cfg["train"]["sampling"].update(
        warmup_epochs=1,
        refresh_every_epochs=2,
        identity_fraction=1.0,
        hard_fraction=0.0,
        semantic_hard_fraction=0.5,
    )
    cfg["evaluation"]["calibration"] = {
        "coverage_weights": [0.05],
        "context_weights": [0.025],
        "fine_coarse_weights": [0.15],
    }
    cfg["checkpointing"] = {"every_steps": 2}
    cfg["wandb"]["log_every_steps"] = 1
    for key in ("train2", "train3"):
        row = _sample(key, "q", "a")
        data.samples.append(row)
        data.samples_by_id[key] = row
        data.splits["train"].append(key)


@pytest.mark.parametrize(
    "fault",
    [
        "initial",
        "warmup_signal",
        "warmup_end",
        "joint_mining",
        "before_joint_step",
        "lora_before_joint_step",
        "signal",
        "after_step",
        "validation",
        "selection",
    ],
)
def test_resume_matches_uninterrupted_training(tiny_training_run, monkeypatch, fault):
    cfg, _, wandb_run, _ = tiny_training_run
    use_lora = fault == "lora_before_joint_step"
    if use_lora:
        _enable_text_lora(cfg, monkeypatch)
        fault = "before_joint_step"
    if fault == "before_joint_step":
        cfg["model"]["fine_matching"]["owner_mode"] = "crop_log_softmax"
    data = training.load_rcr_data(None)
    _configure(cfg, data)
    monkeypatch.setattr(torch.amp, "GradScaler", _Scaler, raising=False)
    compute, mine, retrieve = (
        training.compute_loss,
        training.mine_hard_negatives,
        training.retrieve_rankings,
    )
    observations = []
    mining = []
    retrievals = []

    def observe(*args, **kwargs):
        observations.append((random.random(), float(np.random.random())))
        return compute(*args, **kwargs)

    def observe_mining(*args, **kwargs):
        mining.append(True)
        return mine(*args, **kwargs)

    def observe_retrieval(*args, **kwargs):
        retrievals.append(True)
        return retrieve(*args, **kwargs)

    monkeypatch.setattr(training, "compute_loss", observe)
    monkeypatch.setattr(training, "mine_hard_negatives", observe_mining)
    monkeypatch.setattr(training, "retrieve_rankings", observe_retrieval)
    reference_cfg = copy.deepcopy(cfg)
    reference_cfg["output"]["dir"] += "-reference"
    reference = training.train(reference_cfg)
    reference_last = torch.load(reference.parent / "last.pt", weights_only=True)
    reference_best = torch.load(reference, weights_only=True)
    reference_history = (reference.parent / "history.jsonl").read_text()
    reference_observations = list(observations)
    reference_mining = len(mining)
    reference_retrievals = len(retrievals)
    observations.clear()
    mining.clear()
    retrievals.clear()
    original_log = wandb_run.log
    previous_handler = signal.getsignal(signal.SIGTERM)

    with monkeypatch.context() as interrupted:
        if fault in ("warmup_signal", "warmup_end", "signal"):
            stop_step = {"warmup_signal": 2, "warmup_end": 3, "signal": 5}[fault]

            def stop(*args, **kwargs):
                result = observe(*args, **kwargs)
                if len(observations) == stop_step:
                    assert signal.getsignal(signal.SIGTERM) != previous_handler
                    signal.raise_signal(signal.SIGTERM)
                return result

            interrupted.setattr(training, "compute_loss", stop)
            training.train(cfg)
        else:
            if fault == "initial":
                save = training.save_torch

                def fail_initial(checkpoint, path):
                    save(checkpoint, path)
                    raise RuntimeError("injected interruption")

                interrupted.setattr(training, "save_torch", fail_initial)
            elif fault == "before_joint_step":

                def stop_after_mining(*args, **kwargs):
                    result = observe_mining(*args, **kwargs)
                    signal.raise_signal(signal.SIGTERM)
                    return result

                interrupted.setattr(training, "mine_hard_negatives", stop_after_mining)
            elif fault == "joint_mining":

                def fail_mining(*args, **kwargs):
                    assert not args[4].binding_shared
                    raise RuntimeError("injected interruption")

                interrupted.setattr(training, "mine_hard_negatives", fail_mining)
            elif fault == "after_step":

                def fail_log(values):
                    if values.get("global_step") == 5:
                        raise RuntimeError("injected interruption")
                    original_log(values)

                interrupted.setattr(wandb_run, "log", fail_log)
            elif fault == "validation":

                def fail_validation(*args, **kwargs):
                    raise RuntimeError("injected interruption")

                interrupted.setattr(training, "_evaluate", fail_validation)
            else:
                save_selection = training.save_selection

                def fail_selection(*args, **kwargs):
                    save_selection(*args, **kwargs)
                    raise RuntimeError("injected interruption")

                interrupted.setattr(training, "save_selection", fail_selection)
            if fault == "before_joint_step":
                training.train(cfg)
            else:
                with pytest.raises(RuntimeError, match="injected interruption"):
                    training.train(cfg)
    assert signal.getsignal(signal.SIGTERM) == previous_handler
    output = Path(cfg["output"]["dir"])
    pending = torch.load(output / "last.pt", weights_only=True)
    state = pending["training_state"]
    saved_step = state["progress"]["global_step"]
    assert (
        saved_step
        == {
            "initial": 0,
            "warmup_signal": 2,
            "warmup_end": 3,
            "joint_mining": 3,
            "before_joint_step": 3,
            "signal": 5,
            "after_step": 4,
            "validation": 3,
            "selection": 6,
        }[fault]
    )
    assert pending["binding_shared"] == (state["progress"]["epoch"] <= 1)
    if use_lora:
        # This checkpoint is taken before the first batch with Context enabled.
        assert len(state["progress"]["history"]) == 1
        assert state["progress"]["history"][0]["context_weight"] == 0
        adapters = pending["text_encoder"]["lora"]["weights"]
        assert any(
            value.abs().sum() > 0
            for key, value in adapters.items()
            if key.endswith("lora_b")
        )
    if fault in ("validation", "selection"):
        assert state["progress"]["phase"] == "validation"
    observations[:] = observations[:saved_step]
    resumed = training.train(cfg, resume="auto")
    last = torch.load(output / "last.pt", weights_only=True)
    best = torch.load(resumed, weights_only=True)
    for key in (
        "model",
        "text_encoder",
        "best_epoch",
        "best_score",
        "state_supervised_pairs",
        "context_trained",
    ):
        _equal(last[key], reference_last[key])
        _equal(best[key], reference_best[key])
    for key in ("optimizer", "scaler", "rng"):
        _equal(last["training_state"][key], reference_last["training_state"][key])
    assert last["training_state"]["scaler"]["updates"] == 12
    assert (output / "history.jsonl").read_text() == reference_history
    assert observations == reference_observations
    assert len(mining) == reference_mining
    assert len(retrievals) == reference_retrievals
    assert not list((output / "evaluation").rglob("pending_validation.pt"))
    assert (
        last["training_state"]["progress"]["wandb_id"] == state["progress"]["wandb_id"]
    )
    assert json.loads((output / "training_status.json").read_text())["complete"]
    digest = sha256_file(output / "last.pt")
    assert training.train(cfg, resume="auto") == resumed
    assert sha256_file(output / "last.pt") == digest


@pytest.mark.parametrize("prefetch", [0, 1])
def test_resume_retains_partial_and_context_pools_batches_masks_and_rng(
    tiny_training_run, monkeypatch, prefetch
):
    cfg, cache, _, _ = tiny_training_run
    data = training.load_rcr_data(None)
    _configure(cfg, data)
    cfg["train"].update(candidates=32, prefetch_batches=prefetch)
    cfg["train"]["sampling"].update(identity_fraction=0.45, hard_fraction=0.1)
    cfg["train"]["identity_sampling"]["max_crops"] = 0
    cfg["loss"].update(context_rejection_weight=0.5, context_rejection_mode="softplus")
    cfg["model"]["fine_matching"].update(background_logit=-20, identity_threshold=-1)
    cfg["evaluation"]["enabled"] = cfg["wandb"]["enabled"] = False
    for sample_id in data.splits["train"]:
        sample = data.samples_by_id[sample_id]
        sample["subjects"][0]["identity_ids"] = ["p1", "p2"]
        sample["case_type"] = "GROUP"
    for image in ("q", "a"):
        data.gt_head_boxes_by_image[image].append(
            {**data.gt_head_boxes_by_image[image][0], "identity_id": "p2", "x": 0.7}
        )
    for prefix in ("same", "part", "zero"):
        for i in range(16):
            image = f"{prefix}{i}"
            _add_gallery_image(cache, data, image, "train")
            if prefix == "same":
                data.gt_head_boxes_by_image[image].append(
                    {
                        **data.gt_head_boxes_by_image[image][0],
                        "identity_id": "p2",
                        "x": 0.7,
                    }
                )
            elif prefix == "zero":
                data.gt_head_boxes_by_image[image][0]["identity_id"] = "other"
    batches, mining = [], []
    build = training.build_batch

    def observe_batch(rows, images, *args, **kwargs):
        batch = build(rows, images, *args, **kwargs)
        for n, (sample, candidates) in enumerate(zip(rows, images, strict=True)):
            required = {
                i for subject in sample["subjects"] for i in subject["identity_ids"]
            }
            selected = kwargs["hard_identity_image_ids"][n]
            partial = 0
            for j, image in enumerate(candidates):
                ids = {box["identity_id"] for box in data.gt_head_boxes_by_image[image]}
                identity_positive = required <= ids
                partial += 0 < len(required & ids) < len(required)
                assert bool(batch["identity_positive_mask"][n, j]) == identity_positive
                assert bool(batch["hard_identity_negative_mask"][n, j]) == (
                    image in selected
                )
                assert not (image in selected and identity_positive)
            assert partial >= 6
            if len(batches) < 3:
                assert (
                    not selected
                )  # Warmup random/partial images never acquire provenance.
        batches.append((deepcopy(images), deepcopy(kwargs["hard_identity_image_ids"])))
        return batch

    def mine(rows, *args, **kwargs):
        # A fixed valid pool isolates checkpoint/RNG recovery from rank changes.
        expected = 0.005 if len(batches) == 9 else 0.0
        assert kwargs["rejection_mining_context_weight"] == expected
        mining.append(len(batches))
        return {
            row["sample_id"]: {
                "semantic": [f"same{i}" for i in range(16)],
                "identity": [i for j in range(16) for i in (f"part{j}", f"zero{j}")],
                **({"rejection_context": ["part0", "zero0"]} if expected else {}),
            }
            for row in rows
        }

    monkeypatch.setattr(training, "build_batch", observe_batch)
    monkeypatch.setattr(training, "mine_hard_negatives", mine)
    reference_cfg = deepcopy(cfg)
    reference_cfg["train"]["prefetch_batches"] = 0
    reference_cfg["output"]["dir"] += "-reference"
    reference_path = training.train(reference_cfg)
    reference = torch.load(reference_path, weights_only=True)
    expected_batches = list(batches)
    expected_mining = list(mining)
    batches.clear()
    mining.clear()
    compute = training.compute_loss

    def stop(*args, **kwargs):
        result = compute(*args, **kwargs)
        if len(batches) == 11:
            signal.raise_signal(signal.SIGTERM)
        return result

    with monkeypatch.context() as interrupted:
        interrupted.setattr(training, "compute_loss", stop)
        training.train(cfg)
    output = Path(cfg["output"]["dir"])
    pending = torch.load(output / "last.pt", weights_only=True)["training_state"][
        "progress"
    ]
    assert pending["phase"] == "train" and pending["next_batch"] == 2
    assert pending["hard_pools"]["train"]["rejection_context"] == ["part0", "zero0"]
    assert pending["candidate_totals"]["candidate_rejection_context"] == 2
    assert mining == [3, 9]
    resumed_path = training.train(cfg, resume="auto")
    resumed = torch.load(resumed_path, weights_only=True)
    assert batches == expected_batches
    assert mining == expected_mining == [3, 9]
    for key in ("model", "text_encoder", "state_supervised_pairs"):
        _equal(resumed[key], reference[key])
    for key in ("optimizer", "scaler", "rng", "progress"):
        _equal(resumed["training_state"][key], reference["training_state"][key])
    history = (output / "history.jsonl").read_text()
    assert history == (reference_path.parent / "history.jsonl").read_text()
    logs = [json.loads(row) for row in history.splitlines()]
    assert [row["train_candidate_rejection_context"] for row in logs] == [0, 0, 0, 3]
    assert all(row["train_candidate_partial_id"] >= 18 for row in logs)


def test_prefetch_preserves_serial_weights_optimizer_sampling_and_history(
    tiny_training_run,
):
    cfg, _, _, _ = tiny_training_run
    data = training.load_rcr_data(None)
    _configure(cfg, data)
    cfg["evaluation"]["enabled"] = False
    cfg["wandb"]["enabled"] = False
    serial_cfg = deepcopy(cfg)
    serial_cfg["train"]["prefetch_batches"] = 0
    serial_cfg["output"]["dir"] += "-serial"
    serial_path = training.train(serial_cfg)
    serial = torch.load(serial_path, weights_only=True)
    cfg["train"]["prefetch_batches"] = 1
    prefetched_path = training.train(cfg)
    prefetched = torch.load(prefetched_path, weights_only=True)
    for name in ("model", "text_encoder", "state_supervised_pairs"):
        _equal(prefetched[name], serial[name])
    for name in ("optimizer", "scaler", "rng", "progress"):
        _equal(prefetched["training_state"][name], serial["training_state"][name])
    assert (prefetched_path.parent / "history.jsonl").read_text() == (
        serial_path.parent / "history.jsonl"
    ).read_text()


def test_legacy_checkpoint_rejected_without_overwriting(tiny_training_run):
    cfg, _, _, _ = tiny_training_run
    output = Path(cfg["output"]["dir"])
    output.mkdir()
    path = output / "last.pt"
    torch.save({"epoch": 3, "model": {"weight": torch.ones(1)}}, path)
    digest = sha256_file(path)
    with pytest.raises(ValueError, match="no complete optimizer/scaler/RNG"):
        training.train(cfg, resume="auto")
    assert sha256_file(path) == digest
    assert list(output.iterdir()) == [path]


def test_shared_binding_checkpoint_cannot_resume(tiny_training_run, monkeypatch):
    cfg, _, _, _ = tiny_training_run
    cfg["train"]["epochs"] = 2
    _pause(cfg, monkeypatch)
    path = Path(cfg["output"]["dir"]) / "last.pt"
    saved = torch.load(path, weights_only=True)
    saved["architecture_version"] = SHARED_BINDING_ARCHITECTURE
    torch.save(saved, path)
    digest = sha256_file(path)
    with pytest.raises(ValueError, match="resume requires the same architecture"):
        training.train(cfg, resume="auto")
    assert sha256_file(path) == digest


def test_rng_state_roundtrip_uses_safe_checkpoint_values(tmp_path):
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    state = capture_rng()
    expected = (random.random(), np.random.random(), torch.rand(4))
    path = tmp_path / "rng.pt"
    torch.save(state, path)
    restore_rng(torch.load(path, weights_only=True))
    actual = (random.random(), np.random.random(), torch.rand(4))
    _equal(actual, expected)


@pytest.mark.parametrize("seed", [None, True, -1, 2**64])
def test_seed_must_fit_torch_generator(seed):
    with pytest.raises(ValueError, match="train.seed"):
        validate_training_schedule(
            {"train": {"seed": seed, "epochs": 1, "batch_size": 1}}
        )


def test_deterministic_cuda_workspace_before_model_load(monkeypatch):
    cfg = {"runtime": {"device": "cuda"}}
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    configure_determinism()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    configure_determinism()
    assert str(resolve_device(cfg)) == "cuda"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":0:0")
    with pytest.raises(ValueError, match="CUBLAS_WORKSPACE_CONFIG"):
        resolve_device(cfg)
    assert str(resolve_device({"runtime": {"device": "cpu"}})) == "cpu"
    cfg["runtime"]["deterministic"] = False
    assert str(resolve_device(cfg)) == "cuda"


def test_resume_checks_independent_query_cache(tiny_training_run, monkeypatch):
    cfg, cache, _, _ = tiny_training_run
    cache.native.query_cache = SimpleNamespace(cache_id="original")
    _pause(cfg, monkeypatch)
    cache.native.query_cache.cache_id = "rebuilt"
    with pytest.raises(ValueError, match="inputs"):
        training.train(cfg, resume="auto")


@pytest.mark.parametrize("change", ["config", "inputs", "source_sha256", "runtime"])
def test_incompatible_resume_leaves_run_untouched(
    tiny_training_run, monkeypatch, change
):
    cfg, _, _, _ = tiny_training_run
    cfg["train"]["epochs"] = 2
    _pause(cfg, monkeypatch)
    output = Path(cfg["output"]["dir"])
    paths = [
        output / name
        for name in ("last.pt", "history.jsonl", "config.yaml", "training_status.json")
    ]
    digests = [sha256_file(path) for path in paths]
    signature = training.resume_signature

    def changed(*args):
        current = signature(*args)
        current[change] = "different"
        return current

    monkeypatch.setattr(training, "resume_signature", changed)
    with pytest.raises(ValueError, match=change):
        training.train(cfg, resume="auto")
    assert [sha256_file(path) for path in paths] == digests


@pytest.mark.parametrize(
    "key,value",
    [
        ("train.sampling.partial_id_quota", 7),
        ("train.sampling.rejection_mining_context_weight", 0.006),
        ("loss.context_rejection_mode", "softplus"),
        ("loss.context_verify_members", False),
        ("loss.context_recover_members", False),
        ("model.context_person_tokens", False),
        ("model.fine_matching.owner_mode", "raw_logit"),
    ],
)
def test_changed_training_settings_require_a_new_run(
    tiny_training_run, monkeypatch, key, value
):
    cfg, _, _, _ = tiny_training_run
    cfg["train"]["epochs"] = 2
    _pause(cfg, monkeypatch)
    path = Path(cfg["output"]["dir"]) / "last.pt"
    digest = sha256_file(path)
    cfg = override_config(cfg, {key: value})
    if key == "loss.context_verify_members" and not value:
        cfg["loss"]["context_recover_members"] = False
    with pytest.raises(ValueError, match="config"):
        training.train(cfg, resume="auto")
    assert sha256_file(path) == digest
    with pytest.raises(FileExistsError, match="new output.dir"):
        training.train(cfg)


@pytest.mark.parametrize("old,new", sorted(RENAMED_KEYS.items()))
def test_config_with_a_renamed_key_is_rejected(tmp_path, old, new):
    cfg = load_config("configs/proposed.yaml")
    *parents, name = old.split(".")
    section = cfg
    for part in parents:
        section = section[part]
    section[name] = "stale"
    path = tmp_path / "stale.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{old} was renamed to {new}"):
        load_config(path)


def test_resume_accepts_changed_checkpoint_cadence(tiny_training_run, monkeypatch):
    cfg, _, _, _ = tiny_training_run
    cfg["train"]["epochs"] = 2
    _pause(cfg, monkeypatch)
    cfg.setdefault("checkpointing", {})["every_steps"] = 1
    checkpoint = training.train(cfg, resume="auto")
    assert checkpoint.name == "best.pt"
    last = torch.load(checkpoint.parent / "last.pt", weights_only=True)
    assert last["epoch"] == 2
    assert last["config"]["checkpointing"]["every_steps"] == 1


def test_training_lock_rejects_another_writer_and_releases_after_failure(tmp_path):
    with pytest.raises(RuntimeError, match="another training process"):
        with training_lock(tmp_path):
            with training_lock(tmp_path):
                pytest.fail("acquired an active training lock")
    with training_lock(tmp_path):
        pass


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable"
            ),
        ),
    ],
)
def test_resume_survives_a_new_process_and_hash_seed(tmp_path, device):

    root = Path(__file__).resolve().parents[1]
    base = tmp_path / "base.json"
    base.write_text(json.dumps(load_config(root / "configs/proposed.yaml")))
    worker = """
import copy
import json
import signal
import sys
from pathlib import Path
from pytest import MonkeyPatch
from tests import conftest
from tests.test_training import _configure, _enable_text_lora
from rcr.proposed import train as training

phase, directory, base, device = sys.argv[1:]
directory = Path(directory)
directory.mkdir(parents=True, exist_ok=True)
base = json.loads(Path(base).read_text())
with MonkeyPatch.context() as patch:
    patch.setattr(conftest, '_workflow_config', lambda: copy.deepcopy(base))
    cfg, _, _, _ = conftest.tiny_training_run.__wrapped__(directory, patch)
    _configure(cfg, training.load_rcr_data(None))
    _enable_text_lora(cfg, patch)
    cfg['runtime']['device'] = device
    cfg['train']['amp'] = device == 'cuda'
    cfg['train']['context_batch_size'] = 1
    cfg['model']['fine_matching'].update(
        selection_threshold=0.001, identity_threshold=-1,
    )
    cfg['wandb']['enabled'] = False
    if phase == 'pause':
        compute = training.compute_loss
        count = [0]
        def stop(*args, **kwargs):
            loss = compute(*args, **kwargs)
            count[0] += 1
            if count[0] == 5:
                signal.raise_signal(signal.SIGTERM)
            return loss
        patch.setattr(training, 'compute_loss', stop)
    training.train(cfg, resume='auto' if phase == 'resume' else None)
"""
    for phase, name, seed in (
        ("full", "reference", "11"),
        ("full", "repeat", "17"),
        ("pause", "split", "23"),
        ("resume", "split", "37"),
    ):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                worker,
                phase,
                str(tmp_path / name),
                str(base),
                device,
            ],
            cwd=root,
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
                "PYTHONHASHSEED": seed,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        (tmp_path / f"{name}-{phase}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stderr[-4000:]
    reference = tmp_path / "reference/run"
    for name in ("repeat", "split"):
        actual = tmp_path / name / "run"
        for filename in ("best.pt", "last.pt"):
            left = torch.load(actual / filename, map_location="cpu", weights_only=True)
            right = torch.load(
                reference / filename, map_location="cpu", weights_only=True
            )
            for key in ("model", "text_encoder", "best_epoch", "best_score"):
                _equal(left[key], right[key])
            if filename == "last.pt":
                for key in ("optimizer", "scaler", "rng", "progress"):
                    _equal(left["training_state"][key], right["training_state"][key])
        path = "selected/val/rankings.pt"
        left = torch.load(actual / path, weights_only=True)
        right = torch.load(reference / path, weights_only=True)
        _equal(
            {k: v for k, v in left.items() if isinstance(v, torch.Tensor)},
            {k: v for k, v in right.items() if isinstance(v, torch.Tensor)},
        )
        assert left["sample_ids"] == right["sample_ids"]
        assert left["gallery_ids"] == right["gallery_ids"]
        assert (actual / "history.jsonl").read_bytes() == (
            reference / "history.jsonl"
        ).read_bytes()


@pytest.mark.parametrize(
    "resume", [[], ["--resume"], ["--resume", "runs/trial/last.pt"]]
)
def test_cli_dispatches_explicit_resume(monkeypatch, resume):
    calls = []
    monkeypatch.setattr(training, "train", lambda cfg, **kwargs: calls.append(kwargs))
    main(["train", "--config", "configs/proposed.yaml", *resume])
    assert calls == [
        {"resume": None if not resume else "auto" if len(resume) == 1 else resume[1]}
    ]


def test_relational_mining_filters_actual_pairs_before_using_the_margin():
    # Two single-member roles. An undetected ID, a duplicate and a multi-head
    # crop cannot repair an all-null prediction. Recovery uses clean pairs only.
    ids = {
        "q": ["A", "B"],
        "p": ["A", "B"],
        "p2": ["A", "B"],
        "matched": ["A", "B"],
        "recovered": ["B", "A"],
        "easy": ["A", "B"],
        "unknown": ["A", None],
        "duplicate": ["A", "B", "B"],
        "multi": ["A", "B"],
    }

    def labels(images, width=None, *, supplemental=False):
        rows = [
            ["A", None] if supplemental and i == "multi" else ids[i] for i in images
        ]
        return [r + [None] * (width - len(r)) for r in rows] if width else rows

    targets = list(ids)[1:]
    query = SimpleNamespace(
        membership=torch.eye(2)[None], subjects=torch.ones(1, 2, dtype=torch.bool)
    )
    sample = {
        "query_image_id": "q",
        "subjects": [{"identity_ids": ["A"]}, {"identity_ids": ["B"]}],
    }
    assigned = torch.tensor(
        [[0, 1], [0, 1], [0, 1], [-1, -1], [0, 1], [-1, -1], [-1, -1], [-1, -1]]
    )

    query.fafa = torch.tensor([1.0, 0.0]).expand(1, 2, 2, 2)
    tokens = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.6, 0.8]] + [[1.0, 0.0]] * 4
    )

    def native_targets(indices, width):
        return tokens[indices, None, None].expand(-1, width, 1, -1)

    def pairs(recover):
        return ranking._verified_inversions(
            sample,
            query,
            torch.ones(1, 2, dtype=torch.bool),
            SimpleNamespace(load_ids=labels),
            recover,
            targets,
            2,
            torch.tensor([2.0, 5.0, 2.0, 4.0, 1.0, 8.0, 8.0, 8.0]),
            (assigned >= 0).any(1).float(),
            assigned,
            cache=SimpleNamespace(native_targets=native_targets),
            model=SimpleNamespace(
                fda_k=1, binding_scale=1.0, fine_matching={"missing_penalty": 1.1}
            ),
            image_indices=torch.arange(len(targets)),
            settings={
                "fine_batch_size": 1,
                "pooling": "subject_mean",
                "coverage_weight": 0.04,
            },
        )

    assert pairs(False) == {"p": {"matched": 0.0}}
    # On the predicted route, recovered appears harder than p and easier than
    # p2. Real FDA under the recovered matching reverses both conclusions.
    assert pairs(True) == {
        "p": {"matched": 0.0},
        "p2": {"recovered": pytest.approx(0.6)},
    }


@pytest.mark.parametrize("case", CASE_TYPES)
def test_pair_sampling_uses_drawn_positive_and_preserves_other_draws(case):
    sample = {
        **_sample("s", "q", "p"),
        "positive_image_ids": ["p", "p2"],
        "case_type": case,
    }
    negatives = [f"n{i}" for i in range(60)]
    gallery = ["q", "p", "p2", *negatives, *(f"w{i}" for i in range(100))]
    index = CandidateIndex([sample], gallery, {"s": negatives})
    options = dict(
        semantic_top_quota=2,
        semantic_context_quota=2,
        semantic_hard_fraction=0.5,
        identity_fraction=0.45,
        positives_per_query=1,
    )
    pool = {"semantic": negatives[:16], "semantic_context": negatives[45:49]}

    def draw(seed, enabled):
        rng = torch.Generator().manual_seed(seed)
        result = sample_candidates(
            [sample],
            32,
            rng,
            index=index,
            hard_pools={"s": pool},
            relational_pair_mining=enabled,
            **options,
        )
        return result, rng.get_state()

    for seed in range(8):
        baseline, state = draw(seed, False)
        old = set(baseline.images[0])
        p = next(i for i in ("p", "p2") if i in old)
        other = "p2" if p == "p" else "p"
        available = [i for i in negatives[20:40] if i not in old]
        n1, n2, ignored = available[:3]
        pool["semantic_pairs"] = {p: {n1: 1.0, n2: 2.0}, other: {ignored: 100.0}}
        variant, after = draw(seed, True)
        new = set(variant.images[0])
        assert {n1, n2} <= new and ignored not in new and p in new
        assert new - old == {n1, n2} and len(new) == len(old) == 32
        assert set(negatives[:2]) <= new & old and torch.equal(state, after)
        assert len(variant.relational_pairs) == 2
        pool["semantic_pairs"] = {other: {ignored: 100.0}}
        assert draw(seed, True)[0].images == baseline.images
        # One eligible challenger leaves the second slot to the original H draw.
        pool["semantic_pairs"] = {p: {n1: 1.0}}
        one = draw(seed, True)[0]
        assert n1 in one.images[0] and set(one.images[0]) & set(negatives[45:49])


def test_pair_mining_keeps_verified_negatives_already_in_the_draw():
    sample = _sample("s", "q", "p")
    negatives = [f"n{i}" for i in range(12)]
    index = CandidateIndex([sample], ["q", "p", *negatives], {"s": negatives})
    pool = {"semantic": negatives[:4], "semantic_context": negatives[8:10]}

    def draw(quota):
        rng = torch.Generator().manual_seed(1)
        result = sample_candidates(
            [sample],
            4,
            rng,
            index=index,
            positives_per_query=1,
            identity_fraction=1,
            semantic_hard_fraction=1,
            semantic_top_quota=1,
            semantic_context_quota=quota,
            relational_pair_mining=True,
            hard_pools={"s": pool},
        )
        return result

    original = draw(0).images[0]
    verified = [image for image in original if image not in ("n0", "p")]
    assert len(verified) == 2
    pool["semantic_pairs"] = {"p": dict.fromkeys(verified, 1.0)}
    protected = draw(2)
    assert set(protected.images[0]) == set(original)
    assert (
        len(protected.relational_pairs) == 2 and not protected.semantic_context_ids[0]
    )
    # With one unverified slot, add a new pair while keeping the existing one.
    pool["semantic_pairs"]["p"] = {verified[0]: 0.1, "n11": 2.0}
    improved = draw(2)
    assert set(improved.images[0]) == {"p", "n0", verified[0], "n11"}
    assert (
        improved.semantic_context_ids[0] == {"n11"}
        and len(improved.relational_pairs) == 2
    )


def test_positive_scores_use_the_negative_fusion_population():
    fine = torch.tensor([1.0, 3.0, 200.0])
    coarse = torch.tensor([4.0, 2.0, -10.0])
    reference = torch.tensor([True, True, False])
    fused = ranking.fuse_fine_coarse_scores(fine, coarse, 0.5, reference=reference)
    assert torch.equal(
        fused[:2], ranking.fuse_fine_coarse_scores(fine[:2], coarse[:2], 0.5)
    )
    assert fused.tolist() == [-0.5, 0.5, 191.5]
    # A branch constant on the mined union carries zero weight for the positive too.
    assert (
        ranking.fuse_fine_coarse_scores(
            torch.tensor([1.0, 1.0, 3.0]), coarse, 0.5, reference=reference
        )[2]
        == -6.5
    )


@pytest.mark.parametrize("case", CASE_TYPES)
@pytest.mark.parametrize("rejection", [False, True])
def test_relational_mining_training_and_standalone_replay(
    relational_partial_run, monkeypatch, rejection, case
):
    from rcr.proposed import mining

    cfg, cache, data, sample = relational_partial_run
    _set_query_case(sample, case)
    if case == "INDIVIDUAL":
        data.gt_head_boxes_by_image["n"][0]["identity_id"] = "other"
    for i in range(20):
        name = f"same{i}"
        _add_gallery_image(cache, data, name, "train")
        data.gt_head_boxes_by_image[name] = data.gt_head_boxes_by_image["a"]
    cfg["train"].update(candidates=8)
    cfg["train"]["sampling"].update(
        warmup_epochs=0,
        identity_fraction=0.75,
        semantic_hard_fraction=1.0,
        semantic_context_quota=2,
    )
    cfg["loss"]["context_rejection_weight"] = 0.5 if rejection else 0.0
    cfg["train"]["sampling"]["hard_fraction"] = 0.2 if rejection else 0.0
    cfg["retrieval"]["coarse_beta"] = 0.0
    cfg["retrieval"]["fine_coarse_weight"] = 0.15 if rejection else 0.0
    cfg["model"]["fine_matching"].update(
        selection_threshold=0.0001, identity_threshold=-1.0
    )
    checkpoint = training.train(cfg)
    artifact = json.loads((checkpoint.parent / "hard_negatives.json").read_text())
    pool = artifact["pools"][sample["sample_id"]]
    assert set(pool["semantic_pairs"]["a"]) == {f"same{i}" for i in range(20)}
    assert "q" not in pool["semantic"]
    assert not artifact["context_trained"]
    assert "semantic_context" not in pool and "rejection_context" not in pool
    history = json.loads(
        (checkpoint.parent / "history.jsonl").read_text().splitlines()[0]
    )
    assert (
        history["train_candidate_relational_pairs_used"]
        == history["train_candidate_relational_pairs"]
        > 0
    )

    for name in (
        "load_rcr_data",
        "GalleryCache",
        "check_query_text_config",
        "check_cache_config",
    ):
        monkeypatch.setattr(mining, name, getattr(training, name))
    cfg["checkpoint"] = str(checkpoint)
    # Archived loss weights are irrelevant when replaying a fixed model.
    cfg["loss"]["context_swap_weight"] = 0.2
    # Replay can start from a config whose retrieval weights were calibrated.
    trained_coverage = cfg["retrieval"]["coverage_weight"]
    cfg["retrieval"].update(coverage_weight=0.91, fine_coarse_weight=0.93)
    cfg["output"]["dir"] = str(checkpoint.parent / "audit")
    config = checkpoint.parent / "test-replay.yaml"
    config.write_text(yaml.safe_dump(cfg))
    report = main(["replay-mining", "--config", str(config)])
    saved = json.loads((Path(cfg["output"]["dir"]) / "mining_replay.json").read_text())
    assert saved["retrieval"]["context_weight"] == 0.0
    assert saved["retrieval"]["coverage_weight"] == trained_coverage
    assert saved["retrieval"]["fine_coarse_weight"] == (0.15 if rejection else 0.0)
    assert report == saved["summary"]
    assert report["total_queries"] == report["by_case"][case]["total_queries"] == 1
    assert report["relational_queries"] == int(case == "RELATIONAL")
    assert set(report["by_case"]) == set(CASE_TYPES)
    assert saved["queries"][0]["case_type"] == case
    for key, value in report["by_case"][case].items():
        assert (
            value
            == report[key]
            == sum(group[key] for group in report["by_case"].values())
        )

    assert report["replaceable_queries"] == report["paired_queries_with_pairs"] == 1
    assert report["paired_pairs"] == report["raw_h_pairs"] > 0
    assert list(Path(cfg["output"]["dir"]).iterdir()) == [
        Path(cfg["output"]["dir"]) / "mining_replay.json"
    ]
