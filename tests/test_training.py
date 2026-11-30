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

from rcr.common.config import override_config, validate_training_schedule
from rcr.common.io import sha256_file
from rcr.common.runtime import configure_determinism, resolve_device
from rcr.evaluation.runner import evaluate_run
from rcr.proposed import losses, ranking, retrieve, sampling
from rcr.proposed import train as training
from rcr.proposed.batch import build_batch, build_supervision, prepare_visual_batch
from rcr.proposed.losses import (
    _context_scores,
    compute_loss,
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
    checkpoint = training._train_base(cfg)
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
    best = max(
        evaluated,
        key=lambda row: row["val_checkpoint_score"],
    )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    last = torch.load(
        checkpoint.parent / "last.pt", map_location="cpu", weights_only=True
    )
    assert checkpoint.name == "best.pt"
    assert saved["epoch"] == saved["best_epoch"] == best["epoch"]
    assert last["epoch"] == 3
    assert saved["config"]["retrieval"]["fine_score_mode"] == "linear"
    assert saved["config"]["retrieval"]["context_weight"] == 0.23
    selected = yaml.safe_load((checkpoint.parent / "selected.yaml").read_text())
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
    cache_path = Path(cfg["cache"]["supervision_cache"])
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
    path = training._train_base(cfg)
    assert steps == [True] * warmup + [False, False]
    assert mining == [warmup, warmup + 1]
    assert torch.load(path, weights_only=True)["binding_shared"] is False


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
    checkpoint = training._train_base(cfg)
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
    cfg["candidate_ks"] = [1]
    checkpoint = training._train_base(cfg)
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
        training._train_base(cfg)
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
    cfg["train"].update(epochs=2, context_warmup_epochs=0)
    cfg["retrieval"]["top_m"] = 3
    data = training.load_rcr_data(None)
    _add_gallery_image(cache, data, "vx", "val")
    retrieve_rankings = training.retrieve_rankings
    calls = []

    def controlled(*args, **kwargs):
        calls.append(kwargs["fine_coarse_weight"])
        source = retrieve_rankings(*args, **kwargs)
        context = [5.6, 6.2, 1.6] if len(calls) == 1 else [6.2, 5.6, 1.6]
        return _fusion_example(source, context)

    monkeypatch.setattr(training, "retrieve_rankings", controlled)
    checkpoint = training._train_base(cfg)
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
    assert best["binding_shared"] is False and last["binding_shared"] is False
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
        training._train_base(cfg)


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


def test_training_logs_replaced_and_verified_context_negatives(tiny_training_run):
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
    )
    cfg["model"]["fine_matching"].update(
        selection_threshold=0.0001, background_logit=-20, identity_threshold=-1
    )
    directory = training._train_base(cfg).parent
    pool = json.loads((directory / "hard_negatives.json").read_text())["pools"]["train"]
    assert set(pool["semantic_context"]) == set(pool["semantic"])
    history = [
        json.loads(s) for s in (directory / "history.jsonl").read_text().splitlines()
    ]
    selected = sum(row["train_candidate_semantic_context"] for row in history)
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
    cache.persons[:, 0, 0] = torch.arange(6)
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
        ids = (scene if scene is not None else args[0])[:, 0, 0].long()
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


@pytest.mark.parametrize("variant", ["both", "semantic", "rejection"])
def test_train_runs_mining_and_validation_after_warmup(
    tiny_training_run, monkeypatch, variant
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
    checkpoint = training._train_base(cfg)
    history = [
        json.loads(s)
        for s in (checkpoint.parent / "history.jsonl").read_text().splitlines()
    ]
    assert len(observed) == 2
    assert len(hinge_calls) == (2 if rejection_weight else 0)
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


@pytest.mark.parametrize("weight,temperature", [(0.1, 0.1), (0.2, 0.15), (0.0, 0.1)])
@pytest.mark.parametrize("covered", ["both", "positive_only", "hard_only", "unmined"])
def test_context_hinge_reuses_scores_and_detaches_binding_and_coverage(
    objective_batch, monkeypatch, weight, temperature, covered
):
    model, batch = objective_batch
    # Only one of two annotated members is visible in a clean reference crop.
    # Predicted partial pairs are valid, while full correspondence recovery is not.
    batch["context_required_member_counts"].fill_(2)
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
        return context, coverage, binding, torch.zeros(1, 3, 1, dtype=torch.long)

    monkeypatch.setattr(losses, "_context_scores", score)
    value, parts = compute_loss(
        model,
        batch,
        (2, 2),
        **{
            **_only_loss("context"),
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
    rejection = rejection_hinge_loss(
        (model.binding_scale * binding + 0.07 * coverage).detach(),
        weight * raw_context,
        batch["positive_mask"],
        rejection_valid,
        temperature,
    )
    torch.testing.assert_close(parts["context_semantic"], semantic)
    torch.testing.assert_close(parts["context_rejection"], rejection)
    torch.testing.assert_close(total, semantic + 0.5 * rejection)
    assert not binding.requires_grad
    assert parts["context_fda_error"].item() == 1


@pytest.mark.parametrize("corruption", ["incorrect_id", "unknown_id", "multi_head"])
def test_verified_members_filter_only_semantic_loss_and_log_pair_counts(
    objective_batch, monkeypatch, corruption
):
    model, batch = objective_batch
    roles = torch.tensor([[[1, 1, 0, 0], [0, 0, 1, 0]]] * 2).bool()
    memberships = roles.clone()
    memberships[1, 0, 3] = True  # Selected bystander influences the query tokens.
    query = SimpleNamespace(
        logits=memberships.float(),
        identity=torch.ones(2, 4, 8),
        membership=memberships.float(),
        subjects=torch.ones(2, 2, dtype=torch.bool),
    )
    monkeypatch.setattr(model, "encode_query", lambda *args, **kwargs: query)
    raw = torch.tensor([[0.4, 0.6, 0.2, 0.3, 1.0, 1.2]] * 2, requires_grad=True)
    # The third negative adds a real, unverified match to an otherwise clean subset.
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
    # Isolate verification of the predicted route; the recovery tests below
    # exercise annotation-driven routes and their independent completeness gate.
    monkeypatch.setattr(
        losses,
        "_recovered_context_members",
        lambda *args, **kwargs: (
            torch.zeros_like(query.membership),
            torch.full_like(assignment, -1),
            torch.zeros(2, 6, dtype=torch.bool),
        ),
    )
    multi_head = torch.zeros(2, 6, 4, dtype=torch.bool)
    multi_head[0, 4, 1] = corruption == "multi_head"
    target_labels = torch.tensor([[[0, 1, 2, 3]] * 5 + [[-1] * 4]] * 2)
    target_labels[0, 4, 1] = {"incorrect_id": 3, "unknown_id": -1, "multi_head": 1}[
        corruption
    ]
    batch.update(
        query_person_mask=torch.ones(2, 4, dtype=torch.bool),
        target_mask=torch.ones(2, 6, 4, dtype=torch.bool),
        target_boxes=torch.tensor(
            [[0.0, 0, 0.2, 1], [0.3, 0, 0.5, 1], [0.6, 0, 0.8, 1], [0.9, 0, 1, 1]]
        )[None, None].expand(2, 6, -1, -1),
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
    }
    filtered, after = compute_loss(model, batch, (2, 2), **settings)
    expected = torch.nn.functional.softplus(raw[0, 2:4] - raw[0, :2]).mean()
    torch.testing.assert_close(after["context_semantic"], expected)
    assert after["context_active_fraction"] == 0.5
    filtered_grad = torch.autograd.grad(filtered, raw)[0]
    assert (filtered_grad[:, 5] > 0).all()
    assert (filtered_grad[:, 4] == 0).all()

    assert after["semantic_context_used"].item() == 2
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


@pytest.mark.parametrize(
    "owners",
    [[[0]], [[0, 1]], [[0], [1, 2]], [[0, 1], [2]]],
    ids=["individual", "group", "dual", "relational"],
)
def test_verified_context_requires_clean_reference_and_target_for_every_subject(owners):
    k = sum(map(len, owners))
    membership = torch.zeros(1, len(owners), k, dtype=torch.bool)
    for role, people in enumerate(owners):
        membership[0, role, people] = True
    query = SimpleNamespace(membership=membership.float(), subjects=membership.any(-1))
    ids = torch.arange(k)[None]
    assignments = ids[:, None].repeat(1, 2, 1)
    valid = torch.ones(1, 2, dtype=torch.bool)
    pairs = torch.tensor([[[False, True], [False, False]]])
    batch = dict(
        query_identity_labels=ids,
        grounding_targets=membership,
        context_required_member_counts=membership.sum(-1),
        context_query_multi_head_crops=torch.zeros_like(ids, dtype=torch.bool),
        context_target_identity_labels=assignments.clone(),
        context_target_multi_head_crops=torch.zeros_like(assignments, dtype=torch.bool),
    )

    def verified():
        return losses._verified_context_pairs(query, batch, assignments, valid, pairs)[
            0
        ]

    assert torch.equal(verified(), pairs)
    batch["context_query_multi_head_crops"][0, 0] = True
    assert not verified().any()
    batch["context_query_multi_head_crops"].zero_()
    batch["context_target_multi_head_crops"][0, 1, 0] = True
    assert not verified().any()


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
        "target_boxes": torch.tensor(
            [[0.0, 0, 0.2, 1], [0.4, 0, 0.6, 1], [0.8, 0, 1, 1]]
        )[None, None].expand(1, 2, -1, -1),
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
    batch["target_boxes"] = batch["target_boxes"][..., :0, :]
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
        "context_rejection_weight": 0.5,
        "context_batch_size": 1,
    }
    query = _encode(model, batch)
    predicted = _context_scores(model, query, batch, (2, 2), 1)
    total, after = compute_loss(model, batch, (2, 2), **settings)
    assert after["context_semantic"] > 0 and after["context_active_fraction"] == 1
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


def test_context_schedule_warms_up_then_enables_semantic_and_rejection(
    tiny_training_run, monkeypatch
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
    assert cfg["retrieval"]["coverage_weight"] == 0.04
    assert cfg["retrieval"]["context_weight"] == 0.1
    assert cfg["train"]["sampling"]["partial_id_quota"] == 6
    assert cfg["train"]["sampling"]["rejection_mining_context_weight"] == 0.005
    compute, mine = training.compute_loss, training.mine_hard_negatives
    schedule, mining = [], []

    def observe(*args, **settings):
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
    checkpoint = training._train_base(cfg)
    assert schedule == ([(0.0, 0.0)] * 4 + [(1.0, 0.0)] * 2 + [(1.0, 0.5)] * 14)
    assert mining == [(epoch, 0.005) for epoch in (7, 11, 15, 19)]
    history = [
        json.loads(s)
        for s in (checkpoint.parent / "history.jsonl").read_text().splitlines()
    ]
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
    training._train_base(cfg)
    assert weights == [0, 0, 0.005]
    assert ["rejection_context" in pool for pool in pools] == [False, False, True]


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
        training._train_base(cfg)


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
        "matching_seed",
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
    reference = training._train_base(reference_cfg)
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
            training._train_base(cfg)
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
            elif fault == "matching_seed":
                write_json = training.write_json

                def fail_seed(path, value):
                    write_json(path, value)
                    if Path(path).name == "matching_seed.json":
                        raise RuntimeError("injected interruption")

                interrupted.setattr(training, "write_json", fail_seed)
            else:
                save_selection = training.save_selection

                def fail_selection(*args, **kwargs):
                    save_selection(*args, **kwargs)
                    raise RuntimeError("injected interruption")

                interrupted.setattr(training, "save_selection", fail_selection)
            if fault == "before_joint_step":
                training._train_base(cfg)
            else:
                with pytest.raises(RuntimeError, match="injected interruption"):
                    training._train_base(cfg)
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
            "selection": 3,
            "matching_seed": 6,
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
    if fault in ("validation", "selection", "matching_seed"):
        assert state["progress"]["phase"] == "validation"
    observations[:] = observations[:saved_step]
    resumed = training._train_base(cfg, resume="auto")
    last = torch.load(output / "last.pt", weights_only=True)
    best = torch.load(resumed, weights_only=True)
    for key in (
        "model",
        "text_encoder",
        "best_epoch",
        "best_score",
        "state_supervised_pairs",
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
    assert training._train_base(cfg, resume="auto") == resumed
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
    cfg["loss"]["context_rejection_weight"] = 0.5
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
        assert kwargs["rejection_mining_context_weight"] == 0.005
        mining.append(len(batches))
        return {
            row["sample_id"]: {
                "semantic": [f"same{i}" for i in range(16)],
                "identity": [i for j in range(16) for i in (f"part{j}", f"zero{j}")],
                "rejection_context": ["part0", "zero0"],
            }
            for row in rows
        }

    monkeypatch.setattr(training, "build_batch", observe_batch)
    monkeypatch.setattr(training, "mine_hard_negatives", mine)
    reference_cfg = deepcopy(cfg)
    reference_cfg["train"]["prefetch_batches"] = 0
    reference_cfg["output"]["dir"] += "-reference"
    reference_path = training._train_base(reference_cfg)
    reference = torch.load(reference_path, weights_only=True)
    expected_batches = list(batches)
    expected_mining = list(mining)
    batches.clear()
    mining.clear()
    compute = training.compute_loss

    def stop(*args, **kwargs):
        result = compute(*args, **kwargs)
        if len(batches) == 5:
            signal.raise_signal(signal.SIGTERM)
        return result

    with monkeypatch.context() as interrupted:
        interrupted.setattr(training, "compute_loss", stop)
        training._train_base(cfg)
    output = Path(cfg["output"]["dir"])
    pending = torch.load(output / "last.pt", weights_only=True)["training_state"][
        "progress"
    ]
    assert pending["phase"] == "train" and pending["next_batch"] == 2
    assert pending["hard_pools"]["train"]["rejection_context"] == ["part0", "zero0"]
    assert pending["candidate_totals"]["candidate_rejection_context"] == 2
    assert mining == [3]
    resumed_path = training._train_base(cfg, resume="auto")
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
    assert [row["train_candidate_rejection_context"] for row in logs] == [0, 3, 3, 3]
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
    serial_path = training._train_base(serial_cfg)
    serial = torch.load(serial_path, weights_only=True)
    cfg["train"]["prefetch_batches"] = 1
    prefetched_path = training._train_base(cfg)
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
        training._train_base(cfg, resume="auto")
    assert sha256_file(path) == digest
    assert list(output.iterdir()) == [path]


def test_shared_binding_checkpoint_cannot_resume(tiny_training_run, monkeypatch):
    cfg, _, _, _ = tiny_training_run
    cfg["train"]["epochs"] = 2
    _pause(cfg, monkeypatch)
    path = Path(cfg["output"]["dir"]) / "last.pt"
    saved = torch.load(path, weights_only=True)
    saved["architecture_version"] = "fafa-aligned-pair-cls-v4"
    torch.save(saved, path)
    digest = sha256_file(path)
    with pytest.raises(ValueError, match="resume requires the same architecture"):
        training._train_base(cfg, resume="auto")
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
        training._train_base(cfg, resume="auto")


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
        training._train_base(cfg, resume="auto")
    assert [sha256_file(path) for path in paths] == digests


@pytest.mark.parametrize(
    "key,value",
    [
        ("train.sampling.partial_id_quota", 7),
        ("train.sampling.rejection_mining_context_weight", 0.006),
        ("model.context_person_tokens", False),
        ("model.fine_matching.identity_threshold", 0.3),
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
    with pytest.raises(ValueError, match="config"):
        training._train_base(cfg, resume="auto")
    assert sha256_file(path) == digest
    with pytest.raises(FileExistsError, match="new output.dir"):
        training._train_base(cfg)


def test_resume_accepts_changed_checkpoint_cadence(tiny_training_run, monkeypatch):
    cfg, _, _, _ = tiny_training_run
    cfg["train"]["epochs"] = 2
    _pause(cfg, monkeypatch)
    cfg.setdefault("checkpointing", {})["every_steps"] = 1
    checkpoint = training._train_base(cfg, resume="auto")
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
    from rcr.common.config import load_config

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
    training._train_base(cfg, resume='auto' if phase == 'resume' else None)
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
        {
            "resume": None if not resume else "auto" if len(resume) == 1 else resume[1],
            "init_checkpoint": None,
        }
    ]


# Dedicated fine matching: actual assignment decisions, label safety and gradients.


def _structured_case(scores, correct, absent, *, rows=None, valid=None, weights=None):
    from rcr.proposed.matching import structured_matching_loss

    scores = torch.tensor(scores, dtype=torch.float32).reshape(1, 1, len(absent), -1)
    scores.requires_grad_()
    q, t = scores.shape[-2:]
    good = torch.tensor(correct, dtype=torch.bool).reshape(1, 1, q, t)
    rows = (
        torch.ones(1, 1, q, dtype=torch.bool)
        if rows is None
        else torch.tensor(rows).bool().reshape(1, 1, q)
    )
    valid = (
        torch.ones(1, 1, t, dtype=torch.bool)
        if valid is None
        else torch.tensor(valid).bool().reshape(1, 1, t)
    )
    weights = (
        torch.ones(1, q)
        if weights is None
        else torch.tensor(weights).float().reshape(1, q)
    )
    value, metrics = structured_matching_loss(
        scores,
        weights,
        rows,
        good,
        torch.tensor(absent, dtype=torch.bool).reshape(1, 1, q),
        valid,
    )
    return scores, value, metrics


def test_structured_matching_learns_false_real_rejection_and_below_threshold_truth():
    false_real, rejection, absent = _structured_case([[0.6]], [[False]], [True])
    assert rejection.item() == pytest.approx(0.5)
    assert absent["matching_absent_false_real"] == 1
    rejection.backward()
    assert false_real.grad.item() > 0

    missed, recovery, present = _structured_case([[0.1]], [[True]], [False])
    assert recovery.item() == pytest.approx(0.2)
    assert present["matching_present_false_null"] == 1
    recovery.backward()
    assert missed.grad.item() < 0


def test_structured_matching_resolves_global_competition_instead_of_row_argmax():
    scores, value, metrics = _structured_case(
        [[0.7, 0.8], [0.1, 0.75]], [[True, False], [False, True]], [False, False]
    )
    # Independent row maxima collide at column 1, but the correct joint solution
    # has the largest total utility with a margin over all incorrect assignments.
    assert scores.argmax(-1).flatten().tolist() == [1, 1]
    assert value.item() == pytest.approx(0.0, abs=1e-7)
    assert metrics["matching_present_correct"] == 2
    assert metrics["matching_exact_pairs"] == 1

    scores, value, metrics = _structured_case(
        [[0.45, 0.8], [0.1, 0.2]], [[True, False], [False, True]], [False, False]
    )
    assert value.item() > 0
    value.backward()
    assert scores.grad[0, 0, 0, 1] > 0
    assert scores.grad[0, 0, 0, 0] < 0
    assert scores.grad[0, 0, 1, 1] < 0


def test_structured_matching_accepts_equivalent_truth_and_masks_unknowns():
    scores, value, metrics = _structured_case(
        [[0.8, 0.9, float("nan")], [float("nan")] * 3],
        [[True, True, False], [False] * 3],
        [False, False],
        rows=[True, False],
        valid=[True, True, False],
    )
    assert value.item() == 0
    assert metrics["matching_supervised_rows"] == 1
    assert metrics["matching_present_correct"] == 1
    value.backward()
    assert torch.isfinite(scores.grad).all()
    assert not scores.grad[0, 0, 1].any()
    assert not scores.grad[..., 2].any()


def test_structured_matching_rejects_infeasible_teacher_and_preserves_null_ties():
    with pytest.raises(ValueError, match="no feasible assignment"):
        _structured_case([[0.8], [0.9]], [[True], [True]], [False, False])
    _, _, metrics = _structured_case([[0.2]], [[False]], [True])
    assert metrics["matching_absent_correct_null"] == 1
    assert metrics["matching_absent_false_real"] == 0


def test_matching_loss_ignores_pairs_without_observable_competition():
    from rcr.proposed.matching import structured_matching_loss

    scores = torch.tensor([0.7, float("nan")]).reshape(1, 2, 1, 1).requires_grad_()
    rows = torch.ones(1, 2, 1, dtype=torch.bool)
    known = torch.tensor([True, False]).reshape(1, 2, 1)
    value, metrics = structured_matching_loss(
        scores, torch.ones(1, 1), rows, torch.zeros_like(scores).bool(), rows, known
    )
    assert value.item() == pytest.approx(0.6)
    assert metrics["matching_absent_correct_null"] == 0
    assert metrics["matching_absent_false_real"] == metrics["matching_absent_rows"] == 1
    assert metrics["matching_rows_without_known_targets"] == 1
    assert metrics["matching_supervised_pairs"] == 1
    value.backward()
    assert scores.grad.flatten().tolist() == [1.0, 0.0]

    _, empty, metrics = _structured_case(
        [[float("nan")]], [[False]], [True], valid=[False]
    )
    assert empty.item() == 0 and empty.requires_grad
    assert metrics["matching_exact_pairs"] == metrics["matching_trainable_rows"] == 0


def test_matching_teacher_verifies_surviving_crops_and_annotation_completeness():
    from rcr.proposed.batch import prepare_matching_batch
    from rcr.proposed.supervision import TrainSupervision
    from tests.helpers import TinyCache

    cache = TinyCache()
    cache.persons = cache.persons.expand(-1, 2, -1).clone()
    cache.mask = torch.ones(len(cache.image_ids), 2, dtype=torch.bool)
    cache.boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.2, 0.0, 10.0, 10.0]]).repeat(
        len(cache.image_ids), 1, 1
    )
    cache.boxes[cache.by_id["q"], 1] += 20

    def head(identity, x=5.02):
        return {"identity_id": identity, "x": x, "y": 0.9, "width": 0.2, "height": 0.2}

    heads = {
        "q": [head("A")],
        "a": [head("A"), head(None, x=30)],
        "n": [head("B")],
        "va": [head("A"), head("B", x=6)],
        "vn": [],
    }
    data = SimpleNamespace(
        gallery_ids=cache.image_ids,
        images_by_id={
            image: {"path": f"{'train' if image in heads else 'val'}/{image}.jpg"}
            for image in cache.image_ids
        },
        gt_head_boxes_by_image=heads,
    )
    sample = _sample("train", "q", "a")
    sample["subjects"][0]["identity_ids"] = ["A"]
    supervision = TrainSupervision(data, cache)
    assert supervision.load_ids(["a"], supplemental=True) == [[None, "A"]]
    images = [["a", "n", "va", "vn"]]
    batch = prepare_matching_batch([sample], images, cache, supervision=supervision)
    assert batch["matching_row_mask"][0, :, 0].tolist() == [True, True, False, False]
    assert batch["matching_absent"][0, :, 0].tolist() == [False, True, False, False]
    assert batch["matching_good_edges"][0, 0, 0].tolist() == [True, False]
    assert batch["matching_supervision_counts"]["matching_unverified_present_rows"] == 1
    assert batch["matching_supervision_counts"]["matching_unverified_absent_rows"] == 1
    assert batch["matching_supervision_counts"]["matching_suppressed_target_crops"] == 4
    assert not batch["matching_target_mask"][0, 2:].any()

    for unknown in (None, "", "   "):
        heads["n"] = [head("B", x=30), head(unknown)]
        supervision = TrainSupervision(data, cache)
        missing = prepare_matching_batch(
            [sample], [["n"]], cache, supervision=supervision
        )
        assert not missing["matching_row_mask"].any()
        assert not missing["matching_target_mask"].any()
        assert (
            missing["matching_supervision_counts"]["matching_unverified_absent_rows"]
            == 1
        )
    with pytest.raises(ValueError, match="only read train"):
        prepare_matching_batch([sample], [["vq"]], cache, supervision=supervision)


def test_matching_loss_updates_only_copied_head_and_keeps_coarse_features_exact():
    from rcr.proposed.losses import compute_matching_loss

    torch.manual_seed(29)
    model = training.RCRModel(dim=8, identity_dim=6, num_heads=2, dropout=0.5).eval()
    model.requires_grad_(False)
    model.initialize_matching_head()
    model.matching_head.requires_grad_(True)
    people = torch.randn(1, 2, 8)
    target = torch.randn(1, 1, 2, 8)
    baseline = model.encode_identity(people).detach().clone()
    frozen = {
        name: tensor.clone()
        for name, tensor in model.state_dict().items()
        if not name.startswith("matching_head.")
    }
    batch = {
        "query_persons": people,
        "query_person_mask": torch.ones(1, 2, dtype=torch.bool),
        "target_persons": target,
        "target_mask": torch.ones(1, 1, 2, dtype=torch.bool),
        "matching_query_weights": torch.ones(1, 2),
        "matching_row_mask": torch.ones(1, 1, 2, dtype=torch.bool),
        "matching_good_edges": torch.eye(2, dtype=torch.bool).reshape(1, 1, 2, 2),
        "matching_absent": torch.zeros(1, 1, 2, dtype=torch.bool),
        "matching_target_mask": torch.ones(1, 1, 2, dtype=torch.bool),
    }
    optimizer = torch.optim.SGD(model.matching_head.parameters(), lr=0.1)
    value, metrics = compute_matching_loss(model, batch, margin=0.8)
    assert metrics["matching_present_rows"] == 2 and value > 0
    value.backward()
    assert _has_gradient(model.matching_head)
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith("matching_head.")
    )
    optimizer.step()
    torch.testing.assert_close(model.encode_identity(people), baseline, rtol=0, atol=0)
    for name, expected in frozen.items():
        torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)


def _validation_quality(selection, score):
    """Control checkpoint publication while retaining the real retrieval flow."""
    values = {"full_map": score, "macro_full_map": score, "checkpoint_score": score}
    selection.metrics["overall"].update(values)
    for row in selection.metrics["by_case"].values():
        row["full_map"] = score
    selection.best.update(values)
    return selection


def test_public_training_runs_base_then_matching_with_frozen_source(
    tiny_training_run, monkeypatch
):
    cfg, _, _, _ = tiny_training_run
    cfg["train"].update(epochs=2, context_warmup_epochs=1, matching_epochs=2)
    cfg["wandb"]["enabled"] = False
    # Torch 2.2 exposes GradScaler only in the legacy CUDA namespace.
    monkeypatch.delattr(torch.amp, "GradScaler", raising=False)
    evaluate = training._evaluate

    def prefer_warmup(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        if args[8]["train"].get("stage") == "base":
            return _validation_quality(result, 1.0 if args[9] == 1 else 0.25)
        return result

    monkeypatch.setattr(training, "_evaluate", prefer_warmup)
    result = training.train(cfg)
    output = Path(cfg["output"]["dir"])
    assert result == output / "best.pt"
    base = torch.load(output / "base/best.pt", weights_only=True)
    assert base["best_epoch"] == 1 and base["binding_shared"] is True
    seed = torch.load(output / "base/matching_seed.pt", weights_only=True)
    assert seed["best_epoch"] == 2 and seed["binding_shared"] is False
    last = torch.load(output / "last.pt", weights_only=True)
    saved = torch.load(result, weights_only=True)
    assert last["config"]["train"]["stage"] == "matching"
    assert last["training_state"]["progress"]["epoch"] == 2
    assert [row["epoch"] for row in last["training_state"]["progress"]["history"]] == [
        1,
        2,
    ]
    assert saved["best_epoch"] in (0, 1, 2)
    assert (output / "matching_baseline.json").is_file()
    assert last["config"]["retrieval"]["context_weight"] == seed["best_context_weight"]
    assert last["config"]["matching_initialization"]["checkpoint"] == str(
        (output / "base/matching_seed.pt").resolve()
    )
    for name, tensor in seed["model"].items():
        if not name.startswith("matching_head."):
            torch.testing.assert_close(last["model"][name], tensor, rtol=0, atol=0)
    _equal(last["text_encoder"], seed["text_encoder"])
    history = last["training_state"]["progress"]["history"]
    assert all(row["train_matching_trainable_rows"] > 0 for row in history)


@pytest.mark.parametrize(
    "legacy,use_lora", [(False, False), (True, False), (True, True)]
)
def test_matching_warm_start_and_resume_are_exact_after_consumed_batch(
    tiny_training_run, monkeypatch, legacy, use_lora
):
    cfg, _, _, _ = tiny_training_run
    if use_lora:
        _enable_text_lora(cfg, monkeypatch)
    data = training.load_rcr_data()
    duplicate = {**deepcopy(data.samples_by_id["train"]), "sample_id": "train-second"}
    data.samples.append(duplicate)
    data.samples_by_id[duplicate["sample_id"]] = duplicate
    data.splits["train"].append(duplicate["sample_id"])
    cfg["train"]["matching_epochs"] = 2
    cfg["wandb"]["enabled"] = False
    cfg["checkpointing"] = {"every_steps": 1}
    source_cfg = deepcopy(cfg)
    source_cfg["output"]["dir"] += "-source"
    source = training._train_base(source_cfg)
    source_text = torch.load(source, weights_only=True)["text_encoder"]
    if use_lora:
        assert any(
            tensor.abs().sum() > 0
            for name, tensor in source_text["lora"]["weights"].items()
            if name.endswith("lora_b")
        )
    if legacy:
        saved = torch.load(source, weights_only=True)
        saved["architecture_version"] = "fafa-aligned-pair-cls-v6"
        saved["model"] = {
            name: value
            for name, value in saved["model"].items()
            if not name.startswith("matching_head.")
        }
        torch.save(saved, source)
    reference_cfg = deepcopy(cfg)
    reference_cfg["output"]["dir"] += "-reference"
    expected_path = training.train(reference_cfg, init_checkpoint=source)
    expected = torch.load(expected_path.parent / "last.pt", weights_only=True)
    original = training.compute_matching_loss
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("matching fixture interruption")
        return original(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(training, "compute_matching_loss", interrupted)
        with pytest.raises(RuntimeError, match="fixture interruption"):
            training.train(cfg, init_checkpoint=source)
    partial = torch.load(Path(cfg["output"]["dir"]) / "last.pt", weights_only=True)
    assert partial["training_state"]["progress"]["phase"] == "train"
    assert partial["training_state"]["progress"]["next_batch"] == 1
    assert partial["training_state"]["progress"]["global_step"] == 1
    resumed_path = training.train(cfg, resume="auto")
    actual = torch.load(resumed_path.parent / "last.pt", weights_only=True)
    _equal(actual["model"], expected["model"])
    _equal(actual["text_encoder"], expected["text_encoder"])
    _equal(actual["text_encoder"], source_text)
    for key in ("optimizer", "scaler", "rng"):
        _equal(actual["training_state"][key], expected["training_state"][key])
    _equal(
        actual["training_state"]["progress"]["history"],
        expected["training_state"]["progress"]["history"],
    )
    assert training.train(cfg, resume="auto") == resumed_path


@pytest.mark.parametrize(
    "fault",
    [
        "initial",
        "baseline_selection",
        "baseline_committed",
        "pending_validation",
        "selection",
    ],
)
def test_matching_resume_replays_only_uncommitted_boundaries(
    tiny_training_run, monkeypatch, fault
):
    cfg, _, _, _ = tiny_training_run
    cfg["train"]["matching_epochs"] = 2
    cfg["wandb"]["enabled"] = False
    source_cfg = deepcopy(cfg)
    source_cfg["output"]["dir"] += "-source"
    source = training._train_base(source_cfg)
    evaluate = training._evaluate
    retrieval = training.retrieve_rankings
    retrieval_calls = []

    def improve(*args, **kwargs):
        return _validation_quality(evaluate(*args, **kwargs), 0.2 + 0.2 * args[9])

    def counted_retrieval(*args, **kwargs):
        retrieval_calls.append(None)
        return retrieval(*args, **kwargs)

    monkeypatch.setattr(training, "_evaluate", improve)
    monkeypatch.setattr(training, "retrieve_rankings", counted_retrieval)
    reference_cfg = deepcopy(cfg)
    reference_cfg["output"]["dir"] += "-reference"
    reference = training.train(reference_cfg, init_checkpoint=source)
    expected = torch.load(reference.parent / "last.pt", weights_only=True)
    expected_best = torch.load(reference, weights_only=True)
    assert len(retrieval_calls) == 3
    retrieval_calls.clear()
    output = Path(cfg["output"]["dir"])
    save = training.save_torch
    select = training.save_selection
    fired = []

    def interrupted_save(saved, path):
        save(saved, path)
        path = Path(path)
        stop = (
            (fault == "initial" and path == output / "last.pt")
            or (
                fault == "baseline_committed"
                and path == output / "last.pt"
                and saved["best_epoch"] == 0
            )
            or (
                fault == "pending_validation"
                and path == output / "evaluation/epoch_001/pending_validation.pt"
            )
        )
        if stop:
            fired.append(None)
            raise RuntimeError("matching publication interruption")

    def interrupted_selection(*args, **kwargs):
        select(*args, **kwargs)
        epoch = 0 if fault == "baseline_selection" else 1
        if fault in ("baseline_selection", "selection") and kwargs["epoch"] == epoch:
            fired.append(None)
            raise RuntimeError("matching publication interruption")

    with monkeypatch.context() as context:
        context.setattr(training, "save_torch", interrupted_save)
        context.setattr(training, "save_selection", interrupted_selection)
        with pytest.raises(RuntimeError, match="publication interruption"):
            training.train(cfg, init_checkpoint=source)
    assert len(fired) == 1
    partial = torch.load(output / "last.pt", weights_only=True)
    progress = partial["training_state"]["progress"]
    assert progress["epoch"] == (
        1 if fault in ("pending_validation", "selection") else 0
    )
    if fault == "baseline_committed":
        assert progress["best"]["epoch"] == 0
    resumed = training.train(cfg, resume="auto")
    actual = torch.load(output / "last.pt", weights_only=True)
    actual_best = torch.load(resumed, weights_only=True)
    for key in ("model", "text_encoder", "best_epoch", "best_score"):
        _equal(actual[key], expected[key])
        _equal(actual_best[key], expected_best[key])
    for key in ("optimizer", "scaler", "rng", "progress"):
        _equal(actual["training_state"][key], expected["training_state"][key])
    assert len(retrieval_calls) == 3
    assert not list((output / "evaluation").rglob("pending_validation.pt"))


def test_public_resume_advances_after_interrupted_final_base_checkpoint(
    tiny_training_run, monkeypatch
):
    cfg, _, _, _ = tiny_training_run
    cfg["train"]["matching_epochs"] = 1
    cfg["wandb"]["enabled"] = False
    output = Path(cfg["output"]["dir"])
    compute = training.compute_loss

    def stop_after_last_base_batch(*args, **kwargs):
        result = compute(*args, **kwargs)
        signal.raise_signal(signal.SIGTERM)
        return result

    # Stop first at the durable validation boundary, then finish validation while
    # a second signal arrives at selection. The base is complete but interrupted.
    with monkeypatch.context() as context:
        context.setattr(training, "compute_loss", stop_after_last_base_batch)
        training.train(cfg)
    select = training.save_selection

    def stop_after_selection(*args, **kwargs):
        select(*args, **kwargs)
        signal.raise_signal(signal.SIGTERM)

    with monkeypatch.context() as context:
        context.setattr(training, "save_selection", stop_after_selection)
        stopped = training.train(cfg, resume="auto")
    assert stopped == output / "base/best.pt"
    status = json.loads((output / "base/training_status.json").read_text())
    assert status["complete"] is True and status["reason"] == "interrupted"
    assert not (output / "last.pt").exists()
    result = training.train(cfg, resume="auto")
    assert result == output / "best.pt"
    last = torch.load(output / "last.pt", weights_only=True)
    assert last["config"]["train"]["stage"] == "matching"
    assert last["training_state"]["progress"]["epoch"] == 1


@pytest.mark.parametrize("winning_epoch", [0, 2])
def test_matching_calibrates_epoch_zero_and_respects_cadence_and_winner(
    tiny_training_run, monkeypatch, winning_epoch
):
    cfg, cache, _, _ = tiny_training_run
    cfg["wandb"]["enabled"] = False
    cfg["retrieval"]["top_m"] = 3
    data = training.load_rcr_data()
    _add_gallery_image(cache, data, "vx", "val")
    source_cfg = deepcopy(cfg)
    source_cfg["output"]["dir"] += "-source"
    source = training._train_base(source_cfg)
    cfg["train"]["matching_epochs"] = 3
    cfg["evaluation"]["every_epochs"] = 2
    retrieve_rankings = training.retrieve_rankings
    calls = []

    def controlled(*args, **kwargs):
        calls.append(kwargs["fine_coarse_weight"])
        output = retrieve_rankings(*args, **kwargs)
        contexts = (
            [[5.6, 6.2, 1.6], [0.0, 8.0, 1.6], [0.0, 8.0, 1.6]]
            if winning_epoch == 0
            else [[0.0, 8.0, 1.6], [5.6, 6.2, 1.6], [6.2, 5.6, 1.6]]
        )
        return _fusion_example(output, contexts[len(calls) - 1])

    monkeypatch.setattr(training, "retrieve_rankings", controlled)
    best_path = training.train(cfg, init_checkpoint=source)
    output = best_path.parent
    best = torch.load(best_path, weights_only=True)
    last = torch.load(output / "last.pt", weights_only=True)
    baseline = json.loads((output / "matching_baseline.json").read_text())
    selected = yaml.safe_load((output / "selected.yaml").read_text())
    metadata = json.loads((output / "selected/val/run.json").read_text())
    history = last["training_state"]["progress"]["history"]
    assert calls == [0.15, 0.15, 0.15]
    assert baseline["calibration_candidates"] == 4
    assert (baseline["checkpoint_score"] == 1.0) == (winning_epoch == 0)
    assert "val_checkpoint_score" not in history[0]
    assert [row["epoch"] for row in history if "val_checkpoint_score" in row] == [2, 3]
    assert [row["val_fine_coarse_weight"] for row in history[1:]] == (
        [0.2, 0.2] if winning_epoch == 0 else [0.25, 0.15]
    )
    assert best["best_epoch"] == last["best_epoch"] == winning_epoch
    assert best["best_fine_coarse_weight"] == last["best_fine_coarse_weight"] == 0.25
    assert best["validation"]["fine_coarse_weight"] == 0.25
    assert best["config"]["retrieval"]["fine_coarse_weight"] == 0.15
    assert best["config"]["evaluation"] == cfg["evaluation"]
    assert selected["retrieval"]["fine_coarse_weight"] == 0.25
    assert selected["selected_retrieval"]["fine_coarse_weight"] == 0.25
    assert metadata["fine_coarse_weight"] == 0.25
    assert metadata["retrieval"]["fine_coarse_weight"] == 0.25
    assert metadata["score_config"]["fine_coarse_weight"] == 0.25
    assert selected["selected_checkpoint_sha256"] == sha256_file(best_path)
    for epoch in (0, 2, 3):
        selection = json.loads(
            (
                output / "evaluation" / f"epoch_{epoch:03d}" / "selection.json"
            ).read_text()
        )
        assert selection["num_candidates"] == 4
    assert not (output / "evaluation/epoch_001").exists()
    assert training.train(cfg, resume="auto") == best_path


def test_public_training_without_validation_returns_unselected_last_and_resumes(
    tiny_training_run, monkeypatch
):
    cfg, cache, _, _ = tiny_training_run
    cfg["train"]["matching_epochs"] = 1
    cfg["evaluation"]["enabled"] = cfg["wandb"]["enabled"] = False
    inherited_selection = {
        "selected_checkpoint_sha256": "old-checkpoint",
        "selected_validation_sha256": "old-validation",
        "selected_retrieval": dict(cfg["retrieval"]),
        "selected_background_logit": -3.5,
    }
    cfg.update(inherited_selection)
    original_retrieval = deepcopy(cfg["retrieval"])
    training.load_rcr_data().splits["val"] = []

    def unexpected_evaluation(*args, **kwargs):
        raise AssertionError("disabled validation must not retrieve or select")

    monkeypatch.setattr(training, "_evaluate", unexpected_evaluation)
    validated = []
    validate = cache.validate_samples

    def record_validated(rows):
        validated.extend(row["sample_id"] for row in rows)
        return validate(rows)

    monkeypatch.setattr(cache, "validate_samples", record_validated)
    result = training.train(cfg)
    assert {key: cfg[key] for key in inherited_selection} == inherited_selection
    assert cfg["retrieval"] == original_retrieval
    output = Path(cfg["output"]["dir"])
    assert result == output / "last.pt"
    assert validated == ["train"]
    for directory in (output, output / "base"):
        assert not (directory / "best.pt").exists()
        assert not (directory / "selected.yaml").exists()
        assert not (directory / "matching_seed.pt").exists()
        saved = torch.load(directory / "last.pt", weights_only=True)
        assert saved["best_epoch"] is None
        assert saved["config"]["checkpoint"] == str(directory / "last.pt")
        assert inherited_selection.keys().isdisjoint(saved["config"])
        assert all(
            saved["config"]["retrieval"][key] == value
            for key, value in original_retrieval.items()
        )
        assert all(
            not key.startswith("val_")
            for row in saved["training_state"]["progress"]["history"]
            for key in row
        )
    final = torch.load(result, weights_only=True)
    assert final["config"]["matching_initialization"]["checkpoint"] == str(
        (output / "base/last.pt").resolve()
    )
    assert final["config"]["retrieval"]["fine_coarse_weight"] == 0.15
    before = sha256_file(result)
    assert training.train(cfg, resume="auto") == result
    assert sha256_file(result) == before


def test_base_resume_verifies_post_warmup_seed_without_replacing_global_best(
    tiny_training_run, monkeypatch
):
    cfg, _, _, _ = tiny_training_run
    cfg["train"].update(epochs=2, context_warmup_epochs=1)
    cfg["wandb"]["enabled"] = False
    evaluate = training._evaluate

    def prefer_warmup(*args, **kwargs):
        return _validation_quality(
            evaluate(*args, **kwargs), 1.0 if args[9] == 1 else 0.5
        )

    monkeypatch.setattr(training, "_evaluate", prefer_warmup)
    best = training._train_base(cfg)
    output = best.parent
    progress = torch.load(output / "last.pt", weights_only=True)["training_state"][
        "progress"
    ]
    assert progress["best"]["epoch"] == 1
    assert progress["matching_seed"]["epoch"] == 2
    assert training._train_base(cfg, resume="auto") == best
    with (output / "matching_seed.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="matching_seed.pt changed"):
        training._train_base(cfg, resume="auto")
