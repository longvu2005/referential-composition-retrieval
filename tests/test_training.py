"""Training objectives, sampling, memory equivalence and checkpoint recovery."""

import copy
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
from copy import deepcopy
from itertools import product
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
from rcr.proposed.batch import build_supervision, prepare_visual_batch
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
    identity_candidate_pools,
    reviewed_candidate_pools,
    sample_candidates,
    sampling_settings,
)
from rcr.proposed.supervision import (
    TrainSupervision,
    align_identities,
    match_heads_to_persons,
    supplemental_identities,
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


def test_reciprocal_pairs_keep_both_original_conditions_and_targets_in_batch():
    first = _sample("a", "q", "p")
    second = _sample("b", "q", "n")
    second["final_change"] = "then retrieve target images where Subject 1 is seated"
    rows = [first, second]
    pool_a = {
        "base_scores": {"p": 0.05, "n": 0.1},
        "base_ranks": {"p": 1, "n": 0},
        "scores": {"p": 0.05, "n": 0.1},
        "width": 2,
        "positive_ranks": [1],
        "positives": ["p"],
        "semantic": ["n"],
        "natural": ["n"],
        "rejection": [],
        "guard": [],
    }
    pool_b = {
        **pool_a,
        "positive_ranks": [0],
        "positives": ["n"],
        "semantic": ["p"],
        "natural": ["p"],
    }
    pools = {"a": pool_a, "b": pool_b}
    options = list(sampling.reciprocal_condition_options(rows, {}))
    assert len(options) == 1
    assert list(sampling.reciprocal_condition_options(rows, {}, {"a": ["n"]})) == []
    pairs = list(sampling.choose_reciprocal_pairs(options, pools, 0.12))
    generator = torch.Generator().manual_seed(6)
    plan = sampling.reciprocal_training_batches(
        rows, 2, generator, pairs, case_balanced=True
    )
    assert len(plan) == 1 and plan[0] == (rows, pairs)
    index = CandidateIndex(rows, ["q", "p", "n"], {"a": ["n"], "b": ["p"]})
    drawn = sample_candidates(
        rows,
        2,
        generator,
        index=index,
        hard_pools=pools,
        rejection_enabled=True,
        required_pairs={"a": ("p", "n"), "b": ("n", "p")},
    )
    assert drawn.semantic_pairs == [[("p", "n")], [("n", "p")]]


def test_raw_reciprocal_objective_and_bounded_wrong_id_guard():
    h = torch.tensor([[3.0, 2.0], [4.0, 3.0]], requires_grad=True)
    positions = torch.tensor([[0, 1, 2, 3]])
    covered = torch.ones_like(h)
    loss = losses.reciprocal_context_loss(h, covered, positions)
    loss.backward()
    assert h.grad[0, 0] < 0 and h.grad[1, 1] < 0
    assert h.grad[0, 1] > 0 and h.grad[1, 0] > 0
    covered[0, 1] = 0
    assert losses.reciprocal_context_loss(h, covered, positions) == 0

    base = torch.tensor([[1.0, 0.9, 1.1]])
    positive = torch.tensor([[True, False, False]])
    residual = torch.tensor([[0.0, 0.25, 0.25]], requires_grad=True)
    guard = rejection_hinge_loss(
        base,
        residual,
        positive,
        torch.ones_like(positive),
        temperature=1.0,
        protect_base_order=True,
    )
    assert guard.item() == pytest.approx(0.15)
    guard.backward()
    torch.testing.assert_close(residual.grad, torch.tensor([[-1.0, 1.0, 0.0]]))


# Objectives, warmup, validation and checkpoint selection.


def _use_native_clip_text(monkeypatch):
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


@pytest.mark.parametrize(
    ("head_rows", "person_boxes", "expected", "clean_slots"),
    [
        (
            [("2002", 389, 129, 118, 143), ("2003", 264, 19, 143, 179)],
            [
                [553.2, 40.7, 706.8, 435.4],
                [688.3, 287.4, 841.9, 450.5],
                [690.5, 71.9, 855.0, 441.7],
                [854.3, 99.3, 1006.8, 404.5],
                [370.5, 134.7, 621.8, 682.6],
                [0.5, 7.5, 184.0, 440.6],
                [0.1, 329.1, 31.3, 473.8],
                [844.0, 306.8, 986.8, 446.0],
                [175.9, 38.7, 282.9, 227.0],
                [172.7, 28.0, 402.3, 682.6],
                [13.6, 319.2, 181.0, 472.6],
                [583.0, 316.2, 680.0, 437.5],
                [358.6, 29.9, 597.6, 325.3],
                [979.1, 353.7, 1023.9, 507.3],
                [172.4, 27.7, 602.2, 683.0],
            ],
            {4: "2002", 9: "2003"},
            {4, 9},
        ),
        (
            [
                ("71", 122, 227, 159, 202),
                ("1015", 688, 136, 156, 215),
                ("1017", 480, 160, 131, 177),
                ("1021", 278, 295, 138, 184),
                ("1023", 298, 99, 138, 184),
            ],
            [
                [249.0, 286.6, 539.9, 682.4],
                [464.0, 162.6, 692.7, 682.1],
                [0.6, 229.7, 291.8, 682.4],
                [270.4, 99.0, 513.2, 458.4],
                [659.1, 139.8, 1015.4, 682.2],
                [968.3, 244.8, 1023.5, 681.6],
                [245.7, 98.9, 514.0, 680.9],
                [463.4, 162.5, 917.6, 682.1],
            ],
            {0: "1021", 1: "1017", 2: "71", 4: "1015", 6: "1023"},
            {0, 1, 2, 4},
        ),
    ],
    ids=["single-person-p9-beats-group-p14", "single-person-p4-beats-group-p7"],
)
def test_head_alignment_recovers_clean_crops_from_visual_audit(
    head_rows, person_boxes, expected, clean_slots
):
    # Reproduce the annotated heads and rounded detector boxes in the audit.
    heads = [
        dict(identity_id=identity, x=x, y=y, width=width, height=height)
        for identity, x, y, width, height in head_rows
    ]
    item = {"boxes_pixel": torch.tensor(person_boxes)}
    original = item["boxes_pixel"].clone()
    labels = align_identities(item, heads)
    clean = supplemental_identities(item, heads, labels)
    assert labels == [expected.get(slot) for slot in range(len(person_boxes))]
    assert clean == [
        expected.get(slot) if slot in clean_slots else None
        for slot in range(len(person_boxes))
    ]
    assert torch.equal(item["boxes_pixel"], original)


@pytest.mark.parametrize(
    ("centers", "persons", "expected"),
    [
        (
            [(1, 1), (6, 1), (11, 11)],
            [[-3, 0, 7, 21], [5, 0, 15, 12], [-99, 0, 7, 21]],
            [0, 2, 1],
        ),
        (
            [(1, 1), (11, 1)],
            [[-99, 0, 101, 100], [-20, 0, 12, 100]],
            [1, 0],
        ),
    ],
    ids=["maximum-coverage", "minimum-total-cost"],
)
def test_head_alignment_fallback_is_global(centers, persons, expected):
    heads = torch.tensor([[x - 0.1, y - 0.1, x + 0.1, y + 0.1] for x, y in centers])
    assert match_heads_to_persons(heads, torch.tensor(persons)).tolist() == expected


@pytest.mark.parametrize(
    ("heads", "persons", "expected"),
    [
        ([], [], []),
        ([], [[0, 0, 10, 10]], [-1]),
        ([[0, 0, 1, 1]], [], []),
        ([[20, 20, 21, 21]], [[0, 0, 10, 10]], [-1]),
        (
            [[1, 1, 3, 3], [6, 1, 8, 3], [20, 20, 22, 22]],
            [[0, 0, 10, 10]],
            [1],
        ),
    ],
)
def test_head_alignment_allows_empty_and_partial_matches(heads, persons, expected):
    heads = torch.tensor(heads, dtype=torch.float64).reshape(-1, 4)
    persons = torch.tensor(persons, dtype=torch.float64).reshape(-1, 4)
    result = match_heads_to_persons(heads, persons)
    assert result.tolist() == expected
    assert result.dtype == torch.int64 and result.device == persons.device


def test_head_alignment_integer_inputs_and_stable_clean_ties():
    heads = torch.tensor([[1, 1, 3, 3]])
    persons = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10]])
    originals = heads.clone(), persons.clone()
    for _ in range(2):
        assert match_heads_to_persons(heads, persons).tolist() == [0, -1]
    assert torch.equal(heads, originals[0])
    assert torch.equal(persons, originals[1])


@pytest.mark.parametrize("side", ["heads", "persons"])
@pytest.mark.parametrize(
    "invalid",
    [
        torch.zeros(4),
        torch.zeros(1, 5),
        torch.tensor([[0, 0, float("nan"), 1]]),
        torch.tensor([[0, 0, 1, float("inf")]]),
        torch.tensor([[0, 0, 0, 1]]),
        torch.tensor([[1, 0, 0, 1]]),
    ],
)
def test_head_alignment_rejects_invalid_geometry(side, invalid):
    inputs = {
        "heads": torch.tensor([[1, 1, 3, 3]]),
        "persons": torch.tensor([[0, 0, 10, 10]]),
    }
    inputs[side] = invalid
    with pytest.raises(ValueError):
        match_heads_to_persons(**inputs)


def test_head_alignment_matches_exhaustive_lexicographic_objective():
    rng = np.random.default_rng(1701)
    for _ in range(16):
        centers = rng.uniform(0, 8, size=(3, 2))
        low = rng.uniform(-2, 6, size=(4, 2))
        persons = np.concatenate((low, low + rng.uniform(1, 10, (4, 2))), axis=1)
        inside = (
            (centers[:, None] >= persons[None, :, :2])
            & (centers[:, None] <= persons[None, :, 2:])
        ).all(-1)
        clean = inside.sum(0) == 1
        widths = persons[:, 2] - persons[:, 0]
        heights = persons[:, 3] - persons[:, 1]
        cost = ((centers[:, 0, None] - persons[:, [0, 2]].mean(1)) / widths) ** 2 + (
            (centers[:, 1, None] - persons[:, 1]) / heights
        ) ** 2

        def objective(assignment, *, clean=clean, cost=cost):
            edges = [
                (head, person) for person, head in enumerate(assignment) if head >= 0
            ]
            return (
                sum(bool(clean[person]) for _, person in edges),
                len(edges),
                -sum(cost[head, person] for head, person in edges),
            )

        feasible = []
        for assignment in product(range(-1, 3), repeat=4):
            heads_used = [head for head in assignment if head >= 0]
            if len(heads_used) != len(set(heads_used)):
                continue
            if all(
                head < 0 or inside[head, person]
                for person, head in enumerate(assignment)
            ):
                feasible.append(assignment)
        optimum = max(map(objective, feasible))
        heads = np.concatenate((centers - 0.1, centers + 0.1), axis=1)
        result = match_heads_to_persons(torch.tensor(heads), torch.tensor(persons))
        actual = objective(result.tolist())
        assert actual[:2] == optimum[:2]
        assert actual[2] == pytest.approx(optimum[2], abs=1e-12)


def test_train_supervision_invalidates_legacy_alignment_and_reuses_new_cache(tmp_path):
    heads = [{"identity_id": "p1", "x": 1, "y": 1, "width": 2, "height": 2}]
    data = SimpleNamespace(
        gallery_ids=["q", "v"],
        images_by_id={"q": {"path": "train/q.jpg"}, "v": {"path": "val/v.jpg"}},
        gt_head_boxes_by_image={"q": heads, "v": heads},
    )
    reads = []

    def load_geometry(index):
        reads.append(index)
        return {
            "boxes_pixel": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
            "head_boxes_pixel": torch.tensor([[1.0, 1.0, 2.5, 3.0]]),
            "head_valid": torch.tensor([True]),
        }

    cache = SimpleNamespace(
        detection_cache_id="fixed-detections",
        by_id={"q": 0, "v": 1},
        load_geometry=load_geometry,
    )
    legacy_signature = {
        "version": "train-head-alignment-v5",
        "detection_cache_id": cache.detection_cache_id,
        "images": [["q", "train/q.jpg", heads]],
    }
    legacy_key = hashlib.sha256(
        json.dumps(legacy_signature, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    path = tmp_path / "supervision.json"
    path.write_text(
        json.dumps(
            {
                "key": legacy_key,
                "identities": {"q": ["stale-id"]},
                "supplemental_identities": {"q": ["stale-id"]},
            }
        ),
        encoding="utf-8",
    )
    samples = [{"query_image_id": "q", "positive_image_ids": []}]
    first = TrainSupervision(data, cache, cache_file=path)
    first.prepare(samples, all_train=True, supplemental=True)
    assert first.load_ids(["q"]) == first.load_ids(["q"], supplemental=True) == [["p1"]]
    assert reads == [0]
    assert json.loads(path.read_text())["key"] != legacy_key

    second = TrainSupervision(data, cache, cache_file=path)
    second.prepare(samples, all_train=True, supplemental=True)
    assert second.load_ids(["q"], 2) == [["p1", None]]
    assert second.load_ids(["q"], supplemental=True) == [["p1"]]
    assert reads == [0]
    with pytest.raises(ValueError, match="non-train"):
        second.load_ids(["v"])

    changed = TrainSupervision(data, cache, cache_file=path, settings={"head_iou": 0.8})
    changed.prepare(samples, all_train=True, supplemental=True)
    assert changed.key != first.key
    assert (
        changed.load_ids(["q"])
        == changed.load_ids(["q"], supplemental=True)
        == [[None]]
    )
    assert reads == [0, 0]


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


def test_disjoint_heads_use_every_annotated_group_member_and_reference_crop_order():
    heads = [
        {"identity_id": identity, "x": x, "y": 0, "width": 4, "height": 4}
        for identity, x in [("A", 0), ("B", 10), ("A", 20)]
    ]
    data = SimpleNamespace(
        gallery_ids=["q"],
        images_by_id={"q": {"path": "train/q.jpg"}},
        gt_head_boxes_by_image={"q": heads},
    )
    # The first head touches A at an edge; the next two overlap B and A.
    item = {
        "head_boxes_pixel": torch.tensor(
            [[4, 0, 6, 3], [13, 0, 16, 3], [23, 0, 26, 3], [0, 0, 0, 0]]
        ),
        "head_valid": torch.tensor([True, True, True, False]),
    }
    cache = SimpleNamespace(by_id={"q": 0}, load_geometry=lambda _: item)
    supervision = TrainSupervision(data, cache)
    sample = {
        "query_image_id": "q",
        "subjects": [
            {"identity_ids": ["A", "B"]},
            {"identity_ids": ["A"]},
            {"identity_ids": ["A", "missing"]},
        ],
    }
    assert supervision.disjoint_head_mask([sample], torch.zeros(1, 3, 5)).tolist() == [
        [
            [True, False, False, False, False],
            [True, True, False, False, False],
            [False, False, False, False, False],
        ]
    ]


def test_weak_grounding_gradients_preserve_known_labels_and_ignore_padding(
    objective_batch, monkeypatch
):
    model, batch = objective_batch
    logits = torch.zeros(1, 3, 6, requires_grad=True)
    targets = torch.zeros_like(logits)
    targets[0, [0, 2], 0] = 1
    batch.update(
        grounding_targets=targets,
        query_person_mask=torch.tensor([[True, True, True, True, True, False]]),
        query_identity_labels=torch.tensor([[0, 1, -1, -1, -1, -1]]),
        subject_mask=torch.tensor([[True, True, False]]),
        grounding_disjoint_heads=torch.tensor(
            [True, True, True, True, False, True]
        ).expand_as(targets),
    )
    monkeypatch.setattr(
        model, "encode_grounded_identity", lambda *a, **kw: (logits, logits)
    )
    loss, _ = compute_loss(model, batch, (2, 2), **_only_loss("grounding"))
    loss.backward()
    assert loss.item() == pytest.approx(1.2 * math.log(3))
    expected = torch.zeros_like(logits)
    expected[0, 0] = torch.tensor([-1 / 3, 1 / 6, 1 / 30, 1 / 30, 0, 0])
    expected[0, 1] = torch.tensor([1 / 6, 1 / 6, 1 / 30, 1 / 30, 0, 0])
    torch.testing.assert_close(logits.grad, expected)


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
        assert model.fine_matching == cfg["model"]["fine_matching"]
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
        assert (
            row["train_fine_effective_fraction_dual"]
            == row["train_context_active_fraction"]
        )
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
        assert config["model"]["fine_matching"] == cfg["model"]["fine_matching"]
    assert saved["scene_cache_id"] == cache.scene_cache_id
    assert saved["detection_cache_id"] == cache.detection_cache_id
    assert saved["state_supervised_pairs"] > 0
    assert set(saved["text_encoder"]) == {"projection", "text_policy"}
    assert "optimizer" not in saved and "scaler" not in saved
    assert "training_state" not in saved
    assert last["training_state"]["progress"]["epoch"] == 3
    assert last["training_state"]["progress"]["phase"] == "epoch_end"
    cache_path = Path(cfg["cache"]["supervision_cache"])
    supervision = json.loads(cache_path.read_text())
    assert supervision["identities"] == {"q": ["p1"], "a": ["p1"]}
    assert supervision["supplemental_identities"] == {}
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
        assert model.grounding.binding.norm_p.weight.grad is not None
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
        assert batch["target_scene"].grad[0, 2].count_nonzero() == 0
        assert batch["target_scene"].grad[0, :2].abs().sum() > 0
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
        dim=8,
        identity_dim=6,
        num_heads=2,
        dropout=0.1,
        shared_binding=True,
        native_input_dim=5,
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
    cfg["train"]["sampling"].update(warmup_epochs=warmup, identity_fraction=1.0)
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
    assert mining == [warmup]
    assert torch.load(path, weights_only=True)["binding_shared"] is False


def test_training_enables_identity_crop_mining_after_warmup(
    tiny_training_run, monkeypatch
):
    cfg, _, _, _ = tiny_training_run
    cfg["train"].update(epochs=2)
    cfg["retrieval"]["coarse_beta"] = 0  # This fixture has no same-ID state pair.
    cfg["train"]["sampling"].update(warmup_epochs=1)
    cfg["train"]["identity_sampling"].update(max_crops=4, hard_negative_fraction=0.5)
    data = training.load_rcr_data(None)
    data.gt_head_boxes_by_image["n"][0]["identity_id"] = "p2"
    build, evaluate = training.build_batch, training._evaluate
    mining, matching = [], []

    def observe_batch(*args, **kwargs):
        mining.append(kwargs["identity_sampling"] is not None)
        return build(*args, **kwargs)

    def observe_evaluate(*args, **kwargs):
        matching.append(args[6].fine_matching.copy())
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(training, "build_batch", observe_batch)
    monkeypatch.setattr(training, "_evaluate", observe_evaluate)
    checkpoint = training.train(cfg)
    assert mining == [False, True]
    assert matching == [cfg["model"]["fine_matching"]] * 2
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["config"]["model"]["fine_matching"] == matching[0]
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
    cfg, cache, wandb_run, _ = tiny_training_run
    _use_native_clip_text(monkeypatch)
    cfg["model"]["text_lora"].update(enabled=use_lora, rank=4)
    cfg["candidate_ks"] = [1]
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
    # Checkpoint provenance remains authoritative even with a conflicting YAML.
    run["model"]["text_lora"]["enabled"] = not use_lora
    ranking_output = retrieve.retrieve(run)
    assert ranking_output["provenance"]["config"]["model"]["text_lora"]["enabled"] is (
        use_lora
    )
    for key in ("coarse_topm_scores", "context", "rankings"):
        torch.testing.assert_close(ranking_output[key], saved[key])
    last = torch.load(checkpoint.parent / "last.pt", weights_only=True)
    groups = last["training_state"]["optimizer"]["param_groups"]
    assert len(groups) == 2 + use_lora
    assert ("lora" in last["text_encoder"]) is use_lora
    if use_lora:
        weights = last["text_encoder"]["lora"]["weights"]
        assert any(
            value.any() for key, value in weights.items() if key.endswith("lora_b")
        )
        assert len(groups[2]["params"]) == len(weights)
        assert groups[2]["lr"] == cfg["optimizer"]["text_lora_lr"]
        assert any(
            log.get("train/text_lora_gradient_norm", 0) > 0 for log in wandb_run.logs
        )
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
    _use_native_clip_text(monkeypatch)
    cfg["model"]["text_lora"].update(enabled=True, rank=4)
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
        training.train(cfg)


# Sampling, mining and fine-score supervision.


@pytest.mark.parametrize(
    "key,value",
    [
        ("semantic_redraw", 1),
        ("semantic_redraw", "false"),
        ("rejection_top_m", 0),
        ("rejection_top_m", True),
        ("positives_per_query", 0),
        ("warmup_epochs", -1),
        ("identity_fraction", float("nan")),
        ("refresh_every_epochs", 4),
    ],
)
def test_new_sampling_settings_reject_invalid_values(key, value):
    with pytest.raises(ValueError, match=key):
        sampling_settings({key: value})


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


def test_context_sampling_bypasses_the_base_partial_id_quota():
    sample, index, _ = _partial_index(
        [("A", "B")],
        {"q": "AB", "p": "AB", "same": "AB", "partial": "A", "other": "C"},
    )
    options = {
        "index": index,
        "hard_pools": {
            "train": {
                "positive_scores": {"p": 1.0},
                "negative_scores": {"same": 0.8},
                "rejection": [],
            }
        },
    }
    plain = sample_candidates([sample], 3, torch.Generator().manual_seed(2), **options)
    with_quota = sample_candidates(
        [sample], 3, torch.Generator().manual_seed(2), partial_id_quota=6, **options
    )
    assert with_quota == plain
    assert with_quota.partial_id_count == 0


def test_same_id_pool_intersects_all_required_identities_and_exclusions():
    sample = _sample("train", "q", "p")
    sample["subjects"] = [
        {"subject_id": 1, "identity_ids": ["A", "B"]},
        {"subject_id": 2, "identity_ids": ["C"]},
    ]
    images = {
        "q": "ABC",
        "p": "ABC",
        "partial": "AB",
        "extra": "ABCD",
        "excluded": "ABC",
    }
    data = SimpleNamespace(
        gt_head_boxes_by_image={
            image: [{"identity_id": identity} for identity in ids]
            for image, ids in images.items()
        }
    )
    identity = identity_candidate_pools(data, [sample], images)
    index = CandidateIndex([sample], images, identity, {"train": ["excluded"]})
    assert identity == {"train": ["p", "extra", "excluded"]}
    assert index.rows["train"] == (["p"], {"p", "q", "excluded"}, ["extra"])


def test_reviewed_candidate_pool_checks_final_query_and_positive_membership(tmp_path):
    sample = _sample("train", "q", "p")
    task = {
        **sample,
        "seed_target_image_id": "p",
        "candidates": [{"image_id": "p"}, {"image_id": "reviewed"}],
    }
    path = tmp_path / "positive_set_input.jsonl"
    path.write_text(json.dumps(task) + "\n")
    unreviewed = _sample("unreviewed", "q", "p")
    assert reviewed_candidate_pools(path, [sample, unreviewed]) == {
        "train": {"p", "reviewed"}
    }
    with pytest.raises(ValueError, match="stale"):
        reviewed_candidate_pools(path, [{**sample, "final_change": "changed"}])
    with pytest.raises(ValueError, match="invalid positive_image_id"):
        reviewed_candidate_pools(
            path, [{**sample, "positive_image_ids": ["unreviewed", "p"]}]
        )


@pytest.mark.parametrize("redraw", [False, True])
def test_sampling_compares_each_positive_and_accepts_the_second_draw(
    monkeypatch, redraw
):
    sample = _sample("train", "q", "p")
    sample["positive_image_ids"] = ["p", "p2"]
    gallery = ["q", "p", "p2", "middle", "easy", "outside"]
    index = CandidateIndex([sample], gallery, {"train": gallery[:-1]})
    draws = iter(["middle", "easy", "middle"] if redraw else ["middle", "middle"])
    monkeypatch.setattr(sampling, "_draw_one", lambda pool, _: next(draws))
    # Keep the two positives in the declared order. The final row still shuffles.
    monkeypatch.setattr(sampling, "_draw", lambda pool, count, _: pool[:count])
    sampled = sample_candidates(
        [sample],
        4,
        torch.Generator().manual_seed(1),
        index=index,
        semantic_redraw=redraw,
        hard_pools={
            "train": {
                "positive_scores": {"p": 0.7, "p2": 0.4},
                "negative_scores": {"middle": 0.4, "easy": 0.1},
                "rejection": [],
            }
        },
    )
    # The lower replacement is accepted once. A first draw tied with p2 is kept.
    assert sampled.semantic_pairs == [
        [("p", "easy" if redraw else "middle"), ("p2", "middle")]
    ]
    assert sampled.semantic_base_violations == 1
    assert next(draws, None) is None
    assert len(set(sampled.images[0])) == 4 and "q" not in sampled.images[0]


@pytest.mark.parametrize("positive_is_covered", [False, True])
def test_sampling_reuses_the_only_negative_and_reserves_one_rejection(
    positive_is_covered,
):
    sample = _sample("train", "q", "p")
    sample["positive_image_ids"] = ["p", "p2"]
    gallery = ["q", "p", "p2", "n", "wrong", "other"]
    index = CandidateIndex([sample], gallery, {"train": gallery[1:4]})
    sampled = sample_candidates(
        [sample],
        5,
        torch.Generator().manual_seed(4),
        index=index,
        rejection_enabled=True,
        hard_pools={
            "train": {
                "positive_scores": {"p": 0.8, "p2": 0.8} if positive_is_covered else {},
                "negative_scores": {"n": 0.25},
                "rejection": [gallery.index("wrong")],
            }
        },
    )
    assert sampled.hard_identity_ids == [{"wrong"}]
    assert set(sampled.semantic_pairs[0]) == (
        {("p", "n"), ("p2", "n")} if positive_is_covered else set()
    )
    assert sampled.images[0].count("n") == 1


def test_uniform_ablation_pairs_the_positive_and_rejection_draws():
    sample = _sample("train", "q", "p1")
    sample["positive_image_ids"] = ["p1", "p2", "p3"]
    gallery = ["q", "p1", "p2", "p3", "easy", "hard", "wrong1", "wrong2"]
    index = CandidateIndex([sample], gallery, {"train": gallery[1:6]})

    def draw(redraw):
        generator = torch.Generator().manual_seed(17)
        result = sample_candidates(
            [sample] * 16,
            5,
            generator,
            index=index,
            rejection_enabled=True,
            semantic_redraw=redraw,
            hard_pools={
                "train": {
                    "positive_scores": dict.fromkeys(["p1", "p2", "p3"], 0.5),
                    "negative_scores": {"easy": 0.0, "hard": 1.0},
                    "rejection": [6, 7],
                }
            },
        )
        return result, generator.get_state()

    uniform, uniform_state = draw(False)
    mined, mined_state = draw(True)
    assert uniform.hard_identity_ids == mined.hard_identity_ids
    assert [[p for p, _ in row] for row in uniform.semantic_pairs] == [
        [p for p, _ in row] for row in mined.semantic_pairs
    ]
    assert mined.semantic_base_violations > uniform.semantic_base_violations
    torch.testing.assert_close(uniform_state, mined_state)


@pytest.fixture
def positive_crop_scores(monkeypatch):
    """Exercise covered mining pairs even with a tiny, untrained selector."""
    original = training.RCRModel.from_config

    def build(*args, **kwargs):
        model = original(*args, **kwargs)
        with torch.no_grad():
            model.grounding.score.bias.fill_(5)
        return model

    monkeypatch.setattr(training.RCRModel, "from_config", staticmethod(build))


def test_rejection_adds_wrong_id_gradient_without_changing_other_targets(
    objective_batch,
):
    model, batch = objective_batch
    batch["hard_identity_negative_mask"][0, 2] = True
    # Equal native evidence/coverage gives a zero base margin. Exercise an active hinge.
    with torch.no_grad():
        context, _, _ = _context_scores(model, _encode(model, batch), batch, (2, 2), 3)
        if context[0, 2] < context[0, 0]:
            model.reasoner.score[-1].weight.neg_()
    settings = _only_loss("context")
    semantic_only, semantic_parts = compute_loss(model, batch, (2, 2), **settings)
    semantic_grad = torch.autograd.grad(semantic_only, batch["target_scene"])[0]
    total, parts = compute_loss(
        model, batch, (2, 2), **{**settings, "context_rejection_weight": 0.2}
    )
    total.backward()
    torch.testing.assert_close(parts["context_semantic"], semantic_parts["context"])
    torch.testing.assert_close(
        total.detach(), semantic_only.detach() + 0.2 * parts["context_rejection"]
    )
    assert semantic_grad[0, 2].count_nonzero() == 0
    assert batch["target_scene"].grad[0, 2].abs().sum() > 0
    assert parts["context_rejection_active_fraction"] == 1
    assert all(p.grad is None for p in model.identity_head.parameters())
    assert batch["identity_positive_mask"].tolist() == [[True, True, False]]


@pytest.mark.parametrize("negative_coverage", [0.0, 0.25])
def test_fine_mining_scores_reviewed_pairs_and_filters_the_coarse_top_m(
    tiny_ranker, monkeypatch, negative_coverage
):
    cache, model, text, samples, settings = tiny_ranker
    index = CandidateIndex(samples[:1], cache.image_ids, {"train": ["a", "n", "va"]})
    monkeypatch.setattr(
        ranking,
        "_coarse_scores_chunked",
        lambda *args, **kwargs: torch.tensor([[0.0, 0.9, 0.8, 0.7, 0.6, 0.5]]),
    )

    def score(query, cache, model, device, targets, *args, **kwargs):
        assert not model.training and not text.training
        assert targets.tolist() == [cache.by_id["a"], cache.by_id["n"]]
        assert kwargs["compute_context"] is False and kwargs["context_weight"] == 0
        return {
            "binding_subject_mean": torch.tensor([0.2, 0.5]),
            "coverage": torch.tensor([0.5, negative_coverage]),
            "context": torch.zeros(2),
        }

    monkeypatch.setattr(ranking, "_score_target_components", score)
    pools = ranking.mine_hard_negatives(
        samples[:1],
        cache,
        Tokenizer(),
        text,
        model,
        torch.device("cpu"),
        index=index,
        retrieval={**settings, "coarse_beta": 0, "coverage_weight": 0.2},
        rejection_top_m=3,
        reviewed_candidates={"train": {"a", "n"}},
    )
    assert model.training and text.training
    assert pools["train"] == {
        "positive_scores": {"a": pytest.approx(0.3)},
        "negative_scores": {"n": pytest.approx(0.55)} if negative_coverage else {},
        "rejection": [cache.by_id["vq"]],
    }


def test_sampled_pair_mask_keeps_associations_after_shuffle(tiny_ranker):
    cache, _, _, samples, _ = tiny_ranker
    sample = {**samples[0], "positive_image_ids": ["a", "vq"]}
    candidates = ["n", "vq", "vn", "va", "a"]
    visual = prepare_visual_batch(
        [sample],
        [candidates],
        cache,
        supervision=SimpleNamespace(
            load_ids=lambda ids, width=1, **kw: [["p1"] * width for _ in ids]
        ),
        identity_image_ids=[{"a", "n", "vq", "va"}],
        semantic_pairs=[[("a", "n"), ("vq", "n")]],
        hard_identity_image_ids=[{"vn"}],
        defer_target_scenes=True,
    )
    assert visual["semantic_pair_mask"].nonzero().tolist() == [[0, 1, 0], [0, 4, 0]]
    assert visual["context_layout"]["identity_rows"].tolist() == [0, 1, 4]
    assert visual["context_layout"]["rejection_rows"].tolist() == [0, 1, 2, 4]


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
        lambda *args, **kwargs: (context, coverage, binding),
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
        return context, coverage, binding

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
    raw_context, coverage, binding = _context_scores(model, query, batch, (2, 2), 64)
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


@pytest.mark.parametrize("selected_pairs_only", [False, True])
def test_semantic_context_counts_covered_same_id_pairs(
    objective_batch, monkeypatch, selected_pairs_only
):
    model, batch = objective_batch
    positive = torch.tensor([[1, 1, 0, 0, 0, 0, 0]] * 3, dtype=torch.bool)
    same_id = torch.tensor([[1, 1, 1, 1, 1, 1, 0]] * 3, dtype=torch.bool)
    coverage = torch.tensor(
        [
            [0.5, 0.1, 1.0, 0.25, 0.01, 0.0, 1.0],
            [0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.5, 0.5, 0.5, 1.0],
        ]
    )
    binding = torch.tensor([[0.45, 0.35, 0.5, 0.35, 0.1, 0.9, 0.9]] * 3)
    raw = torch.linspace(-1, 1, positive.numel()).reshape_as(positive).requires_grad_()
    batch.update(
        positive_mask=positive,
        identity_positive_mask=same_id,
    )
    calls = []
    if selected_pairs_only:
        pairs = torch.zeros(3, 7, 7, dtype=torch.bool)
        pairs[0, :2, 3] = True
        pairs[1, 0, 2] = True
        pairs[1, 1, 4] = True  # Zero predicted coverage excludes this pair.
        pairs[2, 0, 2] = True
        batch["semantic_pair_mask"] = pairs

    def score(*args, **kwargs):
        calls.append(kwargs["eligible"])
        return raw, coverage, binding

    monkeypatch.setattr(losses, "_context_scores", score)
    value, parts = compute_loss(
        model,
        batch,
        (2, 2),
        **_only_loss("context"),
        context_score_weight=0.1,
        coverage_score_weight=0.04,
    )
    scores = (
        model.binding_scale.detach() * binding + 0.04 * coverage + 0.1 * raw
    ) / 0.1
    if selected_pairs_only:
        assert calls[0][0].nonzero().flatten().tolist() == [0, 1, 3]
        first = torch.nn.functional.softplus(scores[0, 3] - scores[0, :2]).mean()
        error, count = 2 / 3, 2
    else:
        torch.testing.assert_close(calls[0], same_id)
        first = torch.nn.functional.softplus(
            scores[0, 2:5] - scores[0, :2, None]
        ).mean()
        error, count = 4 / 7, 6
    second = torch.nn.functional.softplus(scores[1, 2] - scores[1, 0])
    expected = (first + second) / 2
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(
        torch.autograd.grad(value, raw)[0], torch.autograd.grad(expected, raw)[0]
    )
    assert parts["context_active_fraction"].item() == pytest.approx(2 / 3)
    assert parts["context_fda_error"].item() == pytest.approx(error)
    totals = {}
    training._record_fine_counts(
        totals,
        [{"case_type": case} for case in ("DUAL", "RELATIONAL", "DUAL")],
        parts["fine_pair_counts"],
    )
    reported = training._fine_epoch_metrics(totals)
    assert reported["fine_effective_pairs"] == count + 1
    assert reported["fine_effective_pairs_dual"] == count
    assert reported["fine_effective_queries"] == 2
    assert reported["fine_effective_fraction_dual"] == 0.5
    assert reported["fine_effective_fraction_relational"] == 1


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
        positive_mask=torch.tensor([[True, False, False]]),
        identity_positive_mask=torch.tensor([[True, True, False]]),
        hard_identity_negative_mask=torch.tensor([[False, False, True]]),
        fafa_query=torch.randn(1, 2, 2, 5),
        fafa_targets=torch.randn(1, 3, 2, 3, 5),
    )
    return batch


@pytest.mark.parametrize("evidence", ["wrong_owner", "different_members", "no_match"])
def test_semantic_context_uses_predicted_correspondences(
    objective_batch, monkeypatch, evidence
):
    model, original = objective_batch
    batch = _two_subject_context_batch(original)
    logits = torch.tensor([[[20.0, -20.0], [-20.0, 20.0]]])
    if evidence == "wrong_owner":
        logits = logits.flip(1)
    elif evidence == "different_members":
        # The positive retains person A, the negative retains person B.
        batch["target_mask"][0, :2, 1] = False
    else:
        model.fine_matching["identity_threshold"] = 1.0
        batch["target_persons"] = torch.randn_like(batch["target_persons"])
    monkeypatch.setattr(model.grounding, "forward", lambda *args, **kwargs: logits)
    with torch.no_grad():
        query = _encode(model, batch)
        if evidence == "wrong_owner":
            assert not torch.equal(query.membership > 0, batch["grounding_targets"])
        raw, coverage, binding = _context_scores(model, query, batch, (2, 2), 1)
        expected_coverage = {
            "wrong_owner": 1.0,
            "different_members": 0.5,
            "no_match": 0.0,
        }[evidence]
        torch.testing.assert_close(coverage[0, :2], torch.full((2,), expected_coverage))
        scores = (model.binding_scale * binding + 0.04 * coverage + 0.1 * raw) / 0.1
        expected = (
            torch.nn.functional.softplus(scores[0, 1] - scores[0, 0])
            if expected_coverage
            else torch.tensor(0.0)
        )
    value, parts = compute_loss(
        model,
        batch,
        (2, 2),
        **_only_loss("context"),
        context_batch_size=1,
        coverage_score_weight=0.04,
        context_score_weight=0.1,
    )
    torch.testing.assert_close(value, expected)
    assert parts["context_active_fraction"].item() == (expected_coverage > 0)
    value.backward()
    grad = batch["target_scene"].grad[0]
    assert (
        bool(grad[0].abs().sum())
        == bool(grad[1].abs().sum())
        == (expected_coverage > 0)
    )
    assert not grad[2].any()


def test_predicted_person_token_context_has_finite_checkpointed_cpu_amp_gradients(
    objective_batch, monkeypatch
):
    _, original = objective_batch
    model = training.RCRModel(
        dim=8,
        identity_dim=6,
        num_heads=2,
        native_input_dim=5,
        fine_matching={"identity_threshold": -1.0},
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
    assert _has_gradient(model.reasoning_binding.ref_attn)
    assert _has_gradient(model.reasoning_binding.person_attn)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.parametrize("rejection_weight", [0.0, 0.5])
def test_context_schedule_warms_up_then_enables_semantic_and_rejection(
    tiny_training_run, positive_crop_scores, monkeypatch, rejection_weight
):
    cfg, cache, _, _ = tiny_training_run
    data = training.load_rcr_data(None)
    data.gt_head_boxes_by_image["n"][0]["identity_id"] = "p2"
    for image in ("same", "other"):
        _add_gallery_image(cache, data, image, "train")
    data.gt_head_boxes_by_image["other"][0]["identity_id"] = "p2"
    cfg["train"].update(epochs=4, context_warmup_epochs=1, candidates=4)
    cfg["train"]["sampling"].update(warmup_epochs=2)
    cfg["train"]["identity_sampling"]["max_crops"] = 0
    cfg["model"]["fine_matching"].update(identity_threshold=-1)
    cfg["wandb"]["enabled"] = False
    cfg["loss"]["context_rejection_weight"] = rejection_weight
    mine, observations = training.mine_hard_negatives, []

    def observe_mining(*args, **kwargs):
        assert kwargs["index"].gallery == ("q", "a", "n", "same", "other")
        observations.append(kwargs["rejection_top_m"])
        return mine(*args, **kwargs)

    monkeypatch.setattr(training, "mine_hard_negatives", observe_mining)
    checkpoint = training.train(cfg)
    history = [
        json.loads(line)
        for line in (checkpoint.parent / "history.jsonl").read_text().splitlines()
    ]
    assert [row["context_weight"] for row in history] == [0, 1, 1, 1]
    assert [row["context_rejection_weight"] for row in history] == [
        0,
        0,
        rejection_weight,
        rejection_weight,
    ]
    assert [row["train_candidate_semantic_pairs"] for row in history] == [0, 1, 1, 1]
    rejections = int(bool(rejection_weight))
    assert [row["train_candidate_identity_hard"] for row in history] == [
        0,
        0,
        rejections,
        rejections,
    ]
    assert [row["train_context_rejection_active_fraction"] for row in history] == [
        0,
        0,
        rejections,
        rejections,
    ]
    for row in history:
        assert "val_checkpoint_score" in row
    top_m = cfg["train"]["sampling"]["rejection_top_m"] if rejection_weight else 0
    assert observations == [top_m]
    mined = json.loads((checkpoint.parent / "hard_negatives.json").read_text())
    assert mined["epoch"] == 2 and mined["rejection_top_m"] == top_m
    assert set(mined["pools"]["train"]["negative_scores"]) == {"same"}
    assert set(mined["pools"]["train"]["rejection"]) == (
        {2, 4} if rejection_weight else set()
    )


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
    cfg["train"]["sampling"].update(warmup_epochs=1, identity_fraction=1.0)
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
        "signal",
        "after_step",
        "validation",
        "selection",
    ],
)
def test_resume_matches_uninterrupted_training(tiny_training_run, monkeypatch, fault):
    cfg, _, wandb_run, _ = tiny_training_run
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
            "selection": 3,
        }[fault]
    )
    assert pending["binding_shared"] == (state["progress"]["epoch"] <= 1)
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
def test_resume_retains_mined_pairs_shortlist_batches_masks_and_rng(
    tiny_training_run, monkeypatch, prefetch
):
    cfg, cache, _, _ = tiny_training_run
    data = training.load_rcr_data(None)
    _configure(cfg, data)
    cfg["train"].update(candidates=5, prefetch_batches=prefetch)
    cfg["train"]["identity_sampling"]["max_crops"] = 0
    cfg["loss"]["context_rejection_weight"] = 0.5
    cfg["evaluation"]["enabled"] = cfg["wandb"]["enabled"] = False
    for image in ("same", "other1", "other2"):
        _add_gallery_image(cache, data, image, "train")
        if image.startswith("other"):
            data.gt_head_boxes_by_image[image][0]["identity_id"] = "other"
    batches, mining = [], []
    build = training.build_batch

    def observe_batch(rows, images, *args, **kwargs):
        batch = build(rows, images, *args, **kwargs)
        pairs = kwargs["semantic_pairs"]
        selected = kwargs["hard_identity_image_ids"]
        assert bool(selected[0]) == (pairs is not None)
        if pairs is not None:
            at = batch["semantic_pair_mask"].nonzero().tolist()
            assert at == [
                [0, images[0].index(pairs[0][0][0]), images[0].index(pairs[0][0][1])]
            ]
            assert batch["hard_identity_negative_mask"].sum() == 1
        batches.append((deepcopy(images), deepcopy(pairs), deepcopy(selected)))
        return batch

    def mine(rows, *args, **kwargs):
        # Fixed scores isolate checkpoint/RNG recovery from ranking numerics.
        gallery = kwargs["index"].gallery
        assert kwargs["rejection_top_m"] == 500
        mining.append(len(batches))
        return {
            row["sample_id"]: {
                "positive_scores": {"a": 0.5},
                "negative_scores": {"n": 0.25, "same": 0.7},
                "rejection": [gallery.index("other1"), gallery.index("other2")],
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
    assert mining == [3]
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
        training.train(cfg)
    output = Path(cfg["output"]["dir"])
    path = output / "last.pt"
    pending = torch.load(path, weights_only=True)["training_state"]["progress"]
    assert pending["phase"] == "train" and pending["next_batch"] == 2
    assert pending["candidate_totals"]["candidate_semantic_pairs"] == 2

    mining_path = output / "hard_negatives.json"
    assert pending["hard_negatives_sha256"] == sha256_file(mining_path)
    saved_cache = mining_path.read_bytes()
    checkpoint_digest = sha256_file(path)
    mining_path.write_bytes(saved_cache + b" ")
    with pytest.raises(ValueError, match="hard_negatives.json"):
        training.train(cfg, resume="auto")
    assert sha256_file(path) == checkpoint_digest
    mining_path.write_bytes(saved_cache)

    resumed_path = training.train(cfg, resume="auto")
    resumed = torch.load(resumed_path, weights_only=True)
    assert batches == expected_batches
    assert mining == [3]
    for key in ("model", "text_encoder", "state_supervised_pairs"):
        _equal(resumed[key], reference[key])
    for key in ("optimizer", "scaler", "rng", "progress"):
        _equal(resumed["training_state"][key], reference["training_state"][key])
    history = (output / "history.jsonl").read_text()
    assert history == (reference_path.parent / "history.jsonl").read_text()
    logs = [json.loads(row) for row in history.splitlines()]
    assert [row["train_candidate_identity_hard"] for row in logs] == [0, 3, 3, 3]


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


def test_new_training_respects_an_existing_legacy_base_run(tiny_training_run):
    cfg, _, _, _ = tiny_training_run
    output = Path(cfg["output"]["dir"])
    base = output / "base"
    base.mkdir(parents=True)
    (base / "last.pt").touch()
    with pytest.raises(FileExistsError, match="training run already exists"):
        training.train(cfg)
    assert list(output.iterdir()) == [base]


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
        ("train.sampling.semantic_redraw", False),
        ("train.sampling.rejection_top_m", 64),
        ("model.fda_k", 4),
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
        training.train(cfg, resume="auto")
    assert sha256_file(path) == digest
    with pytest.raises(FileExistsError, match="new output.dir"):
        training.train(cfg)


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
    from tests.conftest import _workflow_config

    root = Path(__file__).resolve().parents[1]
    base = tmp_path / "base.json"
    base.write_text(json.dumps(_workflow_config()))
    worker = """
import copy
import json
import signal
import sys
from pathlib import Path
from pytest import MonkeyPatch
from tests import conftest
from tests.test_training import _configure, _use_native_clip_text
from rcr.proposed import train as training

phase, directory, base, device = sys.argv[1:]
directory = Path(directory)
directory.mkdir(parents=True, exist_ok=True)
base = json.loads(Path(base).read_text())
with MonkeyPatch.context() as patch:
    patch.setattr(conftest, '_workflow_config', lambda: copy.deepcopy(base))
    cfg, _, _, _ = conftest.tiny_training_run.__wrapped__(directory, patch)
    _configure(cfg, training.load_rcr_data(None))
    _use_native_clip_text(patch)
    cfg['model']['text_lora'].update(enabled=True, rank=4)
    cfg['runtime']['device'] = device
    cfg['train']['amp'] = device == 'cuda'
    cfg['train']['context_batch_size'] = 1
    cfg['model']['fine_matching'].update(
        identity_threshold=-1,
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


def _validation_quality(selection, score):
    """Control checkpoint publication while retaining the real retrieval flow."""
    values = {"full_map": score, "macro_full_map": score, "checkpoint_score": score}
    selection.metrics["overall"].update(values)
    for row in selection.metrics["by_case"].values():
        row["full_map"] = score
    selection.best.update(values)
    return selection


def test_public_training_without_validation_returns_unselected_last_and_resumes(
    tiny_training_run, monkeypatch
):
    cfg, cache, _, _ = tiny_training_run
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
    assert not (output / "best.pt").exists()
    assert not (output / "selected.yaml").exists()
    assert not (output / "base").exists()
    saved = torch.load(result, weights_only=True)
    assert saved["best_epoch"] is None
    assert saved["config"]["checkpoint"] == str(result)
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
    before = sha256_file(result)
    assert training.train(cfg, resume="auto") == result
    assert sha256_file(result) == before


def test_public_resume_verifies_best_checkpoint_without_replacing_global_best(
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
    best = training.train(cfg)
    output = Path(cfg["output"]["dir"])
    assert best == output / "best.pt"
    last = torch.load(output / "last.pt", weights_only=True)
    assert last["epoch"] == 2 and last["best_epoch"] == 1
    assert not any(key.startswith("matching_head.") for key in last["model"])
    assert len(last["training_state"]["optimizer"]["param_groups"]) == 2
    assert not (output / "base").exists()
    saved_config = yaml.safe_load((output / "config.yaml").read_text())
    assert training.train(saved_config, resume="auto") == best
    with best.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="best.pt changed"):
        training.train(saved_config, resume="auto")


def test_partial_owner_labels_keep_other_subjects_and_background_possible():
    from rcr.proposed.losses import grounding_loss

    # One weak crop excludes S1, the other has no evidence at all.
    logits = torch.tensor([[[2.0, 0.0], [1.0, 0.0]]], requires_grad=True)
    known = torch.zeros(1, 2, dtype=torch.bool)
    valid = torch.ones_like(known)
    excluded = torch.tensor([[[True, False], [False, False]]])
    loss = grounding_loss(
        logits, torch.zeros_like(logits), known, None, valid, excluded
    )
    expected = 0.2 * (
        math.log(1 + math.exp(1) + math.exp(2)) - math.log(1 + math.exp(1))
    )
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert logits.grad[0, 0, 0] > 0 and logits.grad[0, 1, 0] < 0
    assert logits.grad[..., 1].count_nonzero() == 0

    # A near-certain excluded role must retain a finite corrective gradient.
    extreme = torch.tensor([[[1000.0]]], requires_grad=True)
    ones = torch.ones_like(extreme, dtype=torch.bool)
    loss = grounding_loss(extreme, ~ones, known[:, :1], None, valid[:, :1], ones)
    loss.backward()
    assert loss.item() == pytest.approx(200)
    assert extreme.grad.item() == pytest.approx(0.2)


def test_grounding_known_crops_are_class_balanced_within_each_query():
    from rcr.proposed.losses import grounding_loss

    logits = torch.tensor([[[2.0, 2.0, -0.5]], [[0.0, 0.0, 0.0]]], requires_grad=True)
    targets = torch.tensor([[[True, True, False]], [[False, False, False]]])
    known = torch.tensor([[True, True, True], [False, False, False]])
    loss = grounding_loss(logits, targets, known, None, torch.ones_like(known))
    assert loss.item() == pytest.approx(
        (math.log1p(math.exp(-2)) + math.log1p(math.exp(-0.5))) / 2
    )
    loss.backward()
    assert logits.grad[1].count_nonzero() == 0
