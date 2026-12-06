"""Grounding and identity supervision, candidate sampling and training workflows."""

import hashlib
import json
import math
import os
import random
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rcr.common.config import validate_training_schedule
from rcr.common.runtime import configure_determinism, resolve_device
from rcr.proposed import sampling
from rcr.proposed import train as training
from rcr.proposed.batch import build_supervision
from rcr.proposed.resume import capture_rng, restore_rng, training_lock
from rcr.proposed.sampling import (
    CandidateIndex,
    annotation_candidate_pools,
    identity_candidate_pools,
    reviewed_candidate_pools,
    sample_candidates,
)
from rcr.proposed.supervision import (
    TrainSupervision,
    align_identities,
    match_heads_to_persons,
    supplemental_identities,
)
from tests.helpers import _sample
from tools.run import main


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
    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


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


def test_training_lock_rejects_another_writer_and_releases_after_failure(tmp_path):
    with pytest.raises(RuntimeError, match="another training process"):
        with training_lock(tmp_path):
            with training_lock(tmp_path):
                pytest.fail("acquired an active training lock")
    with training_lock(tmp_path):
        pass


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


def test_pairwise_loss_directly_supervises_raw_context():
    from rcr.proposed.losses import pairwise_context_loss

    scores = torch.tensor([0.3, 0.1, -0.2, 0.4], requires_grad=True)
    pairs = torch.tensor([[0, 1, 0], [0, 2, 1], [3, 2, 0]])
    total, image, text = pairwise_context_loss(scores, pairs, 0.5)
    expected = torch.nn.functional.softplus(torch.tensor([-0.4, -1.0, -1.2]))
    torch.testing.assert_close(image, expected[[0, 2]].mean())
    torch.testing.assert_close(text, expected[1])
    torch.testing.assert_close(total, (image + text) / 2)
    total.backward()
    assert scores.grad[0] < 0 and scores.grad[1] > 0
    assert scores.grad[2] > 0 and scores.grad[3] < 0


def test_two_stage_cli_workflow_freezes_matching_and_reuses_shortlists(
    cached_workflow, monkeypatch
):
    from pathlib import Path

    from rcr.common.config import load_config
    from rcr.proposed import retrieve
    from rcr.proposed.replay import validate_artifact

    cfg = cached_workflow
    initial = {}
    calls = []
    fit_gate = training._fit_gate
    shortlists = training.prepare_shortlists
    context_loss = training.compute_context_loss

    def matching_base(model):
        return {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
            if key.split(".")[0] in model.matching_base_modules
        }

    def capture(model, *args):
        initial.update(matching_base(model))
        return fit_gate(model, *args)

    def count(samples, *args, description, **kwargs):
        calls.append(description)
        expected = "train-" if description == "TRAIN mining" else "val-"
        assert all(row["query_image_id"].startswith(expected) for row in samples)
        return shortlists(samples, *args, description=description, **kwargs)

    def assert_frozen(model, batch, *args):
        for name in model.matching_base_modules:
            module = model.get_submodule(name)
            assert not module.training and all(
                not p.requires_grad and p.grad is None for p in module.parameters()
            )
        for key, value in matching_base(model).items():
            assert torch.equal(value, initial[key])
        text_pairs = batch["pairs"][batch["pairs"][:, -1] == 1]
        assert len(text_pairs) == 1
        p, n, _ = text_pairs[0]
        assert batch["score_rows"][p, 1] == batch["score_rows"][n, 1]
        return context_loss(model, batch, *args)

    monkeypatch.setattr(training, "_fit_gate", capture)
    monkeypatch.setattr(training, "prepare_shortlists", count)
    monkeypatch.setattr(training, "compute_context_loss", assert_frozen)
    best = training.train(cfg)
    assert best.name == "best.pt"
    out = Path(cfg["output"]["dir"])
    assert calls == ["TRAIN mining", "VAL"]
    history = [
        json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()
    ]
    assert [row["stage"] for row in history] == ["warmup", "context", "context"]
    assert all(
        row["train_image_pairs"] > 0 and row["train_text_pairs"] > 0
        for row in history[1:]
    )
    assert json.loads((out / "context_scale.json").read_text())["split"] == "train"
    selected = load_config(out / "selected.yaml")
    output = retrieve.retrieve({**selected, "split": "test"})
    validate_artifact(output)
    assert output["provenance"]["split"] == "test"
    assert output["sample_ids"] == ["test-sample"]
    assert torch.equal(
        output["rankings"].sort().values, output["coarse_rankings"].sort().values
    )
    with pytest.raises(ValueError, match="unchanged validation-selected"):
        retrieve.retrieve(
            {
                **selected,
                "split": "test",
                "retrieval": {**selected["retrieval"], "context_weight": 0.777},
            }
        )


def test_interrupted_context_resume_matches_uninterrupted_weights(
    cached_workflow, monkeypatch, tmp_path
):
    from copy import deepcopy

    cfg = cached_workflow
    cfg["evaluation"]["enabled"] = False
    baseline = deepcopy(cfg)
    baseline["output"]["dir"] = str(tmp_path / "baseline")
    expected_path = training.train(baseline)
    original = training._fit_context

    def stop(*args):
        raise InterruptedError("after Stage B optimizer update")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(training, "_fit_context", stop)
        with pytest.raises(InterruptedError):
            training.train(cfg)
    # The first Stage B step and all of its fixed bases were committed.
    assert (
        json.loads((tmp_path / "run/training_status.json").read_text())["phase"]
        == "validation"
    )
    assert training._fit_context is original
    result_path = training.train(cfg, resume=True)
    actual = torch.load(result_path, weights_only=True)
    expected = torch.load(expected_path, weights_only=True)
    for key, tensor in actual["model"].items():
        torch.testing.assert_close(tensor, expected["model"][key], rtol=0, atol=0)
    assert (
        actual["training_state"]["progress"]["history"]
        == expected["training_state"]["progress"]["history"]
    )


def test_train_verified_text_catalog_rejects_stale_pair(cached_workflow):
    from pathlib import Path

    from rcr.common.data import load_rcr_data, split_samples
    from rcr.proposed.supervision import verified_text_negatives

    path = Path(cached_workflow["data"]["final_dir"])
    catalog = path / "context_pairs.jsonl"
    row = json.loads(catalog.read_text())
    data = load_rcr_data(path)
    train_rows = split_samples(data, "train")
    assert len(verified_text_negatives(data, train_rows)) == 1
    catalog.write_text(json.dumps({**row, "split": "val"}) + "\n")
    assert verified_text_negatives(data, train_rows) == {}
    catalog.write_text(json.dumps({**row, "pair_id": "stale"}) + "\n")
    with pytest.raises(ValueError, match="no longer matches"):
        verified_text_negatives(data, train_rows)
