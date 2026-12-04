import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from rcr.common import bpjdet
from rcr.common.bpjdet import detect_persons, person_slots
from rcr.common.config import load_config
from rcr.proposed import retrieve
from rcr.proposed import train as training
from rcr.proposed.identity import identity_similarity
from rcr.proposed.matching import partial_identity_matching
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.replay import replay_rankings
from rcr.proposed.supervision import align_identities, supplemental_identities

SLOT_SETTINGS = {"head_inside": 0.6, "body_iou": 0.6, "head_iou": 0.3}


def test_distinct_observed_heads_preserve_overlapping_people():
    body = torch.tensor([[0.0, 0.0, 10.0, 20.0]]).repeat(3, 1)
    heads = torch.tensor([[1.0, 1.0, 3.0, 3.0], [7.0, 1.0, 9.0, 3.0]])
    offsets = torch.tensor([[2.0, 2.0], [8.0, 2.0], [4.0, 4.0]])
    scores = torch.tensor([0.8, 0.7, 0.9])
    boxes, observed, valid = person_slots(body, scores, offsets, heads, SLOT_SETTINGS)
    assert len(boxes) == 2
    assert valid.tolist() == [True, True]
    torch.testing.assert_close(observed, heads)
    # Two heads claim one body. The first is the higher-confidence detection.
    competing = torch.tensor([[0.0, 0.0, 3.0, 3.0], [3.0, 1.0, 6.0, 3.0]])
    boxes, observed, valid = person_slots(
        body[:1], scores[:1], offsets[:1], competing, SLOT_SETTINGS
    )
    assert len(boxes) == 1 and valid.tolist() == [True]
    torch.testing.assert_close(observed, competing[:1])
    assert all(
        len(x) == 0
        for x in person_slots(body[:0], scores[:0], offsets[:0], heads, SLOT_SETTINGS)
    )


def test_head_chooses_the_nearest_eligible_regressed_center():
    body = torch.tensor([[0.0, 0.0, 3.0, 10.0], [3.0, 0.0, 12.0, 10.0]])
    scores = torch.tensor([0.9, 0.8])
    heads = torch.tensor([[4.0, 0.0, 8.0, 4.0]])
    points = torch.tensor([[6.0, 2.0], [7.0, 2.0]])
    boxes, observed, valid = person_slots(body, scores, points, heads, SLOT_SETTINGS)
    assert valid.tolist() == [True, False]
    torch.testing.assert_close(boxes, body.flip(0))
    torch.testing.assert_close(observed[valid], heads)

    points[1] = torch.tensor([float("nan"), 2.0])
    boxes, observed, valid = person_slots(body, scores, points, heads, SLOT_SETTINGS)
    torch.testing.assert_close(boxes, body)
    assert not valid.any() and not observed.any()


@pytest.mark.parametrize("separate", [True, False])
def test_head_nms_requires_distinct_learned_support_for_overlapping_heads(separate):
    body = torch.tensor([[0.0, 0.0, 10.0, 20.0]]).repeat(2, 1)
    heads = torch.tensor([[0.0, 0.0, 6.0, 4.0], [3.0, 0.0, 9.0, 4.0]])
    points = torch.tensor(
        [[1.5, 2.0], [7.5, 2.0]] if separate else [[4.25, 2.0], [5.25, 2.0]]
    )
    boxes, observed, valid = person_slots(
        body, torch.tensor([0.9, 0.9]), points, heads, SLOT_SETTINGS
    )
    count = 2 if separate else 1
    assert len(boxes) == count and valid.all()
    torch.testing.assert_close(observed, heads[:count])


def test_head_suppression_runs_only_on_accepted_links():
    body = torch.tensor([[6.0, 0.0, 12.0, 20.0]])
    heads = torch.tensor([[2.0, 0.0, 10.0, 4.0], [6.0, 0.0, 11.0, 4.0]])
    boxes, observed, valid = person_slots(
        body, torch.tensor([0.9]), torch.tensor([[8.0, 2.0]]), heads, SLOT_SETTINGS
    )
    assert len(boxes) == 1 and valid.tolist() == [True]
    torch.testing.assert_close(observed, heads[1:])


def test_detector_decodes_the_bpjdet_link_before_clipping_the_crop(monkeypatch):
    def letterbox(image, size, *, stride):
        return np.zeros((64, 64, 3), dtype=np.uint8), (2.0, 2.0), (8.0, 12.0)

    monkeypatch.setitem(
        sys.modules, "utils.augmentations", SimpleNamespace(letterbox=letterbox)
    )

    class Detector(torch.nn.Module):
        stride = torch.tensor([32])

        def forward(self, image, *, augment):
            assert not augment and image.shape == (1, 3, 64, 64)
            return torch.tensor(
                [
                    [18, 32, 20, 40, 1.0, 0.6, 0.1, 8, 16],
                    [20, 32, 24, 40, 1.0, 0.9, 0.1, 12, 16],
                    [9, 16, 12, 8, 0.5, 0.1, 0.9, 0, 0],
                    [8, 16, 16, 8, 1.0, 0.1, 0.8, 0, 0],
                ]
            )[None], None

    spec = load_config("configs/proposed.yaml")["detector"]
    boxes, observed, valid = detect_persons(
        Detector(), Image.new("RGB", (20, 30)), "cpu", spec
    )
    assert valid.tolist() == [True]
    torch.testing.assert_close(boxes, torch.tensor([[0.0, 0.0, 10.0, 20.0]]))
    torch.testing.assert_close(observed, torch.tensor([[0.0, 0.0, 4.0, 4.0]]))


def test_bpjdet_loader_discards_device_specific_grids(tmp_path, monkeypatch):
    model = torch.nn.Module()
    detector = torch.nn.Module()
    detector.grid = [torch.zeros(1, 1, 8, 8, 2)]
    model.model = torch.nn.ModuleList([detector])
    monkeypatch.setattr(bpjdet, "prepare", lambda: (tmp_path, tmp_path / "weights.pt"))
    monkeypatch.setattr(torch, "load", lambda *a, **kw: {"model": model})
    loaded = bpjdet.load_model("cpu")
    assert not loaded.training and len(detector.grid) == 1
    assert detector.grid[0].numel() == 0


def test_observed_owner_and_single_head_fallback_use_only_verified_ids():
    body = torch.tensor(
        [
            [0.0, 0.0, 10.0, 20.0],
            [0.0, 0.0, 10.0, 20.0],
            [0.0, 0.0, 4.0, 20.0],
            [12.0, 0.0, 20.0, 20.0],
        ]
    )
    observed = torch.tensor(
        [
            [1.0, 1.0, 3.0, 3.0],
            [7.0, 1.0, 9.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    item = {
        "boxes_pixel": body,
        "head_boxes_pixel": observed,
        "head_valid": torch.tensor([True, True, False, False]),
    }
    truth = [
        dict(identity_id=name, x=x, y=1, width=2, height=2)
        for name, x in [("left", 1), ("right", 7), ("single", 15)]
    ]
    labels = align_identities(item, truth)
    assert labels == ["left", "right", None, "single"]
    assert supplemental_identities(item, truth, labels) == [None, None, None, "single"]
    observed[1] = observed[0]
    labels = align_identities(item, truth)
    assert labels[:2].count("left") == 1 and labels[:2].count(None) == 1
    assert labels[2:] == [None, "single"]


def test_observed_head_assignment_maximizes_weight_over_the_image():
    item = {
        "boxes_pixel": torch.tensor([[0.0, 0.0, 14.0, 20.0]]).repeat(2, 1),
        "head_boxes_pixel": torch.tensor(
            [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 8.0, 10.0]]
        ),
        "head_valid": torch.tensor([True, True]),
    }
    truth = [
        dict(identity_id="left", x=0, y=0, width=10, height=10),
        dict(identity_id="right", x=3, y=0, width=10, height=10),
    ]
    # Taking both eligible pairs wins with the default offset. The larger
    # offset makes one strong match and one null the optimal assignment.
    assert align_identities(item, truth) == ["right", "left"]
    assert align_identities(item, truth, settings={"match_offset": 0.40}) == [
        "left",
        None,
    ]
    assert align_identities(item, truth, settings={"head_iou": 0.80}) == [
        "left",
        None,
    ]
    item["boxes_pixel"][0, 2] = 7
    assert align_identities(item, truth) == ["left", None]


def test_headless_fallback_uses_the_single_unclaimed_gt_center():
    item = {
        "boxes_pixel": torch.tensor(
            [
                [0.0, 0.0, 3.0, 20.0],
                [0.0, 0.0, 10.0, 20.0],
                [11.0, 0.0, 14.95, 20.0],
                [13.0, 0.0, 18.0, 20.0],
            ]
        ),
        "head_boxes_pixel": torch.tensor(
            [
                [0.0, 0.0, 2.0, 2.0],
                [0.0, 0.0, 0.0, 0.0],
                [13.7, 0.0, 15.7, 2.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        ),
        "head_valid": torch.tensor([True, False, True, False]),
    }
    truth = [
        dict(identity_id=name, x=x, y=0, width=2, height=2)
        for name, x in (("matched", 0), ("free", 6), ("reserved", 14))
    ]
    # "free" is the only GT still available in slot 1. The observed IoU
    # claim on "reserved" blocks fallback even though its center is outside
    # the linked body.
    labels = align_identities(item, truth)
    assert labels == ["matched", "free", None, None]
    assert supplemental_identities(item, truth, labels) == [
        "matched",
        None,
        None,
        None,
    ]


def test_cross_image_identity_uses_heads_only_when_both_exist():
    # Identical bodies, opposite head vectors and a third headless slot.
    rows = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    expected = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    torch.testing.assert_close(
        identity_similarity("id,jd->ij", rows, rows, body_head=True), expected
    )
    result = partial_identity_matching(
        rows[None, :2],
        rows[None, :2].flip(1),
        torch.eye(2)[None],
        torch.ones(1, 2, dtype=torch.bool),
        body_head=True,
    )
    assert result.indices.tolist() == [[1, 0]]


@pytest.fixture
def body_head_run(tiny_training_run, monkeypatch):
    cfg, cache, _, _ = tiny_training_run
    cfg["train"].update(epochs=3, context_warmup_epochs=1)
    cfg["model"]["fine_matching"].update(
        duplicate_iou=1.0,
        identity_threshold=-1,
    )
    cfg["candidate_ks"] = [1]
    cache.body_head = True
    valid = torch.ones_like(cache.persons[..., :1])
    valid[2] = 0
    cache.persons = torch.cat(
        (cache.persons, cache.persons.flip(-1) * valid, valid), -1
    )
    cache.person_dim = cache.persons.shape[-1]
    original_geometry = cache.load_geometry

    def geometry(index):
        return {
            **original_geometry(index),
            "head_boxes_pixel": torch.tensor([[0.2, 0.1, 0.4, 0.3]]) * valid[index],
            "head_valid": valid[index, :, 0].bool(),
        }

    monkeypatch.setattr(cache, "load_geometry", geometry)
    return cfg, cache


@pytest.mark.parametrize(
    ("tau_bg", "bounded"), [(0.0, False), (-2.0, False), (-2.0, True)]
)
def test_full_model_freezes_base_and_replays_identical_candidates(
    body_head_run, monkeypatch, tau_bg, bounded
):
    cfg, cache = body_head_run
    cfg["retrieval"]["tau_bg"] = tau_bg
    if bounded:
        cfg["model"]["context_topk"] = True
        cfg["retrieval"].update(
            fine_score_mode="bounded",
            context_weight=0.16,
            coverage_weight=0.06,
            fine_coarse_weight=0.125,
        )
    snapshots = []
    mining = []
    evaluate = training._evaluate
    encode_query = RCRModel.encode_query
    mine = training.mine_hard_negatives
    from_config = RCRModel.from_config

    def build(*args, **kwargs):
        model = from_config(*args, **kwargs)
        # Keep both candidates covered so both gates exercise context gradients.
        with torch.no_grad():
            model.grounding.score.bias.fill_(5)
        return model

    monkeypatch.setattr(RCRModel, "from_config", staticmethod(build))

    def check_gate(model, *args, **kwargs):
        assert kwargs["tau_bg"] == tau_bg
        return encode_query(model, *args, **kwargs)

    monkeypatch.setattr(RCRModel, "encode_query", check_gate)

    def observe_mining(samples, cache, tokenizer, text_encoder, model, *args, **kwargs):
        assert snapshots and not model.binding_shared
        assert not any(p.requires_grad for p in model.grounding.parameters())
        assert not any(p.requires_grad for p in text_encoder.parameters())
        mining.append(
            mine(samples, cache, tokenizer, text_encoder, model, *args, **kwargs)
        )
        return mining[-1]

    monkeypatch.setattr(training, "mine_hard_negatives", observe_mining)

    def observe(
        samples,
        data,
        cache,
        tokenizer,
        text_encoder,
        text_cache,
        model,
        *args,
        **kwargs,
    ):
        selection = evaluate(
            samples,
            data,
            cache,
            tokenizer,
            text_encoder,
            text_cache,
            model,
            *args,
            **kwargs,
        )
        base = {
            key: value.detach().clone()
            for key, value in model.named_parameters()
            if key.split(".")[0]
            in {
                "grounding",
                "identity_head",
                "person_proj",
                "visual_proj",
                "state_image_proj",
                "state_text_proj",
            }
        }
        base.update(
            {
                f"text.{key}": value.detach().clone()
                for key, value in text_encoder.named_parameters()
            }
        )
        if model.binding_shared:
            assert selection.best["context_weight"] == 0
        else:
            assert not any(p.requires_grad for p in model.grounding.parameters())
            assert all(p.requires_grad for p in model.reasoner.parameters())
        snapshots.append(
            (base, selection.output, model.reasoner.score[-1].weight.detach().clone())
        )
        return selection

    monkeypatch.setattr(training, "_evaluate", observe)
    checkpoint = training.train(cfg)
    history = [
        json.loads(row)
        for row in (checkpoint.parent / "history.jsonl").read_text().splitlines()
    ]
    assert [row["phase"] for row in history] == ["warmup", "context", "context"]
    assert len(mining) == (2 if bounded else 1)
    evidence_base = snapshots[0][1]
    for base, ranking, _ in snapshots[1:]:
        torch.testing.assert_close(base, snapshots[0][0], rtol=0, atol=0)
        for key in ("coarse_topm", "coarse_topm_scores"):
            torch.testing.assert_close(
                ranking[key], snapshots[0][1][key], rtol=0, atol=0
            )
        for key in ("coverage", "fafa_binding"):
            torch.testing.assert_close(ranking[key], evidence_base[key], rtol=0, atol=0)
    assert not torch.equal(snapshots[0][2], snapshots[-1][2])
    selected = yaml.safe_load((checkpoint.parent / "selected.yaml").read_text())
    expected = max(history, key=lambda row: row["val_checkpoint_score"])
    assert torch.load(checkpoint, weights_only=True)["epoch"] == expected["epoch"]
    if expected["phase"] == "warmup":
        assert selected["retrieval"]["context_weight"] == 0
    monkeypatch.setattr(retrieve, "load_rcr_data", training.load_rcr_data)
    monkeypatch.setattr(retrieve, "GalleryCache", training.GalleryCache)
    monkeypatch.setattr(
        retrieve, "check_query_text_config", training.check_query_text_config
    )
    monkeypatch.setattr(retrieve, "check_cache_config", training.check_cache_config)
    saved = torch.load(
        checkpoint.parent / "selected/val/rankings.pt", weights_only=True
    )
    fresh = retrieve.retrieve(selected)
    off = replay_rankings(saved, context_weight=0)
    assert torch.equal(replay_rankings(saved)["rankings"], fresh["rankings"])
    if bounded:
        assert not snapshots[0][1]["context"].count_nonzero()
        assert torch.equal(off["rankings"], snapshots[0][1]["rankings"])
    assert off["score_config"]["context_weight"] == 0
    for key in (
        "coarse_topm",
        "coarse_topm_scores",
        "context",
        "coverage",
        "fafa_binding",
    ):
        torch.testing.assert_close(fresh[key], saved[key], rtol=0, atol=0)
        torch.testing.assert_close(off[key], saved[key], rtol=0, atol=0)


@pytest.mark.parametrize("bounded", [False, True])
def test_resumed_context_uses_exact_frozen_base_and_reasoner(
    body_head_run, monkeypatch, bounded
):
    cfg, _ = body_head_run
    if bounded:
        cfg["model"]["context_topk"] = True
        cfg["retrieval"].update(fine_score_mode="bounded", context_weight=0.16)
        cfg["train"]["fit_context_scale"] = True
    reference = training.train(cfg)
    cfg["output"]["dir"] += "-interrupted"
    evaluate = training._evaluate

    def stop_during_context(*args, **kwargs):
        model = args[6]
        if not model.binding_shared and (not bounded or args[9] == 3):
            raise RuntimeError("interrupt after context optimizer step")
        return evaluate(*args, **kwargs)

    with monkeypatch.context() as interrupt:
        interrupt.setattr(training, "_evaluate", stop_during_context)
        with pytest.raises(RuntimeError, match="interrupt after context"):
            training.train(cfg)
    resumed = training.train(cfg, resume="auto")
    for filename in ("last.pt", "best.pt"):
        original = torch.load(reference.parent / filename, weights_only=True)
        recovered = torch.load(resumed.parent / filename, weights_only=True)
        assert original["epoch"] == recovered["epoch"]
        torch.testing.assert_close(
            original["model"], recovered["model"], rtol=0, atol=0
        )
    assert (reference.parent / "history.jsonl").read_text() == (
        resumed.parent / "history.jsonl"
    ).read_text()
    if bounded:
        pool = "mining/epoch_003/hard_negatives.json"
        assert (reference.parent / pool).read_bytes() == (
            resumed.parent / pool
        ).read_bytes()
        saved_fit = json.loads((resumed.parent / "context_scale.json").read_text())
        assert saved_fit["train_covered_semantic_scores"] > 0
        assert (
            torch.load(resumed.parent / "last.pt", weights_only=True)["config"][
                "retrieval"
            ]["context_scale"]
            == saved_fit["context_scale"]
        )


def test_warmup_base_import_skips_warmup_and_resumes_without_source(
    body_head_run, monkeypatch, tmp_path
):
    cfg, _ = body_head_run
    old = torch.load(training.train(cfg), weights_only=True)
    old["architecture_version"] = "fafa-aligned-pair-cls-v11"
    # A historical context checkpoint has independent, already trained target weights.
    for name, tensor in old["model"].items():
        if name.split(".")[0] in {"reasoning_binding", "composition", "reasoner"}:
            tensor.fill_(float("nan"))
    source = tmp_path / "previous.pt"
    torch.save(old, source)
    cfg["output"]["dir"] += "-target"
    cfg["train"]["seed"] += 1
    mine = training.mine_hard_negatives

    def inspect(samples, cache, tokenizer, text, model, *args, **kwargs):
        for name, p in model.named_parameters():
            if name.split(".")[0] in model.matching_base_modules:
                assert not p.requires_grad
                torch.testing.assert_close(p, old["model"][name], rtol=0, atol=0)
        torch.testing.assert_close(
            model.reasoning_binding.state_dict(),
            model.grounding.binding.state_dict(),
            rtol=0,
            atol=0,
        )
        assert all(p.requires_grad for p in model.reasoning_binding.parameters())
        assert all(torch.isfinite(p).all() for p in model.composition.parameters())
        assert not any(p.requires_grad for p in text.parameters())
        torch.testing.assert_close(
            text.proj.state_dict(), old["text_encoder"]["projection"]
        )
        return mine(samples, cache, tokenizer, text, model, *args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(training, "mine_hard_negatives", inspect)
        best = training.train(cfg, warmup_base=source)
    expected = torch.load(best, weights_only=True)
    assert expected["warmup_base_sha256"] == training.sha256_file(source)
    assert expected["architecture_version"] == RCRModel.architecture_version
    history = (best.parent / "history.jsonl").read_bytes()
    assert [json.loads(line)["epoch"] for line in history.splitlines()] == [2, 3]
    cfg["output"]["dir"] += "-interrupted"

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupt first context validation")

    with monkeypatch.context() as ctx:
        ctx.setattr(training, "_evaluate", interrupt)
        with pytest.raises(RuntimeError, match="interrupt first context validation"):
            training.train(cfg, warmup_base=source)
    source.unlink()
    resumed = training.train(cfg, resume="auto")
    actual = torch.load(resumed, weights_only=True)
    assert actual["warmup_base_sha256"] == expected["warmup_base_sha256"]
    torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
    assert (resumed.parent / "history.jsonl").read_bytes() == history
