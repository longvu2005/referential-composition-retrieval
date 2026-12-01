import json

import pytest
import torch
import yaml

from rcr.common.bpjdet import person_slots
from rcr.proposed import retrieve
from rcr.proposed import train as training
from rcr.proposed.identity import identity_similarity
from rcr.proposed.matching import partial_identity_matching
from rcr.proposed.replay import replay_rankings
from rcr.proposed.supervision import align_identities, supplemental_identities


def test_distinct_observed_heads_preserve_overlapping_people():
    body = torch.tensor([[0.0, 0.0, 10.0, 20.0]]).repeat(3, 1)
    heads = torch.tensor([[1.0, 1.0, 3.0, 3.0], [7.0, 1.0, 9.0, 3.0]])
    offsets = torch.tensor([[2.0, 2.0], [8.0, 2.0], [4.0, 4.0]])
    scores = torch.tensor([0.8, 0.7, 0.9])
    settings = {"head_inside": 0.6, "body_iou": 0.6}
    boxes, observed, valid = person_slots(body, scores, offsets, heads, settings)
    assert len(boxes) == 2
    assert valid.tolist() == [True, True]
    torch.testing.assert_close(observed, heads)
    # Two credible heads point at a single proposal. Keep only its body view.
    boxes, observed, valid = person_slots(
        body[:1],
        scores[:1],
        offsets[:1],
        torch.tensor([[0.0, 0.0, 3.0, 3.0], [3.0, 1.0, 6.0, 3.0]]),
        settings,
    )
    assert len(boxes) == 1 and valid.tolist() == [False]
    assert observed.count_nonzero() == 0
    assert all(
        len(x) == 0
        for x in person_slots(body[:0], scores[:0], offsets[:0], heads, settings)
    )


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
    assert align_identities(item, truth) == [None, None, None, "single"]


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
        selection_threshold=0.0001,
        background_logit=-20,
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


def test_full_model_freezes_base_and_replays_identical_candidates(
    body_head_run, monkeypatch
):
    cfg, cache = body_head_run
    snapshots = []
    evaluate = training._evaluate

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
    for base, ranking, _ in snapshots[1:]:
        torch.testing.assert_close(base, snapshots[0][0], rtol=0, atol=0)
        for key in ("coarse_topm", "coarse_topm_scores", "coverage", "fafa_binding"):
            torch.testing.assert_close(
                ranking[key], snapshots[0][1][key], rtol=0, atol=0
            )
    assert not torch.equal(snapshots[0][2], snapshots[-1][2])
    selected = yaml.safe_load((checkpoint.parent / "selected.yaml").read_text())
    assert torch.load(checkpoint, weights_only=True)["epoch"] > 1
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


def test_resumed_context_uses_exact_frozen_base_and_reasoner(
    body_head_run, monkeypatch
):
    cfg, _ = body_head_run
    reference = training.train(cfg)
    cfg["output"]["dir"] += "-interrupted"
    evaluate = training._evaluate

    def stop_during_context(*args, **kwargs):
        model = args[6]
        if not model.binding_shared:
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
