"""Per-crop ownership, FAFA shortlisting and condition-aligned inference."""

import math

import pytest
import torch

from rcr.proposed.matching import exclusive_membership, matching_settings


def test_crop_posterior_selects_one_owner_and_keeps_group_members():
    logits = torch.tensor([[[4.0, 3.0, 3.0, 0.0, -2.0], [3.0, 2.0, 3.0, -1.0, -2.0]]])
    subjects = torch.tensor([[True, True]])
    probs = torch.cat((torch.zeros(1, 1, 5), logits), 1).softmax(1)
    member = exclusive_membership(logits, subjects)
    assert (member > 0).tolist() == [[[True, True, True, False, False], [False] * 5]]
    torch.testing.assert_close(member[:, 0, :3], probs[:, 1, :3])
    # A second, unrelated crop cannot change the first crop's owner.
    torch.testing.assert_close(
        member[..., :1], exclusive_membership(logits[..., :1], subjects)
    )
    tau_bg = -2.0
    relaxed = exclusive_membership(logits, subjects, tau_bg=tau_bg)
    # The equality case still belongs to background. The gate changes only support.
    assert (relaxed > 0).tolist() == [[[True, True, True, True, False], [False] * 5]]
    torch.testing.assert_close(relaxed[:, 0, :4], probs[:, 1, :4])
    torch.testing.assert_close(relaxed[..., :3], member[..., :3], rtol=0, atol=0)


def test_relaxed_ownership_keeps_duplicate_selection_priority():
    logits = torch.tensor([[[0.0, 3.0], [-10.0, 2.4]]])
    boxes = torch.tensor([[[0.0, 0.0, 1.0, 1.0]] * 2])
    subjects = torch.tensor([[True, True]])
    weights = exclusive_membership(logits, subjects, boxes=boxes, tau_bg=-2.0)
    assert (weights > 0).tolist() == [[[True, False], [False, False]]]
    assert weights[0, 0, 0] == pytest.approx(1 / (2 + math.exp(-10)))


def test_crop_posterior_uses_map_even_below_half_and_masks_padding():
    logits = torch.tensor(
        [
            [[0.1, float("nan")], [0.09, float("nan")]],
            [[-2.0, 1.0], [float("nan"), float("nan")]],
        ]
    )
    subjects = torch.tensor([[True, True], [True, False]])
    valid = torch.tensor([[True, False], [True, True]])
    member = exclusive_membership(logits, subjects, valid)
    assert member.isfinite().all()
    assert 0 < member[0, 0, 0] < 0.5
    assert (member > 0).tolist() == [
        [[True, False], [False, False]],
        [[False, True], [False, False]],
    ]
    assert exclusive_membership(logits[..., :0], subjects).shape == (2, 2, 0)
    assert not exclusive_membership(logits, torch.zeros_like(subjects)).any()
    with pytest.raises(ValueError, match="unknown fine_matching"):
        matching_settings({"owner_mode": "crop_log_softmax"})


def _evidence():
    from rcr.proposed.cache.scene import SceneEvidence

    gen = torch.Generator().manual_seed(81)
    boxes = torch.tensor(
        [[[0.10, 0.1, 0.25, 0.45], [0.45, 0.2, 0.95, 0.7], [0, 0, 0, 0]]]
    )
    return SceneEvidence(
        torch.randn(1, 64, 8, generator=gen),
        torch.ones(1, 64, dtype=torch.bool),
        torch.randn(1, 3, 6, 8, generator=gen),
        torch.tensor([[True, True, False]])[..., None].expand(-1, -1, 6).clone(),
        boxes,
        boxes * 0.6,
        torch.tensor([[True, False, False]]),
    )


def _model():
    from rcr.proposed.nn.model import RCRModel

    torch.manual_seed(47)
    return RCRModel(
        16,
        4,
        4,
        input_dim=8,
        text_input_dim=768,
        person_input_dim=7,
        identity_hidden_dim=6,
    ).eval()


@pytest.mark.parametrize(
    "case,subjects", [("INDIVIDUAL", 1), ("GROUP", 1), ("DUAL", 2), ("RELATIONAL", 2)]
)
def test_grounding_uses_only_siglip_and_supports_multiple_members(case, subjects):
    model = _model()
    evidence = _evidence()
    persons = torch.randn(1, 3, 7)
    mask = torch.tensor([[True, case != "INDIVIDUAL", False]])
    gen = torch.Generator().manual_seed(111)
    text = {
        "selections": torch.randn(1, subjects, 3, 768, generator=gen),
        "selection_mask": torch.ones(1, subjects, 3, dtype=torch.bool),
        "subject_mask": torch.ones(1, subjects, dtype=torch.bool),
    }
    tau = -100
    query = model.encode_query(evidence, persons, mask, text, tau_bg=tau)
    changed = model.encode_query(
        evidence,
        persons + 100,
        mask,
        {**text, "change": torch.randn(1, 4, 768)},
        tau_bg=tau,
    )
    torch.testing.assert_close(query.logits, changed.logits, rtol=0, atol=0)
    torch.testing.assert_close(query.membership, changed.membership, rtol=0, atol=0)
    assert query.membership.shape == (1, subjects, 3)
    assert not query.membership[..., 2].any()
    assert (query.membership > 0).sum() == mask.sum()
    assert ((query.membership > 0).sum(1) <= 1).all()
    assert torch.equal(query.person_mask, mask)
    assert query.detection_indices.tolist() == [
        [0, 1 if case != "INDIVIDUAL" else -1, -1]
    ]


def test_identity_original_projection_and_matching_outcomes():
    from rcr.proposed.matching import partial_identity_matching
    from rcr.proposed.nn.model import QueryEncoding

    model = _model()
    people = torch.tensor([[[1.0, 0, 0, 0, 1, 0, 1], [0, 1, 0, torch.nan, 0, 0, 0]]])
    identity = model.encode_identity(people)
    body = model.identity_head(model.person_proj(people[..., :3]))
    head = model.identity_head(
        model.person_proj(people[..., 3:6].masked_fill(~people[..., -1:].bool(), 0))
    )
    torch.testing.assert_close(identity, torch.cat((body, head, people[..., -1:]), -1))
    member = torch.tensor([[[0.8, 0.6]]])
    case = torch.ones(1, 1, dtype=torch.bool)
    mask = torch.ones(1, 2, dtype=torch.bool)
    query = QueryEncoding(
        torch.ones_like(member), identity, member, case, _evidence().boxes[:, :2], mask
    )
    target = identity.flip(1)
    expected = partial_identity_matching(
        identity,
        target,
        member,
        case,
        mask,
        body_head=True,
        **model.fine_matching,
    )
    actual = model.match_target(query, target, None, mask)
    assert actual.indices.tolist() == expected.indices.tolist() == [[1, 0]]
    torch.testing.assert_close(actual.coverage, expected.coverage, rtol=0, atol=0)


def test_context_subject_renaming_role_swap_detection_order_and_masks(tmp_path):
    from dataclasses import replace

    from rcr.proposed.nn.encoders import QueryTextCache
    from tests.helpers import write_text_features

    original = {
        "sample_id": "direction",
        "subjects": [{"subject_id": 1}, {"subject_id": 2}],
        "final_desc": (
            "Identify Subject 1 as the left man and Subject 2 as the right man"
        ),
        "final_change": (
            "then retrieve target images where Subject 1 hands a ball to Subject 2"
        ),
    }
    renamed = {
        **original,
        "subjects": [{"subject_id": 2}, {"subject_id": 7}],
        "final_desc": (
            "Identify Subject 2 as the left man and Subject 7 as the right man"
        ),
        "final_change": (
            "then retrieve target images where Subject 2 hands a ball to Subject 7"
        ),
    }
    swapped = {
        **original,
        "final_change": (
            "then retrieve target images where Subject 2 hands a ball to Subject 1"
        ),
    }
    reversed_slots = {
        **original,
        "subjects": list(reversed(original["subjects"])),
        "final_desc": (
            "Identify Subject 2 as the right man and Subject 1 as the left man"
        ),
    }
    write_text_features(tmp_path / "text", [original, renamed, swapped, reversed_slots])
    text = QueryTextCache(tmp_path / "text")
    model = _model()
    reference = _evidence()
    scene = replace(
        reference, scene=reference.scene.roll(1, 1), roi=reference.roi.roll(1, -1)
    )
    membership = torch.tensor([[[0.8, 0, 0], [0, 0.6, 0]]])
    assign = torch.tensor([[1, 0, -1]])
    rows = torch.tensor([0])

    def score(
        sample, reference=reference, target=scene, member=membership, indices=assign
    ):
        condition = model.prepare_context(
            text.batch([sample], selections=False), reference, member, rows
        )
        return model.score_aligned_context(condition, target, rows, rows, indices)

    expected = score(original)
    assert torch.equal(expected, score(renamed))
    torch.testing.assert_close(
        expected, score(reversed_slots, member=membership.flip(1)), atol=1e-6, rtol=0
    )
    assert (expected - score(swapped)).abs().item() > 1e-5

    def permute(evidence, order):
        return replace(
            evidence,
            **{
                key: getattr(evidence, key)[:, order]
                for key in ("roi", "roi_mask", "boxes", "heads", "head_valid")
            },
        )

    order = torch.tensor([2, 0, 1])
    torch.testing.assert_close(
        expected,
        score(
            original,
            permute(reference, order),
            permute(scene, order),
            membership[:, :, order],
            assign[:, order],
        ),
        atol=1e-6,
        rtol=0,
    )
    poison = _evidence()
    poison.roi[:, 2].fill_(torch.nan)
    poison.boxes[:, 2].fill_(torch.nan)
    poison.heads[:, 2].fill_(torch.nan)
    torch.testing.assert_close(
        expected, score(original, reference=poison), atol=1e-6, rtol=0
    )
    assert torch.equal(
        score(original, indices=torch.full_like(assign, -1)), torch.zeros(1)
    )
    empty = permute(reference, [])
    assert torch.equal(
        score(original, empty, empty, membership[:, :, :0], assign[:, :0]),
        torch.zeros(1),
    )


def test_native_fda_and_intentionally_missing_coarse_detections():
    import torch.nn.functional as F

    from rcr.proposed.scores import FDA_MISSING, native_fda_scores

    torch.manual_seed(199)
    queries = F.normalize(torch.randn(5, 4), dim=-1)
    gallery = F.normalize(torch.randn(3, 2, 6, 4), dim=-1)
    mask = torch.tensor([[True, True], [True, False], [False, False]])
    actual = native_fda_scores(queries, gallery, mask, 3)
    manual = torch.tensor(
        [
            [
                max(
                    (
                        float((gallery[i, j] @ q).topk(3).values.mean())
                        for j, valid in enumerate(row)
                        if valid
                    ),
                    default=FDA_MISSING,
                )
                for i, row in enumerate(mask)
            ]
            for q in queries
        ]
    )
    torch.testing.assert_close(actual, manual)


def test_frozen_context_can_run_with_no_fafa_embedding_reads(
    cached_workflow, monkeypatch
):
    from rcr.common.data import load_rcr_data, split_image_ids, split_samples
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.nn.encoders import QueryTextCache
    from rcr.proposed.nn.model import RCRModel
    from rcr.proposed.ranking import (
        prepare_shortlists,
        retrieval_settings,
        retrieve_rankings,
    )

    cfg = cached_workflow
    data = load_rcr_data(cfg["data"]["final_dir"])
    gallery = split_image_ids(data, "train")
    rows = split_samples(data, "train")
    cache = GalleryCache(**gallery_cache_options(cfg))
    text = QueryTextCache(cfg["data"]["text_cache"])
    model = RCRModel.from_config(
        cfg["model"], input_dim=768, text_input_dim=768, person_input_dim=7
    )
    settings = retrieval_settings(cfg["retrieval"])
    device = torch.device("cpu")
    fixed = prepare_shortlists(
        rows, cache, text, model, device, gallery, settings, description="test"
    )
    assert fixed["rows"][rows[0]["sample_id"]]["coverage"].max() > 0
    reference = retrieve_rankings(
        rows, cache, text, model, device, gallery_ids=gallery, fixed=fixed, **settings
    )

    def forbidden(*args):
        pytest.fail("context requested FAFA or recomputed an assignment")

    for key in ("native_queries", "native_targets", "load_persons"):
        monkeypatch.setattr(cache, key, forbidden)
    monkeypatch.setattr(model, "encode_identity", forbidden)
    monkeypatch.setattr(model, "match_target", forbidden)
    actual = retrieve_rankings(
        rows, cache, text, model, device, gallery_ids=gallery, fixed=fixed, **settings
    )
    torch.testing.assert_close(reference["context"], actual["context"], rtol=0, atol=0)
    assert (actual["context_contribution"][actual["coverage"] == 0] == 0).all()
    assert torch.equal(actual["matched_indices"], reference["matched_indices"])


def test_change_text_never_changes_fixed_identity_and_target_permutation():
    model = _model()
    evidence = _evidence()
    people = torch.eye(7)[:3][None]
    mask = torch.tensor([[True, True, False]])
    text = {
        "selections": torch.ones(1, 1, 1, 768),
        "selection_mask": torch.ones(1, 1, 1, dtype=torch.bool),
        "subject_mask": torch.ones(1, 1, dtype=torch.bool),
        "change": torch.ones(1, 6, 768),
    }
    original = model.encode_query(evidence, people, mask, text, tau_bg=-100)
    changed = model.encode_query(
        evidence, people, mask, {**text, "change": -text["change"]}, tau_bg=-100
    )
    permutation = torch.tensor([2, 0, 1])
    before = model.match_target(original, original.identity, evidence.boxes, mask)
    after = model.match_target(
        changed,
        changed.identity[:, permutation],
        evidence.boxes[:, permutation],
        mask[:, permutation],
    )
    assert before.indices.tolist() == [[0, 1, -1]]
    recovered = permutation[after.indices.clamp_min(0)].masked_fill(
        after.indices < 0, -1
    )
    assert torch.equal(recovered, before.indices)
    assert torch.equal(after.coverage, before.coverage)


def test_context_reads_each_matched_group_member_and_masks_the_missing():
    from dataclasses import replace

    model = _model()
    reference = _evidence()
    target = replace(reference, roi=reference.roi.detach().clone().requires_grad_())
    text = {
        "change": torch.randn(1, 4, 768),
        "change_mask": torch.ones(1, 4, dtype=torch.bool),
        "subject_token_mask": torch.tensor([[[True, False, False, False]]]),
        "subject_mask": torch.ones(1, 1, dtype=torch.bool),
    }
    rows = torch.tensor([0])
    query = model.prepare_context(
        text, reference, torch.tensor([[[0.8, 0.7, 0.6]]]), rows
    )
    model.score_aligned_context(
        query, target, rows, rows, torch.tensor([[0, 1, -1]])
    ).sum().backward()
    assert target.roi.grad[0, 0].abs().sum() > 0
    assert target.roi.grad[0, 1].abs().sum() > 0
    assert not target.roi.grad[0, 2].count_nonzero()


def test_top_500_uses_one_fda_pass_for_all_query_batches(monkeypatch):
    from dataclasses import replace

    from rcr.proposed.ranking import retrieval_settings, retrieve_rankings

    image_ids = [f"image-{i}" for i in range(506)]
    reference = _evidence()
    reference = replace(
        reference,
        **{
            key: getattr(reference, key)[:, :1]
            for key in ("roi", "roi_mask", "boxes", "heads", "head_valid")
        },
    )
    read = []
    matches = []

    class Cache:
        by_id = {key: i for i, key in enumerate(image_ids)}
        mask = torch.ones(len(image_ids), 1, dtype=torch.bool)

        def load_evidence(self, indices):
            return reference.index_select(torch.zeros(len(indices), dtype=torch.long))

        def load_persons(self, indices):
            return torch.ones(len(indices), 1, 7), self.mask[indices]

        def load_packed_persons(self, indices):
            people, mask = self.load_persons(indices)
            return people[:, 0], torch.arange(len(indices)), mask

        def native_queries(self, samples, width):
            return torch.ones(len(samples), 1, width, 4)

        def native_targets(self, indices, width):
            read.extend(indices.tolist())
            return torch.ones(len(indices), width, 6, 4)

    class Text:
        def batch(self, samples, **_):
            count = len(samples)
            return {
                "selections": torch.ones(count, 1, 1, 768),
                "selection_mask": torch.ones(count, 1, 1, dtype=torch.bool),
                "subject_mask": torch.ones(count, 1, dtype=torch.bool),
            }

    samples = [
        {
            "sample_id": f"query-{j}",
            "query_image_id": image_ids[j],
            "subjects": [{"subject_id": 1}],
            "final_desc": "Identify Subject 1 as the person in red",
            "final_change": "then retrieve target images where Subject 1 waves",
        }
        for j in range(2)
    ]
    model = _model()
    model.fine_matching["duplicate_iou"] = 1.0
    match = model.match_target

    def count(query, target, boxes, mask):
        matches.append(len(target))
        return match(query, target, boxes, mask)

    monkeypatch.setattr(model, "match_target", count)
    settings = retrieval_settings({"tau_bg": -100, "query_batch_size": 1})
    result = retrieve_rankings(
        samples,
        Cache(),
        Text(),
        model,
        torch.device("cpu"),
        gallery_ids=image_ids,
        compute_context=False,
        **settings,
    )
    assert sorted(read) == list(range(len(image_ids)))
    assert sum(matches) == 1000
    assert result["coarse_topm"].shape == (2, 500)
    assert torch.equal(result["rankings"][:, 500:], result["coarse_rankings"][:, 500:])
    from rcr.proposed.replay import validate_artifact

    validate_artifact(result)
