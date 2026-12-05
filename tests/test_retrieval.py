"""Retrieval scores, pooling, calibration, replay and frozen selection."""

import copy
import json
import math
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from rcr.common.config import load_config
from rcr.common.data import split_fingerprint
from rcr.common.io import save_results, sha256_file
from rcr.evaluation.evaluate import evaluate_retrieval_output, selection_metrics
from rcr.evaluation.runner import evaluate_run
from rcr.proposed import calibration, ranking, retrieve
from rcr.proposed import train as training
from rcr.proposed.cache.native import (
    MatchedTargetTokens,
    NativeTargetBatch,
    load_context_tokens,
)
from rcr.proposed.contracts import (
    ARCHITECTURE_VERSION,
    BASELINE_ARCHITECTURE_VERSION,
    CALIBRATED_RETRIEVAL_KEYS,
    SELECTED_RETRIEVAL_KEYS,
)
from rcr.proposed.matching import (
    PersonMatching,
    exclusive_membership,
    matching_settings,
)
from rcr.proposed.nn.model import QueryEncoding, RCRModel
from rcr.proposed.nn.reasoning import FineReasoner, TargetPersonBuilder
from rcr.proposed.ranking import SCORE_SCHEMA_VERSION
from rcr.proposed.replay import replay_rankings
from rcr.proposed.scores import POOLING_MODES, pool_fafa_scores
from tests.helpers import _add_gallery_image, _rank, _sample

# Fine scores, shortlist ranking and replay.


def test_fine_score_matches_independent_reference():
    binding = torch.tensor([0.5, -0.4, 0.1, 0.8], dtype=torch.float64)
    context = torch.tensor([7.0, 2.0, -4.0, 5.0], dtype=torch.float64)
    coverage = torch.tensor([0.1, 1.0, 0.0, 0.8], dtype=torch.float64)
    scale, weight = 1.7, 0.03
    result = ranking.fine_score_components(
        binding, context, coverage, scale, context_weight=weight
    )
    expected = [
        scale * float(b) + 0.04 * float(c) + weight * float(v)
        for b, v, c in zip(binding, context, coverage, strict=True)
    ]
    torch.testing.assert_close(result["fine_scores"], torch.tensor(expected))
    assert all(value.dtype == torch.float32 for value in result.values())


def test_pair_score_has_unsaturated_local_gradients_and_coverage_bonus():
    raw = torch.tensor([-100.0, -4.42, 0.0, 4.0, 100.0], requires_grad=True)
    coverage = torch.linspace(0, 1, len(raw), requires_grad=True)
    full = ranking.fine_score_components(torch.zeros_like(raw), raw, coverage, 1.0)[
        "fine_scores"
    ]
    single = ranking.fine_score_components(
        torch.zeros_like(raw[:1]), raw[:1], coverage[:1], 1.0
    )["fine_scores"]
    torch.testing.assert_close(full[:1], single, rtol=0, atol=0)
    raw_grad, coverage_grad = torch.autograd.grad(full.sum(), (raw, coverage))
    torch.testing.assert_close(raw_grad, torch.full_like(raw, 0.1), rtol=0, atol=0)
    torch.testing.assert_close(
        coverage_grad, torch.full_like(raw, 0.04), rtol=0, atol=0
    )


def test_fusion_matches_fp64_reference_and_preserves_ties_and_tail():
    fine = torch.tensor([0.6, 0.6001, 0.2, 0.3])
    coarse = torch.tensor([1.0, 2.0, 0.0, -torch.inf])
    actual = ranking.fuse_fine_coarse_scores(fine, coarse, 0.15)
    valid = coarse.isfinite()
    f, c = fine[valid].double(), coarse[valid].double()
    expected = (f - f.mean()) / f.std(unbiased=False)
    expected += 0.15 * (c - c.mean()) / c.std(unbiased=False)
    torch.testing.assert_close(actual[valid].double(), expected, atol=2e-6, rtol=2e-6)
    assert actual[-1].isneginf()
    assert torch.equal(actual.argsort(descending=True), torch.tensor([1, 0, 2, 3]))
    assert torch.equal(ranking.fuse_fine_coarse_scores(fine, coarse, 0), fine)
    assert (
        ranking.fuse_fine_coarse_scores(fine, torch.full_like(coarse, -torch.inf), 0.15)
        .isneginf()
        .all()
    )
    constant = torch.full((3,), 0.1)
    tied = ranking.fuse_fine_coarse_scores(constant, constant, 0.15)
    assert torch.equal(tied, torch.zeros(3))
    order = torch.tensor([3, 1, 2, 4, 0])
    assert torch.equal(ranking.rerank_topm(order, order[:3], tied), order)
    reordered = ranking.rerank_topm(order, order[:3], torch.tensor([0.0, 2.0, 1.0]))
    assert reordered.tolist() == [1, 2, 3, 4, 0]
    for bad in (float("nan"), float("inf"), -0.1):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            ranking.fuse_fine_coarse_scores(fine, coarse, bad)


def test_batched_calibration_normalization_matches_each_replay_row_exactly():
    generator = torch.Generator().manual_seed(1812)
    scores = torch.randn(37, 23, generator=generator, dtype=torch.float64)
    support = torch.rand(37, 23, generator=generator) > 0.4
    support[0] = False
    support[1] = True
    scores[1] = 0.1
    support[2] = False
    support[2, 7] = True
    scores[3] = 1e30
    scores = scores.masked_fill(~support, torch.nan)
    expected = torch.stack(
        [
            ranking.normalize_fusion_scores(row, valid)
            for row, valid in zip(scores, support, strict=True)
        ]
    )
    actual = ranking.normalize_fusion_rows(scores, support)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    scores[1, 0] = torch.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        ranking.normalize_fusion_rows(scores, support)


def test_complete_topm_is_independent_of_inference_chunks(tiny_ranker):
    first = _rank(
        tiny_ranker,
        fine_batch_size=1,
        identity_batch_size=1,
        coarse_batch_size=1,
    )
    second = _rank(
        tiny_ranker,
        fine_batch_size=5,
        identity_batch_size=6,
        coarse_batch_size=6,
    )
    for key in ("coarse_rankings", "fine_rankings", "rankings", "fafa_rankings"):
        assert torch.equal(first[key], second[key])
    for key in (
        "coarse_topm_scores",
        "fine_scores",
        "context_contribution",
    ):
        torch.testing.assert_close(first[key], second[key], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("top_m", [1, 4])
def test_save_load_and_replay_topm_contract(tiny_ranker, tmp_path, top_m):
    output = _rank(tiny_ranker, top_m=top_m)
    save_results(tmp_path, output, {"score_schema_version": SCORE_SCHEMA_VERSION})
    loaded = torch.load(tmp_path / "rankings.pt", weights_only=True)
    replayed = replay_rankings(loaded)
    m = min(top_m, len(output["gallery_ids"]) - 1)
    for field in (
        "coarse_topm_scores",
        "context_contribution",
        "fine_scores",
        "fused_topm_scores",
        "coverage_bonus",
        "fafa_binding",
        "context",
        "coverage",
        *(f"binding_{mode}" for mode in POOLING_MODES),
    ):
        assert loaded[field].shape == (2, m)
        assert loaded[field].dtype == torch.float32
        assert torch.equal(replayed[field], loaded[field])
    assert (
        loaded["score_schema_version"]
        == loaded["schema_version"]
        == SCORE_SCHEMA_VERSION
    )
    assert torch.equal(loaded["rankings"][:, m:], loaded["coarse_rankings"][:, m:])
    for field in ("rankings", "fine_rankings", "fafa_rankings"):
        assert loaded[field].dtype == replayed[field].dtype == torch.int32
        assert torch.equal(loaded[field], replayed[field])
        for sample, row in zip(tiny_ranker[3], loaded[field], strict=True):
            assert len(row) == len(set(row.tolist())) == 5
            assert {loaded["gallery_ids"][j] for j in row} == set(
                loaded["gallery_ids"]
            ) - {sample["query_image_id"]}
    assert {
        "positive_image_ids",
        "case_type",
        "identity_ids",
        "identity_scores",
        "state_scores",
    }.isdisjoint(loaded)
    (tmp_path / "metrics.json").write_text('{"old": true}')
    save_results(tmp_path, replayed, {})
    assert not (tmp_path / "metrics.json").exists()
    assert not (tmp_path / ".history").exists()
    assert torch.equal(
        torch.load(tmp_path / "rankings.pt", weights_only=True)["rankings"],
        replayed["rankings"],
    )


def test_fusion_keeps_unsupported_gallery_candidates_last(tiny_ranker):
    cache = tiny_ranker[0]
    cache.mask[cache.by_id["vn"]] = False
    output = _rank(tiny_ranker, top_m=20)
    masked = output["coarse_topm"] == cache.by_id["vn"]
    assert masked.sum() == 2
    assert torch.isneginf(output["coarse_topm_scores"][masked]).all()
    assert torch.isfinite(output["fine_scores"]).all()
    assert torch.isneginf(output["fused_topm_scores"][masked]).all()
    assert (output["rankings"][:, -1] == cache.by_id["vn"]).all()
    assert torch.equal(replay_rankings(output)["rankings"], output["rankings"])


def test_every_split_only_fine_scores_the_shortlist(tiny_ranker, monkeypatch):
    cache, model, _, samples, _ = tiny_ranker
    pairs = []
    original = model.score_target

    def counted(query, scene, *args, **kwargs):
        pairs.extend(scene[:, 0, 0].tolist())
        return original(query, scene, *args, **kwargs)

    monkeypatch.setattr(model, "score_target", counted)
    output = _rank(tiny_ranker, top_m=1)
    assert len(pairs) == len(samples)
    assert output["fafa_binding"].shape == (len(samples), 1)
    assert len(cache.image_ids) - 1 == output["rankings"].shape[1]


def test_ranking_ignores_case_identities_positives_and_cardinality(
    tiny_ranker, monkeypatch
):
    original = _rank(tiny_ranker)
    cache, model, text, samples, settings = tiny_ranker
    changed = copy.deepcopy(samples)
    for sample in changed:
        sample["case_type"] = "untrusted"
        sample["positive_image_ids"] = ["untrusted"]
        sample["target_image_id"] = "untrusted"
        sample["subjects"][0].update(identity_ids=["untrusted"], member_count=999)
    native_queries = cache.native_queries

    def public_only(rows, width):
        for row in rows:
            assert {"case_type", "positive_image_ids", "target_image_id"}.isdisjoint(
                row
            )
            assert all(set(s) == {"subject_id"} for s in row["subjects"])
        return native_queries(rows, width)

    monkeypatch.setattr(cache, "native_queries", public_only)
    new = _rank((cache, model, text, changed, settings))
    assert torch.equal(new["rankings"], original["rankings"])
    assert torch.equal(new["fine_scores"], original["fine_scores"])


# Person and Subject pooling.


def _matching(member, indices, subjects=None):
    member = torch.tensor(member, dtype=torch.float32)
    indices = torch.tensor(indices)
    active = (
        torch.ones(member.shape[:2], dtype=torch.bool)
        if subjects is None
        else torch.tensor(subjects, dtype=torch.bool)
    )
    weights = member / member.sum(-1, keepdim=True).clamp_min(1e-6)
    per_subject = (weights * (indices >= 0)[:, None]).sum(-1)
    coverage = per_subject.masked_fill(~active, 0).sum(-1) / active.sum(-1).clamp_min(1)
    return PersonMatching(indices, member, active, per_subject, coverage)


def test_subject_mean_weights_each_role_equally():
    match = _matching([[[0.9, 0.1, 0, 0], [0, 0, 0.2, 0.8]]], [[0, -1, 1, -1]])
    fda = torch.tensor([[[0.8, 0, 0, 0], [0, 0, 0.2, 0]]])
    scores = pool_fafa_scores(fda, match)
    assert set(scores) == {"subject_mean"}
    assert scores["subject_mean"].item() == pytest.approx((0.8 + 0.2) / 2)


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


def test_multi_subject_export_retains_a_completely_missing_role(
    tiny_ranker, monkeypatch
):
    cache, model, _, samples, _ = tiny_ranker
    for sample in samples:
        sample["subjects"].append({"subject_id": 2, "identity_ids": ["p2"]})
        sample["final_desc"] = (
            "Identify Subject 1 as the person on the left and Subject 2 as "
            "the person on the right"
        )
        sample["final_change"] = (
            "then retrieve images where Subject 1 is standing and Subject 2 is seated"
        )

    def ground(scene, persons, boxes, selections, *args):
        return scene.new_tensor([5.0, -5.0])[None, :, None].expand(
            len(scene), 2, persons.shape[1]
        )

    monkeypatch.setattr(model.grounding, "forward", ground)
    monkeypatch.setattr(
        cache,
        "native_queries",
        lambda rows, people: torch.ones(len(rows), 2, people, 5),
    )
    model.fine_matching["identity_threshold"] = -1.0
    source = _rank(tiny_ranker)
    torch.testing.assert_close(
        source["binding_subject_mean"], torch.full_like(source["coverage"], -0.05)
    )
    for mode in POOLING_MODES:
        direct = _rank(tiny_ranker, pooling=mode)
        replayed = replay_rankings(source)
        assert torch.equal(direct["rankings"], replayed["rankings"])
        torch.testing.assert_close(direct["fafa_binding"], replayed["fafa_binding"])


class _AttentionProbe(torch.nn.Module):
    def __init__(self, heads=2):
        super().__init__()
        self.num_heads = heads
        self.calls = []

    def forward(
        self,
        query,
        key,
        value,
        *,
        attn_mask=None,
        key_padding_mask=None,
        need_weights=False,
    ):
        self.calls.append(
            {
                "query": query.detach().clone(),
                "key": key.detach().clone(),
                "bias": None if attn_mask is None else attn_mask.detach().clone(),
                "padding": key_padding_mask,
            }
        )
        return torch.zeros_like(query), None


class _ZeroUpdate(torch.nn.Module):
    def forward(self, tokens):
        return torch.zeros_like(tokens)


@pytest.fixture
def aligned_reasoner():
    reasoner = FineReasoner(4, 2, 2, 0).eval()
    reasoner.norm_cross = torch.nn.Identity()
    reasoner.norm_self = torch.nn.Identity()
    reasoner.norm_out = torch.nn.Identity()
    reasoner.ffn = _ZeroUpdate()
    reasoner.self_attn = _AttentionProbe()
    reasoner.score = torch.nn.Linear(4, 1)
    with torch.no_grad():
        reasoner.score.weight.zero_()
        reasoner.score.bias.fill_(0.8)
        reasoner.pair_proj.weight.zero_()
        reasoner.pair_proj.bias.zero_()
        reasoner.pair_proj.weight[0, 4] = 1  # First endpoint's first coordinate.
        reasoner.pair_proj.weight[1, 8] = 1  # Second endpoint's first coordinate.
        reasoner.pair_proj.weight[2, 0] = 1
        reasoner.pair_proj.weight[3, 5] = 1
        reasoner.pair_proj.weight[3, 9] = -1
        reasoner.relation_geo.weight.zero_()
        reasoner.relation_geo.weight[0, 0] = 1
        reasoner.relation_geo.weight[1, 1] = 1
    selected = torch.tensor([[[True, True], [True, False], [False, False]]])
    matched = torch.tensor([[[True, False], [True, False], [False, False]]])
    null = torch.nn.Parameter(torch.tensor([0.2, -0.4, 0.6, 0.1]))
    target = torch.arange(24.0).reshape(1, 3, 2, 4) / 10
    target = torch.where(matched[..., None], target, null)
    target = target.masked_fill(~selected[..., None], 0)
    boxes = torch.full((1, 6, 4), torch.nan)
    boxes[0, 0] = torch.tensor([0.0, 0, 1, 1])
    boxes[0, 2] = torch.tensor([0.5, 0.25, 1.25, 1.75])
    args = dict(
        reference=torch.arange(40.0).reshape(1, 10, 4) / 20,
        target=target,
        selected=selected,
        subjects=torch.ones(1, 3, dtype=torch.bool),
        condition=torch.tensor(
            [[[0.3, 0.1, -0.2, 0], [0.1, -0.3, 0.5, 0], [0.2, 0.2, 0.1, -0.1]]]
        ),
        null_person=null,
        query_mask=torch.ones(1, 10, dtype=torch.bool),
        query_key_bias=torch.linspace(-0.5, 0.4, 10)[None],
        aligned_boxes=boxes,
        matched_mask=matched,
    )
    inputs = []
    reasoner.pair_proj.register_forward_pre_hook(
        lambda module, values: inputs.append(values[0].detach().clone())
    )
    return reasoner, args, inputs


def test_ordered_pair_tokens_read_group_members_and_keep_endpoint_order(
    aligned_reasoner,
):
    reasoner, args, inputs = aligned_reasoner
    readouts, normalizations, feedforwards = [], [], []
    reasoner.score.register_forward_pre_hook(
        lambda module, values: readouts.append(values[0].detach().clone())
    )
    reasoner.norm_self.register_forward_hook(
        lambda *values: normalizations.append(True)
    )
    reasoner.ffn.register_forward_hook(lambda *values: feedforwards.append(True))
    score = reasoner(**args)
    coverage = (
        args["matched_mask"].sum(-1) / args["selected"].sum(-1).clamp_min(1)
    ).mean(1)
    torch.testing.assert_close(coverage, torch.tensor([0.5]))
    torch.testing.assert_close(
        score, torch.tensor([0.8])
    )  # Coverage is 0.5, not a score multiplier.
    injected = args["reference"] + torch.cat(
        (torch.zeros(1, 4, 4), args["target"].flatten(1, 2)), 1
    )
    persons = injected[:, 4:].reshape(1, 3, 2, 4)
    expected = []
    for pair, (first, second) in enumerate(((0, 1), (0, 2), (1, 2))):
        condition = args["condition"][0, pair]
        endpoints = []
        for subject in (first, second):
            members = persons[0, subject, args["selected"][0, subject]]
            endpoints.append(
                args["null_person"]
                if not len(members)
                else ((members @ condition / 2).softmax(0)[:, None] * members).sum(0)
            )
        expected.append(torch.cat((condition, *endpoints)))
    torch.testing.assert_close(inputs[0], torch.stack(expected)[None])
    # GROUP has two separate slots, including its selected missing-match member.
    calls = reasoner.self_attn.calls
    assert len(calls) == 2
    torch.testing.assert_close(calls[0]["query"][:, :10], injected)
    torch.testing.assert_close(readouts[0], injected[:, 0])
    assert len(normalizations) == 2 and len(feedforwards) == 1
    assert calls[0]["query"].shape == (1, 13, 4)
    bias = calls[0]["bias"]
    torch.testing.assert_close(bias, calls[1]["bias"], rtol=0, atol=0)
    assert bias[:, :, [7, 8, 9]].isneginf().all()  # Unselected person keys.
    assert bias[:, :, 10:].count_nonzero() == 0  # Active pair keys remain neutral.
    # Only person-to-person edges add directed geometry; other keys retain prior.
    torch.testing.assert_close(bias[0, 4, 6], args["query_key_bias"][0, 6] + 0.375)
    torch.testing.assert_close(bias[0, 6, 4], args["query_key_bias"][0, 4] - 0.375)
    args["subjects"][0, 2] = False
    reasoner(**args)
    assert reasoner.self_attn.calls[-1]["bias"][:, :, 11:].isneginf().all()


def test_eval_token_compaction_keeps_null_group_members_pairs_and_geometry(
    aligned_reasoner,
):
    reasoner, args, inputs = aligned_reasoner
    expected = reasoner(**args)
    full_attention = reasoner.self_attn.calls[0]
    full_pair_inputs = inputs[0]
    membership = args["selected"].float()
    query = SimpleNamespace(
        reference=args["reference"],
        mask=args["query_mask"],
        subjects=args["subjects"],
        membership=membership,
    )
    layout = ranking._reasoning_layout(query)
    assert layout.reference_indices.tolist() == list(range(7))
    assert layout.person_indices.tolist() == [0, 1, 2]
    assert layout.token_indices.tolist() == [*range(7), 10, 11, 12]
    assert layout.person_offset == 4
    actual = reasoner(**args, layout=layout)
    compact_attention = reasoner.self_attn.calls[2]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs[1], full_pair_inputs, rtol=0, atol=0)
    indices = layout.token_indices
    torch.testing.assert_close(
        compact_attention["query"], full_attention["query"].index_select(1, indices)
    )
    torch.testing.assert_close(
        compact_attention["bias"],
        full_attention["bias"].index_select(1, indices).index_select(2, indices),
        rtol=0,
        atol=0,
    )


def test_pair_condition_reads_marker_means_in_slot_order_before_injection():
    reasoner = FineReasoner(4, 2, 2, 0)
    attention = _AttentionProbe()
    reasoner.condition_attn = attention
    with torch.no_grad():
        reasoner.pair_query.weight.copy_(
            torch.cat((torch.eye(4), 10 * torch.eye(4)), 1)
        )
        reasoner.pair_query.bias.zero_()
    tokens = torch.tensor(
        [
            [
                [1.0, 0, 0, 0],
                [0, 2, 0, 0],
                [3, 0, 0, 0],
                [999, 999, 999, 999],
                [0, 0, 5, 0],
            ]
        ]
    )
    mentions = torch.tensor(
        [
            [
                [True, False, True, True, False],
                [False, True, False, False, False],
                [False, False, False, False, True],
            ]
        ]
    )
    result = reasoner.encode_condition(
        tokens,
        torch.tensor([[True, True, True, False, True]]),
        mentions,
        torch.ones(1, 3, dtype=torch.bool),
    )
    expected = torch.tensor([[[2.0, 20, 0, 0], [2, 0, 50, 0], [0, 2, 50, 0]]])
    assert len(attention.calls) == 1
    torch.testing.assert_close(attention.calls[0]["query"], expected)
    torch.testing.assert_close(result, torch.nn.functional.layer_norm(expected, (4,)))
    assert attention.calls[0]["key"][0, 3].count_nonzero() == 0
    assert not hasattr(reasoner, "subject_score") and not hasattr(
        reasoner, "pair_score"
    )


def test_directed_geometry_is_fp32_and_neutral_for_unmatched_edges(aligned_reasoner):
    reasoner, args, _ = aligned_reasoner
    weights = torch.tensor([[1.0, 2, 3, 4, 5], [-2, 1, 0.5, -0.25, 1]])
    with torch.no_grad():
        reasoner.relation_geo.weight.copy_(weights)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bias = reasoner._relation_bias(
            args["aligned_boxes"], args["matched_mask"].flatten(1)
        )
    assert bias.dtype == torch.float32
    geometry = torch.tensor([0.375, 0.5, 0.75, 1.5, 0.375 / 1.75])
    geometry[2:4] = geometry[2:4].log()
    reverse = geometry * torch.tensor([-1.0, -1, -1, -1, 1])
    torch.testing.assert_close(bias[:, 0, 2], weights @ geometry)
    torch.testing.assert_close(bias[:, 2, 0], weights @ reverse)
    assert bias[:, [1, 3, 4, 5]].count_nonzero() == 0
    assert bias[:, :, [1, 3, 4, 5]].count_nonzero() == 0
    assert torch.isfinite(bias).all()


def test_cls_score_gates_only_all_missing_and_handles_single_subject(aligned_reasoner):
    reasoner, args, inputs = aligned_reasoner
    args["reference"] = args["reference"][:, :6]
    for name in ("target", "selected", "subjects", "matched_mask"):
        args[name] = args[name][:, :1]
    args["condition"] = torch.empty(1, 0, 4)
    args["aligned_boxes"] = args["aligned_boxes"][:, :2]
    args["query_mask"] = args["query_mask"][:, :6]
    args["query_key_bias"] = args["query_key_bias"][:, :6]
    torch.testing.assert_close(reasoner(**args), torch.tensor([0.8]))
    assert not inputs  # No pair projection, condition token, or empty-pair attention.
    assert reasoner.self_attn.calls[0]["query"].shape[1] == 6
    args["matched_mask"] = torch.zeros_like(args["matched_mask"])
    args["target"] = args["null_person"].expand_as(args["target"])
    with torch.no_grad():
        reasoner.score.bias.fill_(torch.nan)
    result = reasoner(**args)
    assert result.dtype == torch.float32 and torch.equal(result, torch.zeros(1))


def test_no_person_slots_use_null_endpoints_without_empty_softmax(aligned_reasoner):
    reasoner, args, inputs = aligned_reasoner
    args["reference"] = args["reference"][:, :4]
    for name in ("target", "selected", "matched_mask"):
        args[name] = args[name][:, :, :0]
    args["aligned_boxes"] = args["aligned_boxes"][:, :0]
    args["query_mask"] = args["query_mask"][:, :4]
    args["query_key_bias"] = args["query_key_bias"][:, :4]
    assert torch.equal(reasoner(**args), torch.zeros(1))
    torch.testing.assert_close(inputs[0][..., 4:8], args["null_person"].expand(1, 3, 4))
    torch.testing.assert_close(inputs[0][..., 8:], args["null_person"].expand(1, 3, 4))


def test_aligned_evidence_is_bound_once_and_injected_into_the_assigned_slots():
    model = RCRModel(dim=4, identity_dim=2, num_heads=2, native_input_dim=4).eval()
    with torch.no_grad():
        model.null_person.fill_(0.25)
    calls, injected = [], []

    class Binding(torch.nn.Module):
        def forward(self, scene, persons, boxes, *args):
            calls.append((persons.detach().clone(), boxes.detach().clone()))
            return persons

    model.reasoning_binding = Binding()
    model.reasoner.register_forward_pre_hook(
        lambda module, args, kwargs: injected.append((args, kwargs)), with_kwargs=True
    )
    semantic = torch.tensor([[[1.0, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 1]]])
    boxes = torch.tensor(
        [[[0.0, 0, 1, 1], [0.1, 0.2, 0.5, 0.6], [0.5, 0.25, 1.25, 1.75]]]
    )
    query = SimpleNamespace(
        reference=torch.zeros(1, 9, 4),
        mask=torch.ones(1, 9, dtype=torch.bool),
        prior=torch.zeros(1, 9),
        condition=torch.zeros(1, 1, 4),
        membership=torch.tensor([[[0.8, 0.4, 0], [0, 0, 0.6]]]),
        subjects=torch.ones(1, 2, dtype=torch.bool),
    )
    score = model.score_aligned_context(
        query, torch.zeros(1, 4, 4), semantic, boxes, torch.tensor([[2, -1, 0]]), (2, 2)
    )
    assert len(calls) == 1 and calls[0][0].shape == (1, 3, 4)
    torch.testing.assert_close(
        calls[0][0],
        torch.stack((semantic[0, 2], torch.zeros(4), semantic[0, 0]))[None],
    )
    args, kwargs = injected[0]
    target, selected, matched = args[1], args[2], kwargs["matched_mask"]
    assert selected.tolist() == [[[True, True, False], [False, False, True]]]
    assert matched.tolist() == [[[True, False, False], [False, False, True]]]
    torch.testing.assert_close(target[0, 0, 1], model.null_person)
    assert target[~selected].count_nonzero() == 0
    builder = model.target_builder
    expected = builder(calls[0][0], calls[0][1])
    torch.testing.assert_close(target[0, 0, 0], expected[0, 0])
    torch.testing.assert_close(target[0, 1, 2], expected[0, 2])
    assert kwargs["aligned_boxes"].shape == (1, 6, 4)
    assert kwargs["aligned_boxes"][0, [1, 2, 3, 4]].count_nonzero() == 0
    score.sum().backward()
    assert model.null_person.grad is not None and model.null_person.grad.abs().sum() > 0
    assert model.target_builder.evidence_proj.weight.grad.abs().sum() > 0


def test_target_builder_uses_center_size_projection_and_target_normalization():
    builder = TargetPersonBuilder(4)
    with torch.no_grad():
        builder.evidence_proj.weight.copy_(torch.eye(4))
        builder.box_proj.weight.copy_(torch.eye(4))
        builder.evidence_proj.bias.zero_()
        builder.box_proj.bias.zero_()
    evidence = torch.tensor([[[1.0, 2, 3, 4]]])
    output = builder(evidence, torch.tensor([[[0.0, 0, 2, 4]]]))
    evidence = builder.norm_out(evidence + builder.ffn(evidence))
    torch.testing.assert_close(
        output,
        torch.nn.functional.layer_norm(evidence + torch.tensor([1.0, 2, 2, 4]), (4,)),
    )


def test_pair_condition_is_cached_per_query():
    torch.manual_seed(7)
    model = RCRModel(dim=4, identity_dim=2, num_heads=2, native_input_dim=4).eval()
    calls = []
    model.reasoner.condition_attn.register_forward_pre_hook(
        lambda module, args: calls.append(args[0].detach().clone())
    )
    positions = torch.tensor([[0, 2]])
    change = torch.randn(1, 3, 4)
    query = model.encode_query(
        torch.randn(1, 4, 4),
        torch.randn(1, 2, 4),
        torch.tensor([[[0.0, 0, 0.4, 1], [0.6, 0, 1, 1]]]),
        torch.randn(1, 2, 2, 4),
        change,
        positions,
        (2, 2),
        change_mask=torch.ones(1, 3, dtype=torch.bool),
    )
    expected = model.reasoner.pair_query(
        torch.cat((query.reference[:, 1], query.reference[:, 3]), -1)[:, None]
    )
    assert len(calls) == 1 and query.condition.shape == (1, 1, 4)
    torch.testing.assert_close(calls[0], expected)
    assert not hasattr(query, "condition_weights")
    targets = query.repeat_candidates(3)
    model.score_aligned_context(
        targets,
        torch.randn(3, 4, 4),
        torch.randn(3, 2, 4),
        torch.zeros(3, 2, 4),
        torch.tensor([[0, 1]]).expand(3, -1),
        (2, 2),
    )
    assert len(calls) == 1


def _person_token_case(*, context_topk=False):
    torch.manual_seed(37)
    model = RCRModel(
        dim=8,
        identity_dim=6,
        num_heads=2,
        body_head=True,
        person_input_dim=17,
        native_input_dim=5,
        context_topk=context_topk,
        fine_matching={"identity_threshold": -1.0},
    ).eval()
    persons = torch.cat(
        (torch.randn(1, 3, 16), torch.tensor([[[1.0], [0.0], [1.0]]])), -1
    )
    boxes = torch.tensor([[[0.0, 0, 0.2, 1], [0.4, 0, 0.6, 1], [0.8, 0, 1, 1]]])
    membership = torch.tensor([[[0.8, 0.7, 0], [0, 0, 0.9]]])
    subjects = torch.ones(1, 2, dtype=torch.bool)
    reference, mask, prior, condition = model._encode_condition(
        model.encode_semantic(persons),
        membership,
        subjects,
        torch.randn(1, 4, 8),
        torch.tensor([[0, 2]]),
        None,
        None,
        None,
    )
    query = QueryEncoding(
        logits=torch.ones_like(membership),
        identity=model.encode_identity(persons),
        reference=reference,
        mask=mask,
        prior=prior,
        condition=condition,
        fafa=torch.randn(1, 2, 3, 5),
        membership=membership,
        subjects=subjects,
    )
    target = dict(
        scene=torch.randn(1, 4, 8),
        persons=persons,
        boxes=boxes,
        patch_hw=(2, 2),
        person_mask=torch.ones(1, 3, dtype=torch.bool),
        fafa_targets=torch.randn(1, 3, 4, 5, requires_grad=True),
    )
    return model, query, target


@pytest.mark.parametrize("length", [1, 4, 6, 11])
@pytest.mark.parametrize("context_topk", [False, True])
def test_native_topk_scores_fda_and_pooled_views_drive_target_context(
    length, context_topk
):
    model, query, target = _person_token_case(context_topk=context_topk)
    native = torch.randn(1, 3, length, 5, requires_grad=True)
    target["fafa_targets"] = native
    target["persons"] = target["persons"][:, [2, 0, 1]]
    target["boxes"] = target["boxes"][:, [2, 0, 1]]
    observed = []
    hook = model.reasoning_binding.register_forward_pre_hook(
        lambda _module, args: observed.append(args[1].detach().clone())
    )
    result = model.score_target(query, **target, return_details=True)
    hook.remove()
    assert result["matched_indices"].tolist() == [[1, 2, 0]]
    fda = torch.zeros_like(query.membership)
    expected_persons = []
    for i, owner in enumerate((0, 0, 1)):
        j = int(result["matched_indices"][0, i])
        q = torch.nn.functional.normalize(query.fafa[0, owner, i], dim=0)
        tokens = torch.nn.functional.normalize(native[0, j].detach(), dim=-1)
        values, chosen = (tokens @ q).topk(min(model.fda_k, length))
        fda[0, owner, i] = values.mean()  # Original mean of top-k cosines.
        person = target["persons"][0, j]
        if context_topk:
            body = model.context_token_norm(
                model.context_token_output(tokens[chosen].mean(0))
            )
        else:
            body = model.person_proj(person[:8])
        if person[-1]:
            body = (body + model.person_proj(person[8:16])) / 2
        expected_persons.append(body)
    weights = query.membership / query.membership.sum(-1, keepdim=True)
    torch.testing.assert_close(result["binding"], (weights * fda).sum(-1).mean(-1))
    torch.testing.assert_close(observed[0][0], torch.stack(expected_persons))
    perturbed = model.score_target(
        query, **{**target, "fafa_targets": -native}, return_details=True
    )
    if context_topk:
        assert not torch.allclose(perturbed["context"], result["context"])
    else:
        torch.testing.assert_close(
            perturbed["context"], result["context"], rtol=0, atol=0
        )
    assert not torch.allclose(perturbed["binding"], result["binding"])
    result["context"].sum().backward()
    assert model.reasoning_binding.ref_attn.in_proj_weight.grad.abs().sum() > 0
    if context_topk:
        assert model.context_token_output.weight.grad.abs().sum() > 0
    assert native.grad is None


def test_matched_people_read_composed_keys_then_all_scene_patches():
    model, query, target = _person_token_case()
    calls = []

    def record(_module, args, kwargs):
        calls.append((args, kwargs))

    model.reasoning_binding.ref_attn.register_forward_pre_hook(record, with_kwargs=True)
    model.reasoning_binding.person_attn.register_forward_pre_hook(
        record, with_kwargs=True
    )
    raw, matching = model.score_context(
        query, target["scene"], target["persons"], target["boxes"], target["patch_hw"]
    )
    assert raw.isfinite().all() and matching.matched.all()
    (ref_args, ref_kw), (scene_args, scene_kw) = calls
    torch.testing.assert_close(ref_args[0], model.encode_semantic(target["persons"]))
    torch.testing.assert_close(ref_args[1], query.reference)
    torch.testing.assert_close(ref_args[2], query.reference)
    prior = query.prior.masked_fill(~query.mask, -torch.inf)
    torch.testing.assert_close(ref_kw["key_padding_mask"], prior)
    binding = model.reasoning_binding
    update, _ = binding.ref_attn(*ref_args, **ref_kw)
    torch.testing.assert_close(scene_args[0], binding.norm_f(ref_args[0] + update))
    torch.testing.assert_close(scene_args[1], target["scene"])
    torch.testing.assert_close(scene_args[2], target["scene"])
    bias = binding._geo_bias(target["boxes"], target["patch_hw"])
    torch.testing.assert_close(scene_kw["attn_mask"], bias)
    assert bias.isfinite().all()


def test_person_tokens_dense_and_packed_agree_and_skip_null_padding():
    model, query, target = _person_token_case()
    native = target["fafa_targets"].detach()
    reads = []

    def load_matched(images, indices, *, prepared):
        reads.append(indices.clone())
        selected = native[images]
        positions = (indices >= 0).flatten().nonzero().flatten()
        aligned = selected.gather(
            1, indices.clamp_min(0)[..., None, None].expand(-1, -1, 4, 5)
        )
        return MatchedTargetTokens(
            aligned.flatten(0, 1)[positions], positions, tuple(indices.shape)
        )

    deferred = NativeTargetBatch(
        SimpleNamespace(native_matched_targets=load_matched), torch.tensor([0]), 3
    )
    dense = model.score_target(query, **target, return_details=True)
    packed = model.score_target(
        query, **{**target, "fafa_targets": deferred}, return_details=True
    )
    assert len(reads) == 1  # Only FDA reads the native tokens.
    for key in dense:
        torch.testing.assert_close(packed[key], dense[key])

    indices = torch.tensor([[1, -1, 0]])
    native[:, 2].fill_(torch.nan)
    dense_tokens = load_context_tokens(native, indices, "cpu")
    packed_tokens = load_context_tokens(deferred, indices, "cpu")
    torch.testing.assert_close(packed_tokens, dense_tokens)
    assert torch.isfinite(dense_tokens).all() and not dense_tokens[:, 1].any()
    empty = load_context_tokens(native[:, :0], torch.full_like(indices, -1), "cpu")
    assert empty.shape == (1, 3, 4, 5) and not empty.any()


# Configured calibration grid and frozen coefficients.


def test_configured_grid_matches_official_replay_with_fixed_tail(
    saved_pipeline, monkeypatch
):
    cfg, data, _ = saved_pipeline
    grid = {
        "coverage_weights": [0.045, 0.0, 0.02, 0.04, 0.06, 0.08, 0.09, 0.12],
        "context_weights": [
            0.02375,
            0.0,
            0.0025,
            0.005,
            0.01,
            0.0125,
            0.015,
            0.02,
            0.04,
            0.1,
        ],
        "fine_coarse_weights": [0.10625, 0.0875, 0.1, 0.125, 0.1375, 0.15, 0.175],
    }
    cfg["evaluation"]["calibration"] = grid
    cfg["retrieval"]["top_m"] = 3
    cache = retrieve.GalleryCache()
    for image in ("vx", "vy"):
        _add_gallery_image(cache, data, image, "val")
    data.samples_by_id["val"]["positive_image_ids"] = ["va", "vy"]
    for row in (_sample("val2", "vn", "vq"), _sample("val3", "va", "vn")):
        row["case_type"] = "GROUP" if row["sample_id"] == "val2" else "INDIVIDUAL"
        if row["sample_id"] == "val3":
            row["positive_image_ids"] = ["vn", "vx"]
        data.samples.append(row)
        data.samples_by_id[row["sample_id"]] = row
        data.splits["val"].append(row["sample_id"])
    samples = [data.samples_by_id[key] for key in data.splits["val"]]
    source = retrieve.retrieve(cfg)
    order = torch.tensor(
        [
            [i for i in range(len(source["gallery_ids"])) if i != query]
            for query in source["query_indices"].tolist()
        ],
        dtype=torch.int32,
    )
    source["coarse_rankings"] = source["rankings"] = order
    source["coarse_topm"] = order[:, :3]
    source["coarse_topm_scores"] = torch.tensor(
        [[2.0, 1.0, 0.0], [-torch.inf, -torch.inf, -torch.inf], [5.0, 3.0, -torch.inf]]
    )
    binding = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.1, 0.1], [0.002, -0.001, 0.003]])
    for mode in ("subject_mean",):
        source[f"binding_{mode}"] = binding
    source["fafa_binding"] = binding
    source["context"] = torch.tensor(
        [[0.4, 0.8, 0.5], [0.0, 0.0, 0.0], [2.0, -1.0, 0.5]]
    )
    source["coverage"] = torch.tensor(
        [[1.0, 0.2, 0.3], [0.5, 0.5, 0.5], [0.0, 1.0, 0.5]]
    )
    source = replay_rankings(source)
    evaluate_calls, replay_calls = [], []
    original_evaluate, original_replay = (
        calibration.evaluate_retrieval_output,
        calibration.replay_rankings,
    )

    def counted_evaluate(*args, **kwargs):
        evaluate_calls.append(True)
        return original_evaluate(*args, **kwargs)

    def counted_replay(*args, **kwargs):
        replay_calls.append(True)
        return original_replay(*args, **kwargs)

    monkeypatch.setattr(calibration, "evaluate_retrieval_output", counted_evaluate)
    monkeypatch.setattr(calibration, "replay_rankings", counted_replay)
    selected = calibration.calibrate_rankings(source, data, samples, cfg)
    assert len(evaluate_calls) == 2 and len(replay_calls) == 1
    expected_grid = [
        grid[key] if grid[key] is not None else [source["score_config"][parameter]]
        for key, parameter in zip(grid, CALIBRATED_RETRIEVAL_KEYS, strict=True)
    ]
    assert [
        tuple(row[key] for key in CALIBRATED_RETRIEVAL_KEYS) for row in selected.rows
    ] == list(product(*expected_grid))
    for row in selected.rows:
        direct = replay_rankings(
            source, **{key: row[key] for key in CALIBRATED_RETRIEVAL_KEYS}
        )
        result = evaluate_retrieval_output(
            data, samples, direct, cfg["candidate_ks"], split="val"
        )
        assert {
            key: row[key] for key in selection_metrics(result)
        } == selection_metrics(result)
        for case, metrics in result["by_case"].items():
            assert row[f"{case.lower()}_full_map"] == metrics["full_map"]
        assert torch.equal(direct["rankings"][:, 3:], source["coarse_rankings"][:, 3:])
    expected = max(selected.rows, key=lambda row: row["checkpoint_score"])
    assert selected.best == expected
    assert (
        selected.metrics["overall"]["checkpoint_score"] == expected["checkpoint_score"]
    )
    assert cfg["retrieval"]["context_weight"] == 0.10
    assert source["score_config"]["context_weight"] == 0.10


def test_calibrated_linear_coefficients_deploy_and_remain_frozen(
    saved_pipeline, tmp_path
):
    cfg, data, _ = saved_pipeline
    source = retrieve.retrieve(cfg)
    original = copy.deepcopy(cfg["retrieval"])
    root = tmp_path / "linear-calibration"
    rows = calibration.calibrate(
        {
            "rankings": [str(Path(cfg["output"]["dir"]) / "val/rankings.pt")],
            "output_dir": str(root),
            "coverage_weights": [0.05, 0.12],
            "context_weights": [0.02, 0.06],
            "fine_coarse_weights": [0.10, 0.20],
        }
    )
    assert len(rows) == 8
    selected = yaml.safe_load((root / "selected.yaml").read_text())
    winner = max(rows, key=lambda row: row["checkpoint_score"])
    for key in CALIBRATED_RETRIEVAL_KEYS:
        assert (
            selected["retrieval"][key]
            == selected["selected_retrieval"][key]
            == winner[key]
        )
    assert selected["retrieval"]["coverage_weight"] != original["coverage_weight"]
    assert selected["retrieval"]["context_weight"] != original["context_weight"]
    assert json.loads((root / "selection.json").read_text())["num_candidates"] == 8
    expected = replay_rankings(
        source, **{key: winner[key] for key in CALIBRATED_RETRIEVAL_KEYS}
    )
    deployed = retrieve.retrieve(selected)
    assert torch.equal(deployed["rankings"], expected["rankings"])
    assert "fine_score_ablation" not in deployed["provenance"]
    tampered = copy.deepcopy(selected)
    tampered["retrieval"]["coverage_weight"] += 0.001
    with pytest.raises(ValueError, match="settings changed since val selection"):
        retrieve.retrieve(tampered)
    assert cfg["retrieval"] == original


def test_three_coefficient_checkpoint_does_not_change_training(
    tiny_training_run, monkeypatch
):
    cfg, _, wandb_run, _ = tiny_training_run
    cfg["evaluation"]["calibration"] = {
        "coverage_weights": [0.12],
        "context_weights": [0.02],
        "fine_coarse_weights": [0.1375],
    }
    original = copy.deepcopy(cfg["retrieval"])
    observed = []
    compute = training.compute_loss

    def observed_loss(*args, **kwargs):
        observed.append(
            (kwargs["coverage_score_weight"], kwargs["context_score_weight"])
        )
        return compute(*args, **kwargs)

    monkeypatch.setattr(training, "compute_loss", observed_loss)
    checkpoint = training.train(cfg)
    saved = torch.load(checkpoint, weights_only=True)
    assert observed == [(original["coverage_weight"], original["context_weight"])]
    assert saved["config"]["retrieval"] == original
    selected = yaml.safe_load((checkpoint.parent / "selected.yaml").read_text())
    for key, value in zip(CALIBRATED_RETRIEVAL_KEYS, (0.12, 0.02, 0.1375), strict=True):
        assert saved[f"best_{key}"] == saved["validation"][key] == value
        assert selected["selected_retrieval"][key] == value
        assert wandb_run.summary[f"best_{key}"] == value
    assert cfg["retrieval"] == original


# Shortlist evidence, offline tuning and selected test retrieval.


def _settings(paths, root):
    return {"rankings": [str(path) for path in paths], "output_dir": str(root)}


def test_retrieval_scores_each_shortlist_pair_once_and_stores_topm_evidence(
    tiny_ranker, monkeypatch
):
    cache, model, _, samples, _ = tiny_ranker
    active, pairs = [], []
    encode, score = model.encode_query, model.score_target

    def image_index(scene):
        return (cache.scenes == scene).flatten(1).all(1).nonzero().item()

    def encode_counted(scene, *args, **kwargs):
        active[:] = [image_index(scene[0])]
        return encode(scene, *args, **kwargs)

    def score_counted(query, scene, *args, **kwargs):
        pairs.extend((active[0], image_index(row)) for row in scene)
        return score(query, scene, *args, **kwargs)

    monkeypatch.setattr(model, "encode_query", encode_counted)
    monkeypatch.setattr(model, "score_target", score_counted)
    output = _rank(tiny_ranker, top_m=1, coarse_beta=0.0)
    assert (
        output["schema_version"]
        == output["score_schema_version"]
        == SCORE_SCHEMA_VERSION
        == 6
    )
    assert "score_alignment" not in output["score_config"]
    assert {"identity_scores", "state_scores", "tuning_scores"}.isdisjoint(output)
    expected = {
        (cache.by_id[sample["query_image_id"]], int(output["coarse_topm"][n, 0]))
        for n, sample in enumerate(samples)
    }
    assert len(pairs) == len(set(pairs)) == len(samples)
    assert set(pairs) == expected
    for key in (
        "fafa_binding",
        "context",
        "coverage",
        *(f"binding_{mode}" for mode in POOLING_MODES),
    ):
        assert output[key].shape == (len(samples), 1)
        assert output[key].dtype == torch.float32
        assert output[key].device.type == "cpu"
    binding, context, coverage = (
        output[key] for key in ("fafa_binding", "context", "coverage")
    )
    torch.testing.assert_close(
        output["fine_scores"],
        output["binding_scale"] * binding
        + output["score_config"]["coverage_weight"] * coverage
        + output["score_config"]["context_weight"] * context,
        rtol=0,
        atol=0,
    )
    pooling = output["score_config"]["pooling"]
    assert torch.equal(output["fafa_binding"], output[f"binding_{pooling}"])
    assert {
        "case_type",
        "identity_ids",
        "positive_image_ids",
        "target_image_id",
    }.isdisjoint(output)
    assert torch.equal(replay_rankings(output)["rankings"], output["rankings"])


@pytest.mark.parametrize("pooling", POOLING_MODES)
def test_replay_matches_direct_retrieval_for_fine_score_settings(tiny_ranker, pooling):
    source = _rank(tiny_ranker)
    parameters = dict(
        pooling=pooling,
        context_weight=0.13,
        coverage_weight=0.07,
        fine_coarse_weight=0.2,
    )
    replayed = replay_rankings(source, **parameters)
    direct = _rank(tiny_ranker, **parameters)
    for key in (
        "coarse_rankings",
        "coarse_topm",
        "fine_rankings",
        "fafa_rankings",
        "rankings",
    ):
        assert torch.equal(replayed[key], direct[key]), key
    for key in ("coarse_topm_scores", "fine_scores", "fafa_binding", "context"):
        torch.testing.assert_close(replayed[key], direct[key], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(
        replayed["coverage"], direct["coverage"], atol=2e-6, rtol=2e-5
    )
    assert replayed["score_config"]["pooling"] == pooling
    assert bool(replayed["provenance"].get("fine_score_ablation")) == (
        pooling != source["score_config"]["pooling"]
    )
    assert "fine_score_ablation" not in replay_rankings(source)["provenance"]


def test_replay_rejects_settings_that_change_the_shortlist(tiny_ranker):
    source = _rank(tiny_ranker)
    recorded = source["score_config"]
    for parameters in (
        {"coarse_beta": recorded["coarse_beta"] + 1.0},
        {"top_m": recorded["top_m"] - 1},
    ):
        with pytest.raises(ValueError, match="changes the Top-M shortlist"):
            replay_rankings(source, **parameters)
    unchanged = replay_rankings(
        source, coarse_beta=recorded["coarse_beta"], top_m=recorded["top_m"]
    )
    assert torch.equal(unchanged["rankings"], source["rankings"])


@pytest.mark.parametrize("stale_branch", [False, True])
def test_bounded_calibration_reuses_only_identical_reports(
    saved_pipeline, monkeypatch, stale_branch
):
    cfg, data, _ = saved_pipeline
    source = retrieve.retrieve(cfg)
    source["score_config"]["fine_score_mode"] = "bounded"
    source = replay_rankings(source)
    expected = evaluate_retrieval_output(
        data, [data.samples_by_id["val"]], source, cfg["candidate_ks"], split="val"
    )
    if stale_branch:
        source["fine_rankings"] = source["fine_rankings"].flip(1)
    calls = []

    def evaluate(*args, **kwargs):
        calls.append(True)
        return evaluate_retrieval_output(*args, **kwargs)

    monkeypatch.setattr(calibration, "evaluate_retrieval_output", evaluate)
    result = calibration.calibrate_rankings(
        source, data, [data.samples_by_id["val"]], cfg
    )
    assert len(calls) == (2 if stale_branch else 1)
    expected["overall"].update(selection_metrics(expected))
    assert result.metrics == expected


def test_default_bounded_config_uses_fixed_coefficients():
    cfg = load_config("configs/proposed.yaml")
    offline = load_config("configs/calibration.yaml")
    _, _, _, offline_grid = calibration._read_settings(offline)
    assert cfg["retrieval"]["fine_score_mode"] == "bounded"
    assert not cfg["evaluation"].get("calibration")
    assert not any(offline_grid.values())


def test_offline_calibration_selects_and_freezes_without_checkpoint_or_caches(
    saved_pipeline, tmp_path, monkeypatch
):
    from rcr.evaluation.report import load_run

    cfg, data, _ = saved_pipeline
    cfg["retrieval"]["top_m"] = 1
    paths, sources = [], []
    for name, beta in (("zero", 0.0), ("tuned", 1.5)):
        cfg["retrieval"]["coarse_beta"] = beta
        sources.append(retrieve.retrieve(cfg))
        paths.append(tmp_path / f"{name}-scores.pt")
        torch.save(sources[-1], paths[-1])
    digests = [sha256_file(path) for path in paths]
    checkpoint = Path(cfg["checkpoint"])
    moved = tmp_path / "hidden.pt"
    checkpoint.rename(moved)
    root = tmp_path / "offline-calibration"
    original_load = torch.load
    opened = []

    def only_scores(path, *args, **kwargs):
        assert Path(path) in paths
        opened.append(Path(path))
        return original_load(path, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail(
            "offline calibration must not load a model or cache, or run inference"
        )

    with monkeypatch.context() as guard:
        guard.setattr(torch, "load", only_scores)
        guard.setattr(retrieve, "load_text_modules", forbidden)
        guard.setattr(retrieve, "GalleryCache", forbidden)
        guard.setattr(RCRModel, "from_config", forbidden)
        guard.setattr(RCRModel, "score_target", forbidden)
        rows = calibration.calibrate(_settings(paths, root))
    assert opened == paths
    grid = cfg["evaluation"]["calibration"]["fine_coarse_weights"]
    assert [row["coarse_beta"] for row in rows] == [0.0] * len(grid) + [1.5] * len(grid)
    assert [row["fine_coarse_weight"] for row in rows] == grid * 2
    selected = yaml.safe_load((root / "selected.yaml").read_text())
    expected = torch.load(root / "selected/val/rankings.pt", weights_only=True)
    best = max(rows, key=lambda row: row["checkpoint_score"])
    for key in (
        "coarse_beta",
        "context_weight",
        "coverage_weight",
        "fine_coarse_weight",
        "top_m",
    ):
        assert selected["retrieval"][key] == best[key] == expected["score_config"][key]
        assert selected["selected_retrieval"][key] == best[key]
    assert selected["candidate_ks"] == cfg["candidate_ks"] == [1, 2]
    assert all("candidate_recall_2" in row for row in rows)
    source = sources[paths.index(Path(best["score_source"]))]
    assert torch.equal(expected["rankings"], source["rankings"])
    assert (
        selected["selected_checkpoint_sha256"]
        == source["provenance"]["checkpoint_sha256"]
    )
    assert (
        selected["selected_validation_sha256"]
        == source["provenance"]["validation_sha256"]
    )
    assert [sha256_file(path) for path in paths] == digests
    assert (
        load_run("proposed", root / "selected/val", "val")["metrics"]["overall"][
            "full_map"
        ]
        == best["full_map"]
    )
    assert {"summary.csv", "selection.json", "selected.yaml"} <= {
        path.name for path in root.iterdir()
    }
    moved.rename(checkpoint)
    selected["output"]["dir"] = str(tmp_path / "direct-selected")
    assert torch.equal(retrieve.retrieve(selected)["rankings"], expected["rankings"])


def test_selected_test_only_fine_scores_topm_and_checks_checkpoint(
    saved_pipeline, tmp_path, monkeypatch
):
    cfg, data, _ = saved_pipeline
    cfg["retrieval"]["top_m"] = 1
    retrieve.retrieve(cfg)
    root = tmp_path / "calibration"
    calibration.calibrate(
        _settings([Path(cfg["output"]["dir"]) / "val/rankings.pt"], root)
    )
    selected = yaml.safe_load((root / "selected.yaml").read_text())
    matching = selected["model"]["fine_matching"]
    assert matching == matching_settings(cfg["model"]["fine_matching"])
    selected["split"] = "test"
    # Reuse the tiny cache's other images as a separate test gallery.
    sample = _sample("test", "q", "a")
    data.samples[0] = sample
    data.samples_by_id = {s["sample_id"]: s for s in data.samples}
    data.splits.update(train=[], test=["test"])
    for image in ("q", "a", "n"):
        data.images_by_id[image]["path"] = f"test/{image}.jpg"
    score = RCRModel.score_target
    pairs = []

    def counted(self, query, scene, *args, **kwargs):
        pairs.extend(scene)
        return score(self, query, scene, *args, **kwargs)

    monkeypatch.setattr(RCRModel, "score_target", counted)
    output = retrieve.retrieve(selected)
    assert len(pairs) == 1
    assert output["fine_matching"] == matching
    assert output["rankings"].shape == (1, 2)
    assert output["fafa_binding"].shape == (1, 1)
    tampered = copy.deepcopy(selected)
    tampered["model"]["fine_matching"]["identity_threshold"] += 0.1
    with pytest.raises(ValueError, match="matching settings differ from validation"):
        retrieve.retrieve(tampered)
    checkpoint = torch.load(selected["checkpoint"], weights_only=True)
    checkpoint["epoch"] += 1
    torch.save(checkpoint, selected["checkpoint"])
    with pytest.raises(ValueError, match="checkpoint changed since val selection"):
        retrieve.retrieve(selected)


def test_calibration_cli_runs_with_no_model_imports_and_only_real_annotations(
    saved_pipeline, tmp_path
):
    import subprocess
    import sys

    from rcr.common.io import write_json, write_jsonl

    cfg, data, _ = saved_pipeline
    final = tmp_path / "annotations"
    cfg["data"]["final_dir"] = str(final)
    cfg["data"]["image_root"] = str(tmp_path / "images-not-present")
    data.gt_head_boxes_by_image = {
        image: [{"image_id": image, **box} for box in boxes]
        for image, boxes in data.gt_head_boxes_by_image.items()
    }
    write_jsonl(final / "samples.jsonl", data.samples)
    write_jsonl(final / "images.jsonl", data.images_by_id.values())
    write_jsonl(
        final / "gallery.jsonl", [{"image_id": image} for image in data.gallery_ids]
    )
    write_jsonl(
        final / "head_boxes.jsonl",
        [
            {"image_id": image, **box}
            for image, boxes in data.gt_head_boxes_by_image.items()
            for box in boxes
        ],
    )
    write_json(final / "manifest.json", {})
    (final / "splits").mkdir()
    for split, ids in data.splits.items():
        (final / "splits" / f"{split}.txt").write_text("\n".join(ids))
    source = retrieve.retrieve(cfg)
    scores = tmp_path / "standalone-scores.pt"
    torch.save(source, scores)
    Path(cfg["checkpoint"]).unlink()
    settings = _settings([scores], tmp_path / "calibrated")
    path = tmp_path / "calibration.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys
class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(('transformers', 'rcr.proposed.nn', 'rcr.proposed.cache',
                                'rcr.proposed.retrieve')):
            raise AssertionError('offline calibration imported ' + fullname)
sys.meta_path.insert(0, NoModels())
from tools.run import main
main(['calibrate', '--config', sys.argv[1]])
""",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    selected = yaml.safe_load(
        (Path(settings["output_dir"]) / "selected.yaml").read_text()
    )
    assert selected["candidate_ks"] == cfg["candidate_ks"]
    assert (
        selected["selected_checkpoint_sha256"]
        == source["provenance"]["checkpoint_sha256"]
    )


# Retrieve, save, calibrate and evaluate integration.


def test_standalone_retrieve_save_evaluate_and_ranking_only_evaluation(
    saved_pipeline,
):
    cfg, data, scale = saved_pipeline
    cfg["candidate_ks"] = [1]
    torch.use_deterministic_algorithms(False)
    output = retrieve.retrieve(cfg)
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    directory = Path(cfg["output"]["dir"]) / "val"
    saved = torch.load(directory / "rankings.pt", weights_only=True)
    assert saved["binding_scale"] == scale == 1.0
    assert torch.equal(replay_rankings(saved)["rankings"], output["rankings"])
    current_metrics = evaluate_run(cfg, data=data)
    # Evaluation needs only rankings and IDs; raw score storage does not affect it.
    ranking_only = {
        k: saved[k]
        for k in (
            "sample_ids",
            "gallery_ids",
            "rankings",
            "coarse_rankings",
            "coarse_topm",
            "fine_rankings",
            "fafa_rankings",
            "fafa_binding",
            "context",
            "coverage",
        )
    }
    assert evaluate_retrieval_output(
        data, [data.samples[1]], ranking_only, [1, 2], split="val"
    ) == evaluate_retrieval_output(data, [data.samples[1]], saved, [1, 2], split="val")
    assert current_metrics["overall"]["num_queries"] == 1
    # The shortlist size is always a candidate-recall cutoff, as in training.
    assert f"candidate_recall_{cfg['retrieval']['top_m']}" in current_metrics["overall"]
    metadata = json.loads((directory / "run.json").read_text())
    assert metadata["score_config"] == saved["score_config"]
    assert metadata["score_schema_version"] == SCORE_SCHEMA_VERSION
    assert metadata["fine_score_mode"] == "linear"
    assert metadata["context_weight"] == cfg["retrieval"]["context_weight"]
    assert metadata["checkpoint_epoch"] == 2
    assert metadata["validation_sha256"] == split_fingerprint(data, "val")
    assert {
        "checkpoint_sha256",
        "dataset_sha256",
        "git_commit",
        "git_dirty",
    } <= metadata.keys()

    unselected_test = copy.deepcopy(cfg)
    unselected_test["split"] = "test"
    with pytest.raises(ValueError, match="validation-selected configuration"):
        retrieve.retrieve(unselected_test)

    incomplete_test = copy.deepcopy(unselected_test)
    incomplete_test.update(
        selected_checkpoint_sha256=metadata["checkpoint_sha256"],
        selected_validation_sha256=metadata["validation_sha256"],
        selected_retrieval={},
    )
    with pytest.raises(ValueError, match="retrieval contract is incomplete"):
        retrieve.retrieve(incomplete_test)


def test_calibration_freezes_full_scoring_config_and_retrieves_selected(
    saved_pipeline, tmp_path
):
    cfg, data, _ = saved_pipeline
    cfg["retrieval"]["tau_bg"] = -2.0
    paths = []
    for name, beta in (("zero", 0.0), ("tuned", 0.4)):
        cfg["retrieval"]["coarse_beta"] = beta
        retrieve.retrieve(cfg)
        paths.append(tmp_path / f"{name}.pt")
        (Path(cfg["output"]["dir"]) / "val/rankings.pt").rename(paths[-1])
    root = tmp_path / "calibration"
    rows = calibration.calibrate(
        {
            "rankings": [str(path) for path in paths],
            "output_dir": str(root),
            "fine_coarse_weights": [0.15, 0.0, 0.25],
        }
    )
    assert [row["coarse_beta"] for row in rows] == [0.0] * 3 + [0.4] * 3
    assert [row["fine_coarse_weight"] for row in rows] == [0.15, 0.0, 0.25] * 2
    selected = yaml.safe_load((root / "selected.yaml").read_text())
    assert selected["retrieval"]["fine_score_mode"] == "linear"
    assert selected["retrieval"]["context_weight"] == cfg["retrieval"]["context_weight"]
    assert selected["selected_validation_sha256"] == split_fingerprint(data, "val")
    assert len(selected["selected_checkpoint_sha256"]) == 64
    best = max(rows, key=lambda row: row["checkpoint_score"])
    expected = torch.load(root / "selected/val/rankings.pt", weights_only=True)
    assert expected["score_config"]["coarse_beta"] == best["coarse_beta"]
    assert expected["score_config"]["ownership_background_logit"] == 0.0
    assert selected["selected_retrieval"]["tau_bg"] == -2.0
    assert selected["selected_ownership_background_logit"] == 0.0
    old_selection = copy.deepcopy(selected)
    del old_selection["selected_ownership_background_logit"]
    with pytest.raises(ValueError, match="validation used different ownership weights"):
        retrieve.retrieve(old_selection)
    assert (
        selected["selected_retrieval"]["fine_coarse_weight"]
        == best["fine_coarse_weight"]
    )
    assert selected["selected_retrieval"]["coverage_weight"] == 0.04
    assert json.loads((root / "selection.json").read_text())["index"] == best["index"]
    output = retrieve.retrieve(selected)
    evaluate_run(selected, data=data)
    assert torch.equal(output["rankings"], expected["rankings"])

    for key, value in (
        ("context_weight", 0.2),
        ("coverage_weight", 0.2),
        ("fine_coarse_weight", 0.5),
        ("coarse_beta", 3.0),
        ("top_m", 1),
    ):
        tampered = copy.deepcopy(selected)
        tampered["split"] = "test"
        tampered["retrieval"][key] = value
        with pytest.raises(
            ValueError, match="settings changed since val selection|must match training"
        ):
            retrieve.retrieve(tampered)
    # Chunking is operational, and may change without selecting a new method.
    selected["retrieval"]["fine_batch_size"] = 2
    assert torch.equal(retrieve.retrieve(selected)["rankings"], expected["rankings"])
    del selected["selected_retrieval"]
    with pytest.raises(ValueError, match="predates the scoring contract"):
        retrieve.retrieve(selected)

    with pytest.raises(ValueError, match="unknown calibration settings: top_m"):
        calibration.calibrate(
            {"rankings": [str(paths[0])], "output_dir": str(root), "top_m": [1]}
        )
    foreign = torch.load(paths[0], weights_only=True)
    foreign["provenance"]["checkpoint_sha256"] = "0" * 64
    torch.save(foreign, tmp_path / "foreign.pt")
    with pytest.raises(ValueError, match="must come from one checkpoint"):
        calibration.calibrate(
            {
                "rankings": [str(paths[1]), str(tmp_path / "foreign.pt")],
                "output_dir": str(tmp_path / "mixed"),
            }
        )


def test_token_checkpoint_rejects_native_dimension_mismatch_before_text(
    saved_pipeline, monkeypatch
):
    cfg, _, _ = saved_pipeline
    checkpoint = torch.load(cfg["checkpoint"], weights_only=True)
    checkpoint["native_input_dim"] += 1
    torch.save(checkpoint, cfg["checkpoint"])
    monkeypatch.setattr(
        retrieve,
        "load_text_modules",
        lambda *args, **kwargs: pytest.fail(
            "loaded text for incompatible native tokens"
        ),
    )
    with pytest.raises(ValueError, match="native token dimensions"):
        retrieve.retrieve(cfg)


@pytest.mark.parametrize(
    "architecture", [f"fafa-aligned-pair-cls-v{v}" for v in range(4, 10)]
)
def test_legacy_checkpoint_cannot_claim_person_token_pooling(
    saved_pipeline, monkeypatch, architecture
):
    cfg, _, _ = saved_pipeline
    checkpoint = torch.load(cfg["checkpoint"], weights_only=True)
    checkpoint["architecture_version"] = architecture
    torch.save(checkpoint, cfg["checkpoint"])
    monkeypatch.setattr(
        retrieve,
        "load_text_modules",
        lambda *args, **kwargs: pytest.fail(
            "loaded text for incompatible architecture"
        ),
    )
    with pytest.raises(ValueError, match="unsupported checkpoint architecture"):
        retrieve.retrieve(cfg)


@pytest.mark.parametrize("obsolete", ["scorer", "architecture"])
def test_obsolete_checkpoint_is_rejected_before_loading_text(
    saved_pipeline, monkeypatch, obsolete
):
    cfg, _, _ = saved_pipeline
    checkpoint = torch.load(cfg["checkpoint"], weights_only=True)
    if obsolete == "scorer":
        checkpoint["config"]["retrieval"]["fine_score_mode"] = "context_zscore"
    else:
        checkpoint["architecture_version"] = "older-architecture"
    torch.save(checkpoint, cfg["checkpoint"])
    monkeypatch.setattr(
        retrieve,
        "load_text_modules",
        lambda *a, **k: pytest.fail("loaded obsolete model"),
    )
    with pytest.raises(ValueError, match=obsolete):
        retrieve.retrieve(cfg)


def test_calibration_selects_fusion_that_corrects_a_fine_ranking_error(
    saved_pipeline, tmp_path
):
    cfg, data, _ = saved_pipeline
    from tests.helpers import _add_gallery_image, _fusion_example

    cache = retrieve.GalleryCache()
    _add_gallery_image(cache, data, "vx", "val")
    cfg["retrieval"]["top_m"] = 3
    source = retrieve.retrieve(cfg)
    source = _fusion_example(source, [5.6, 5.601, 1.6])
    source = replay_rankings(source, fine_coarse_weight=0)
    order = source["coarse_rankings"]
    assert source["rankings"][0, 0] == order[0, 1]
    path = tmp_path / "controlled-val.pt"
    torch.save(source, path)
    root = tmp_path / "fusion-selection"
    rows = calibration.calibrate(
        {
            "rankings": [str(path)],
            "output_dir": str(root),
            "fine_coarse_weights": [0, 0.15, 0.25],
        }
    )
    assert [row["full_map"] for row in rows] == [0.5, 1.0, 1.0]
    selected = yaml.safe_load((root / "selected.yaml").read_text())
    assert selected["selected_retrieval"]["fine_coarse_weight"] == 0.15
    assert selected["selected_retrieval"]["context_weight"] == 0.10
    assert selected["selected_retrieval"]["coverage_weight"] == 0.04


@pytest.mark.parametrize("context_weight", [0.0, 0.03])
def test_shared_identity_head_drives_coarse_and_fine_matching(
    tiny_ranker, context_weight
):
    _, model, _, _, _ = tiny_ranker
    with torch.no_grad():
        model.grounding.score.bias.fill_(5)
        model.identity_head.proj.bias.fill_(2)
    before = _rank(tiny_ranker, context_weight=context_weight, coarse_beta=0)
    assert before["coarse_topm_scores"].any()
    assert bool((before["coverage"] > 0).any())
    with torch.no_grad():
        model.identity_head.proj.weight.zero_()
        model.identity_head.proj.bias.zero_()
    after = _rank(tiny_ranker, context_weight=context_weight, coarse_beta=0)
    assert not after["coarse_topm_scores"].any()
    assert not after["coverage"].any()
    assert not after["context"].any()
    torch.testing.assert_close(
        after["fafa_binding"], torch.full_like(after["fafa_binding"], -1.1)
    )


@pytest.mark.parametrize("legacy_schema", [False, True])
def test_legacy_retrieval_replay_and_calibration_preserve_equivalent_scores(
    saved_pipeline, tmp_path, legacy_schema
):
    cfg, _, _ = saved_pipeline
    current = retrieve.retrieve(cfg)
    checkpoint = torch.load(cfg["checkpoint"], weights_only=True)
    checkpoint["config"]["model"].pop("text_lora")
    torch.save(checkpoint, cfg["checkpoint"])
    digest = sha256_file(cfg["checkpoint"])
    baseline = retrieve.retrieve(cfg)
    for key in (
        "coarse_rankings",
        "coarse_topm_scores",
        "rankings",
        "fafa_binding",
        "context",
        "coverage",
        "fine_scores",
        "fused_topm_scores",
    ):
        torch.testing.assert_close(baseline[key], current[key], rtol=0, atol=0)
    assert baseline["provenance"]["architecture_version"] == ARCHITECTURE_VERSION
    if legacy_schema:
        for item in (baseline, baseline["provenance"]):
            item["score_schema_version"] = item["schema_version"] = 4
            item["fine_matching"] = {
                **item["fine_matching"],
                "owner_mode": "crop_log_softmax",
                "background_logit": -3.5,
                "selection_threshold": 0.5,
            }
        # The old exporter also retained alternative pools. They must never
        # replace the Subject evidence selected by its recorded contract.
        baseline["binding_penalized"] = baseline["fafa_binding"] - 0.3
        baseline["binding_matched_mean"] = baseline["fafa_binding"] + 0.2
    replayed = replay_rankings(baseline)
    assert torch.equal(replayed["rankings"], baseline["rankings"])
    assert replayed["score_schema_version"] == baseline["score_schema_version"]
    path = tmp_path / "baseline-scores.pt"
    torch.save(baseline, path)
    source_digest = sha256_file(path)
    root = tmp_path / "baseline-calibration"
    rows = calibration.calibrate(
        {
            **_settings([path], root),
            "coverage_weights": [0.0, 0.06],
            "context_weights": [0.0, 0.02],
            "fine_coarse_weights": [0.10, 0.15],
        }
    )
    assert len(rows) == 8
    selected = yaml.safe_load((root / "selected.yaml").read_text())
    exported = torch.load(root / "selected/val/rankings.pt", weights_only=True)
    if legacy_schema:
        assert selected["selected_background_logit"] == -3.5
        assert exported["fine_matching"] == baseline["fine_matching"]
    else:
        deployed = retrieve.retrieve(selected)
        assert torch.equal(exported["rankings"], deployed["rankings"])
    assert selected["selected_checkpoint_sha256"] == digest
    assert exported["score_schema_version"] == baseline["score_schema_version"]
    assert sha256_file(cfg["checkpoint"]) == digest
    assert sha256_file(path) == source_digest


@pytest.mark.parametrize("incompatible", ["adapter_settings", "adapter_weights"])
def test_retrieval_rejects_incompatible_checkpoint_components(
    saved_pipeline, monkeypatch, incompatible
):
    cfg, _, _ = saved_pipeline
    checkpoint = torch.load(cfg["checkpoint"], weights_only=True)
    if incompatible == "adapter_settings":
        checkpoint["config"]["model"]["text_lora"] = {"enabled": True}
        expected = "LoRA settings differ"
    else:
        checkpoint["text_encoder"]["lora"] = {"weights": {}}
        expected = "LoRA is disabled"
    torch.save(checkpoint, cfg["checkpoint"])
    monkeypatch.setattr(
        retrieve,
        "load_text_modules",
        lambda *args, **kwargs: pytest.fail("loaded an incompatible checkpoint"),
    )
    with pytest.raises(ValueError, match=expected):
        retrieve.retrieve(cfg)


def test_legacy_replay_rejects_ambiguous_ownership_and_mixed_schema(tiny_ranker):
    output = _rank(tiny_ranker)
    output["score_schema_version"] = output["schema_version"] = 4
    output["provenance"] = {}
    with pytest.raises(ValueError, match="legacy replay requires explicit owner_mode"):
        replay_rankings(output)
    output["fine_matching"]["owner_mode"] = "crop_log_softmax"
    output["schema_version"] = SCORE_SCHEMA_VERSION
    with pytest.raises(
        ValueError, match="matching score_schema_version/schema_version"
    ):
        replay_rankings(output)


def test_calibration_rejects_saved_ablation_provenance(saved_pipeline, tmp_path):
    cfg, _, _ = saved_pipeline
    output = retrieve.retrieve(cfg)
    output["provenance"]["fine_score_ablation"] = True
    replayed = replay_rankings(output, context_weight=0.02)
    assert replayed["provenance"]["fine_score_ablation"] is True
    path = tmp_path / "diagnostic.pt"
    torch.save(replayed, path)
    with pytest.raises(ValueError, match="official validation export"):
        calibration.calibrate(_settings([path], tmp_path / "invalid-selection"))
    assert not (tmp_path / "invalid-selection/selected.yaml").exists()


def test_report_does_not_reinterpret_missing_legacy_pooling(saved_pipeline):
    from rcr.evaluation.report import ReportError, load_run

    cfg, data, _ = saved_pipeline
    output = retrieve.retrieve(cfg)
    evaluate_run(cfg, data=data, output=output)
    directory = Path(cfg["output"]["dir"]) / "val"
    path = directory / "run.json"
    run = json.loads(path.read_text())
    run["split"] = run["config"]["split"] = "test"
    run["architecture_version"] = BASELINE_ARCHITECTURE_VERSION
    run["score_schema_version"] = 4
    run["config"].update(
        selected_checkpoint_sha256=run["checkpoint_sha256"],
        selected_validation_sha256=run["validation_sha256"],
        selected_retrieval={
            key: run["retrieval"][key]
            for key in SELECTED_RETRIEVAL_KEYS
            if key != "pooling"
        },
    )
    path.write_text(json.dumps(run))
    with pytest.raises(ReportError, match="retrieval settings differ from validation"):
        load_run("proposed", directory, "test")
    # Current exports with missing selected fields are invalid even when both
    # sides omit the same setting; they must not acquire a guessed default.
    run["architecture_version"] = ARCHITECTURE_VERSION
    run["score_schema_version"] = SCORE_SCHEMA_VERSION
    run["retrieval"].pop("pooling")
    path.write_text(json.dumps(run))
    with pytest.raises(ReportError, match="validation-selected configuration"):
        load_run("proposed", directory, "test")


def test_each_crop_reads_selection_words_and_only_its_local_patch_ring():
    torch.manual_seed(91)
    model = RCRModel(dim=8, identity_dim=4, num_heads=2, native_input_dim=8).eval()
    scene = torch.randn(1, 24, 8, requires_grad=True)
    people = torch.randn(1, 2, 8, requires_grad=True)
    text = torch.randn(1, 2, 3, 8, requires_grad=True)
    mask = torch.tensor([[[True, True, False], [True, True, True]]])
    # One small top-left crop and one bottom-right crop on a 4 x 6 grid.
    boxes = torch.tensor([[[0.0, 0.0, 0.1, 0.2], [0.9, 0.8, 1.0, 1.0]]])
    with torch.no_grad():
        text[0, 0, 2].fill_(float("nan"))  # Masked words cannot change any logit.
    scores = model.grounding(scene, people, boxes, text, (4, 6), mask)
    scores[0, 0, 0].backward()
    assert scene.grad.abs().sum(-1).nonzero()[:, 1].tolist() == [0, 1, 6, 7]
    assert people.grad[0, 0].abs().sum() > 0 and not people.grad[0, 1].any()
    assert text.grad[0, 0, :2].abs().sum() > 0 and not text.grad[0, 0, 2].any()
    assert not text.grad[0, 1].any()
    swapped = model.grounding(scene, people, boxes, text.flip(1), (4, 6), mask.flip(1))
    torch.testing.assert_close(swapped, scores.flip(1))


def test_coarse_identity_weights_use_the_same_per_crop_owner_distribution():
    from rcr.proposed.scores import identity_scores

    people = torch.eye(2)
    gallery = torch.tensor([[[1.0, 0.0]]])
    logits = torch.tensor([[2.0, 2.0], [-3.0, 4.0], [12.0, -9.0]])
    roles = torch.tensor([True, True, False])
    probs = torch.cat((torch.zeros(1, 2), logits[:2])).softmax(0)[1:]
    expected = (probs[:, 0] / probs.sum(-1)).mean()
    torch.testing.assert_close(
        identity_scores(people, logits, gallery, subject_mask=roles)[0], expected
    )
