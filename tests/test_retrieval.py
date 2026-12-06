"""D + A4 scoring contracts, ownership routing and complete-ranking invariants."""

import math
from copy import deepcopy

import pytest
import torch

from rcr.common.data import load_rcr_data, split_image_ids, split_inputs
from rcr.proposed.conditions import caption_prompt, condition, selector_route, selectors
from rcr.proposed.contracts import checkpoint_fingerprint, validate_checkpoint_contract
from rcr.proposed.identity import crop_representation, identity_similarity
from rcr.proposed.matching import exclusive_membership, partial_identity_matching
from rcr.proposed.nn.reasoning import bound_context, pair_visual
from rcr.proposed.nn.selector import joint_decode, relative_positions
from rcr.proposed.ranking import (
    IdentityTable,
    assign_targets,
    coarse_order,
    rerank_topm,
)
from rcr.proposed.replay import replay_rankings, validate_artifact
from rcr.proposed.scores import (
    coarse_identity,
    confidence_features,
    context_readout,
    final_scores,
    identity_confidence,
    matched_identity,
    normalize_fusion_rows,
    pair_evidence,
    subject_weights,
)


def public(change, desc, subjects=2):
    return {
        "sample_id": "q",
        "query_image_id": "img",
        "final_desc": desc,
        "final_change": change,
        "subjects": [{"subject_id": i + 1} for i in range(subjects)],
    }


# Public parsing per case type.


def test_case_types_route_through_public_selectors_only():
    individual = public(
        "then retrieve target images where Subject 1 is smiling",
        "Identify Subject 1 as the man in a red shirt",
        subjects=1,
    )
    group = public(
        "then retrieve target images where the members of Subject 1 are sitting",
        "Identify Subject 1 as the group of children",
        subjects=1,
    )
    dual = public(
        "then retrieve target images where Subject 1 is wearing a hat while "
        "Subject 2 is holding a cup",
        "Identify Subject 1 as the woman on the left and Subject 2 as the man",
    )
    relational = public(
        "then retrieve target images where Subject 1 is standing to the left of "
        "Subject 2",
        "Identify Subject 1 as the boy and Subject 2 as the girl",
    )
    assert selector_route(individual) is None and len(selectors(individual)) == 1
    assert selectors(group) is None and condition(group) is None
    parsed = condition(dual)
    assert parsed.prompts == ("a person is wearing a hat", "a person is holding a cup")
    assert selector_route(dual)[0][1] == (-1, 0)  # "on the left" cue
    relation = condition(relational)
    assert relation.prompts == ("", "")
    assert [(e.actor, e.other, e.kind, e.sign) for e in relation.edges] == [
        (0, 1, "horizontal", -1)
    ]
    negated = public(
        "then retrieve target images where Subject 1 is not smiling and Subject 2 "
        "is sitting",
        "Identify Subject 1 as the boy and Subject 2 as the girl",
    )
    assert condition(negated).prompts[0] == ""
    assert caption_prompt(dual["final_change"]).startswith("a photo of a person is")


def test_selector_cues_and_equal_positions_share_rank():
    boxes = torch.tensor([[0.1, 0.0, 0.3, 1.0], [0.1, 0.0, 0.3, 1.0], [0.6, 0, 0.9, 1]])
    heads = torch.zeros(3, 4)
    geometry, ranks = relative_positions(boxes, heads, torch.zeros(3, dtype=torch.bool))
    assert ranks[:, 0].tolist() == [1, 1, 3] and ranks[:, 1].tolist() == [2, 2, 1]
    assert geometry[:, 8].tolist() == [0.0, 0.0, 0.0]


def test_joint_decode_private_nulls_distinct_people_and_ties():
    valid = torch.ones(1, 2, dtype=torch.bool)
    active = torch.ones(1, 2, dtype=torch.bool)
    logits = torch.tensor([[[5.0, 0.0], [5.0, 0.0]]])
    choices, confidence, tie = joint_decode(logits, torch.tensor(-10.0), valid, active)
    assert tie.item() and choices[0, 0] != choices[0, 1]
    choices, _, tie = joint_decode(
        torch.tensor([[[5.0, 0.0], [0.0, 4.0]]]), torch.tensor(-10.0), valid, active
    )
    assert choices.tolist() == [[0, 1]] and not tie.item()
    choices, confidence, _ = joint_decode(
        torch.tensor([[[-5.0, -5.0], [-5.0, -5.0]]]), torch.tensor(1.5), valid, active
    )
    assert choices.tolist() == [[-1, -1]] and 0 < confidence.item() <= 1


# Identity D, matching and coarse scores.


def test_missing_head_uses_body_cosine_and_projections_share_views():
    body = torch.nn.functional.normalize(torch.randn(3, 768), dim=-1)
    head = torch.nn.functional.normalize(torch.randn(3, 768), dim=-1)
    head[1] = 0
    valid = torch.tensor([True, False, True])
    native = crop_representation(body, head, valid)
    sim = identity_similarity("qd,td->qt", native, native, body_head=True)
    assert torch.allclose(sim[0, 1], body[0] @ body[1])
    assert torch.allclose(sim[0, 2], ((body[0] @ body[2]) + (head[0] @ head[2])) / 2)
    weights = (torch.randn(256, 768), torch.randn(256, 768))
    learned = crop_representation(body, head, valid, weights)
    assert learned.shape == (3, 513) and torch.count_nonzero(learned[1, 256:512]) == 0


def test_threshold_is_strict_and_targets_are_used_once():
    similarity = torch.tensor([[[0.5, 0.2], [0.6, 0.3]]])
    membership = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    valid = torch.ones(1, 2, dtype=torch.bool)
    indices, coverage = assign_targets(similarity, valid, membership, 0.3)
    assert indices.tolist() == [[-1, 0]]  # 0.3 at threshold is NULL; target 0 once.
    assert coverage.tolist() == [0.5]
    indices, _ = assign_targets(similarity, valid, membership, 0.1)
    assert sorted(indices[0].tolist()) == [0, 1]


def test_group_ownership_absent_subjects_and_image_without_people():
    membership = torch.tensor([[0.8, 0.2, 0.0], [0.0, 0.0, 0.0]])
    weights = subject_weights(membership[:, :2])
    assert torch.allclose(weights, torch.tensor([0.4, 0.1]))
    maxima = torch.tensor([[0.9, -1.0], [0.5, -1.0]])
    affinity = coarse_identity(weights, maxima)
    assert torch.allclose(affinity, torch.tensor([0.4 * 0.9 + 0.1 * 0.5 - 0.5, -1.0]))
    sim = torch.tensor([[[0.9, 0.1], [0.2, 0.7], [0.0, 0.0]]])
    assignment = torch.tensor([[0, 1, -1]])
    slots, complete, minimum = pair_evidence(sim, assignment, membership)
    # Two matched members of one Subject are not a singleton link.
    assert not complete.item() and slots.tolist() == [[-1, -1]]
    raw = matched_identity(sim, assignment, membership)
    assert torch.allclose(raw, torch.tensor([0.4 * 0.9 + 0.1 * 0.7]))
    group = torch.tensor([[0.8, 0.2, 0.0], [0.0, 0.0, 1.0]])
    sim = torch.tensor([[[0.9, 0.1], [0.2, 0.7], [0.3, 0.6]]])
    slots, complete, minimum = pair_evidence(sim, torch.tensor([[0, -1, 1]]), group)
    # Complete support reads the matched set; the NULL member lowers min sim.
    assert complete.item() and slots.tolist() == [[0, 1]] and minimum.item() == -1


def test_exclusive_fallback_membership_keeps_background_ties():
    logits = torch.tensor([[[0.0, 2.0, -1.0, 0.0], [1.0, 1.0, -2.0, -1.0]]])
    member = exclusive_membership(
        logits, torch.ones(1, 2, dtype=torch.bool), torch.ones(1, 4, dtype=torch.bool)
    )
    assert member[0, :, 2].sum() == 0  # all below background
    assert member[0, :, 3].sum() == 0  # a tie with background stays background
    assert member[0, 1, 0] > 0 and member[0, 0, 1] > 0
    assert member[0, 0, 0] == 0 and member[0, 1, 1] == 0


def test_coarse_order_drops_self_and_keeps_gallery_order_on_ties():
    support = torch.tensor([[False, True, True, True]])
    identity = normalize_fusion_rows(torch.tensor([[9.0, 1.0, 1.0, 1.0]]), support)
    caption = normalize_fusion_rows(torch.tensor([[9.0, 2.0, 2.0, 2.0]]), support)
    order, top = coarse_order(identity, caption, [0.25, 0.75], 2)
    assert order.tolist() == [[1, 2, 3]] and top.tolist() == [[1, 2]]


# Confidence and A4.


def test_confidence_logistic_or_margin_and_unsupported_candidates():
    complete = torch.tensor([True, False])
    minimum = torch.tensor([0.6, 0.9])
    calibration = {"confidence": None, "identity_margin": 0.5, "context_scale": 0.3}
    gate = identity_confidence(complete, minimum, 0.3, calibration)
    assert torch.allclose(gate, torch.tensor([0.6, 0.0]))
    sim = torch.tensor([[[0.8, 0.1, 0.2], [0.3, 0.7, 0.0]]])
    features = confidence_features(
        sim,
        torch.tensor([[True, True, False]]),
        torch.tensor([[0, 1]]),
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        None,
        torch.tensor([[True, False]]),
    )
    assert features[0, 4] == 0 and features[0, 5] == 0
    assert torch.allclose(features[0, :4], torch.tensor([0.7, 0.75, 0.4, 0.55]))
    calibration["confidence"] = {
        "center": [0.0] * 6,
        "scale": [1.0] * 6,
        "coef": [0.0] * 6,
        "bias": 0.0,
    }
    gate = identity_confidence(complete[:1], minimum[:1], 0.3, calibration, features)
    assert gate.tolist() == [0.5]


def test_context_readout_without_support_is_zero_and_keeps_confidence_term():
    bound = torch.tensor([[1.0, 2.0, 0.0], [5.0, 0.0, 0.0]])
    support = torch.tensor([[True, True, False], [False, False, False]])
    readout, center = context_readout(bound, bound, support, 0.5)
    assert center.tolist() == [1.0, 0.0]
    assert readout[1].tolist() == [0.0, 0.0, 0.0] and readout[0, 2] == 0
    base = torch.zeros(2, 3)
    confidence = torch.tensor([[1.0, 1.0, 0.5], [0.5, 0.0, 0.0]])
    final = final_scores(base, confidence, readout, 0.48, 1.44)
    assert final[1, 0] == pytest.approx(0.24)  # g term without parsed context
    assert final[0, 1] == pytest.approx(0.48 + 1.44 * math.tanh(1.0 / 0.5 * 1.0))


def test_role_swap_on_same_crops_changes_bound_but_not_unbound():
    torch.manual_seed(0)
    body = torch.randn(4, 2, 768)
    head = torch.randn(4, 2, 768)
    geometry = torch.rand(4, 2, 9)
    geometry[..., 8] = 1
    rank = torch.tensor([[[1, 2], [2, 1]]]).expand(4, -1, -1)
    visuals = pair_visual(body, head, torch.randn(4, 768), geometry, rank)
    vectors = torch.nn.functional.normalize(torch.randn(2, 768), dim=-1)
    edges = [(0, 1, "horizontal", -1)]
    bound, swapped = bound_context(vectors, ((-1, 0), (0, 0)), edges, visuals)
    flipped, back = bound_context(vectors, ((-1, 0), (0, 0)), edges, visuals.flipped())
    assert torch.allclose(bound, back) and torch.allclose(swapped, flipped)
    assert not torch.allclose(bound, swapped)
    assert torch.allclose((bound + swapped) / 2, (flipped + back) / 2)
    empty = torch.zeros(2, 768)
    zero, _ = bound_context(empty, ((0, 0), (0, 0)), [], visuals)
    assert torch.count_nonzero(zero) == 0


# End-to-end retrieval on cached synthetic data.


@pytest.fixture
def imported(saved_pipeline):
    selected, data, checkpoint = saved_pipeline
    return selected, data, checkpoint


def retrieve_val(cfg, **overrides):
    from rcr.proposed.retrieve import retrieve

    cfg = deepcopy(cfg)
    cfg["split"] = "val"
    for key in list(cfg):
        if key.startswith("selected_"):
            del cfg[key]
    for key, value in overrides.items():
        section, name = key.split(".")
        cfg[section][name] = value
    return retrieve(cfg)


def test_complete_rankings_exclude_reference_and_replay(imported, tmp_path):
    selected, data, _ = imported
    cfg = {**selected, "output": {"dir": str(tmp_path / "val")}}
    output = retrieve_val(cfg)
    assert validate_artifact(output)
    gallery = split_image_ids(data, "val")
    query = [row["query_image_id"] for row in split_inputs(data, "val")]
    for row, reference in zip(output["rankings"].tolist(), query, strict=True):
        assert gallery.index(reference) not in row
        assert len(set(row)) == len(gallery) - 1
    report = replay_rankings(output)
    assert report["rank_mismatches"] == 0 and report["final_max_abs"] == 0


def test_batch_and_chunk_sizes_keep_the_ranking_contract(imported, tmp_path):
    selected, _, _ = imported
    small = retrieve_val(
        {**selected, "output": {"dir": str(tmp_path / "a")}},
        **{
            "retrieval.query_batch_size": 1,
            "retrieval.fine_batch_size": 1,
            "retrieval.selector_batch_size": 1,
        },
    )
    large = retrieve_val({**selected, "output": {"dir": str(tmp_path / "b")}})
    assert torch.equal(small["rankings"], large["rankings"])
    assert torch.equal(small["matched_indices"], large["matched_indices"])
    torch.testing.assert_close(small["final_scores"], large["final_scores"])


def test_condition_change_keeps_ownership_and_assignment(imported, tmp_path):
    from rcr.proposed.nn.encoders import NativeTextCache
    from rcr.proposed.nn.model import RCRModel
    from rcr.proposed.ranking import retrieve_rankings
    from rcr.proposed.retrieve import load_checkpoint

    selected, data, checkpoint_path = imported
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.nn.encoders import QueryTextCache

    cache = GalleryCache(**gallery_cache_options(selected))
    model = RCRModel.from_checkpoint(
        load_checkpoint(checkpoint_path)[0], torch.device("cpu")
    )
    text = QueryTextCache(selected["data"]["text_cache"])
    samples = split_inputs(data, "val")
    changed = [
        {**row, "final_change": row["final_change"].replace("sitting", "smiling")}
        for row in samples
    ]
    prompts = NativeTextCache(selected["data"]["native_text_cache"])
    extra = [caption_prompt(row["final_change"]) for row in changed]
    extra += [p for row in changed for p in condition(row).prompts if p]
    from tests.helpers import write_native_text

    root = tmp_path / "native-changed"
    write_native_text(root, samples, extra)
    prompts = NativeTextCache(root)
    gallery = split_image_ids(data, "val")
    device = torch.device("cpu")
    first = retrieve_rankings(
        samples, cache, model, prompts, text, device, gallery_ids=gallery
    )
    second = retrieve_rankings(
        changed, cache, model, prompts, text, device, gallery_ids=gallery
    )
    assert torch.equal(first["membership"], second["membership"])
    assert first["routes"] == second["routes"]
    # The caption changes the coarse order; compare each fixed candidate image.
    for key in ("matched_indices", "coverage"):
        for run_a, run_b in ((first, second), (second, first)):
            for i, top in enumerate(run_a["coarse_topm"].tolist()):
                where = {
                    image: j for j, image in enumerate(run_b["coarse_topm"][i].tolist())
                }
                for j, image in enumerate(top):
                    assert torch.equal(run_a[key][i, j], run_b[key][i, where[image]])
    assert not torch.equal(
        first["components"][..., 1].sort().values,
        second["components"][..., 1].sort().values,
    )


def test_checkpoints_with_wrong_provenance_are_rejected(imported, tmp_path):
    from rcr.proposed.retrieve import load_checkpoint

    selected, _, checkpoint_path = imported
    checkpoint, _ = load_checkpoint(checkpoint_path)
    validate_checkpoint_contract(checkpoint)
    tampered = deepcopy(checkpoint)
    tampered["recipe"]["context_weight"] = 2.0
    with pytest.raises(ValueError, match="fingerprint"):
        validate_checkpoint_contract(tampered)
    other = {**deepcopy(checkpoint), "architecture_version": "siglip2-subject-aligned"}
    with pytest.raises(ValueError, match="architecture"):
        validate_checkpoint_contract(other)
    encoder = deepcopy(checkpoint)
    encoder["encoder"]["text"] = {**encoder["encoder"]["text"], "revision": "main"}
    encoder["fingerprint"] = checkpoint_fingerprint(encoder)
    path = tmp_path / "encoder.pt"
    torch.save(encoder, path)
    with pytest.raises(ValueError, match="encoders differ"):
        retrieve_val(
            {
                **selected,
                "checkpoint": str(path),
                "output": {"dir": str(tmp_path / "x")},
            }
        )
    test = {
        **selected,
        "split": "test",
        "output": {"dir": str(tmp_path / "t")},
        "selected_checkpoint_sha256": "0" * 64,
    }
    from rcr.proposed.retrieve import retrieve

    with pytest.raises(ValueError, match="validation-selected"):
        retrieve(test)


def test_identity_table_similarity_matches_dense_padding():
    values = torch.nn.functional.normalize(torch.randn(5, 513), dim=-1)
    values[:, -1] = 1
    table = IdentityTable(
        values,
        torch.tensor([0, 0, 1, 2, 2]),
        torch.tensor([0, 2, 3]),
        torch.tensor([2, 1, 2]),
    )
    reference = values[:2]
    sim, valid = table.similarity(reference, torch.tensor([2, 1]))
    assert valid.tolist() == [[True, True], [True, False]]
    dense = identity_similarity("qd,td->qt", reference, values, body_head=True)
    torch.testing.assert_close(sim[0], dense[:, 3:5])
    torch.testing.assert_close(sim[1, :, 0], dense[:, 2])


def test_rerank_is_stable_and_keeps_the_coarse_tail():
    order = torch.tensor([[3, 1, 2, 0]])
    top = order[:, :3]
    ranks = rerank_topm(order, top, torch.tensor([[1.0, 2.0, 1.0]]))
    assert ranks.tolist() == [[1, 3, 2, 0]]
    _ = partial_identity_matching  # Shared solver remains part of the contract.
    assert load_rcr_data is not None
