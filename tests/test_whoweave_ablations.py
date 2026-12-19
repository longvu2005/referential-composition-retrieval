"""Registered controls on synthetic public tensors; no RCR fitting or TEST inputs."""

import copy
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rcr.common.config import load_config
from rcr.common.official import official_methods, study
from rcr.common.protocol import seed_config
from rcr.common.runtime import rng_state, seed_everything
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.ablation import (
    ABLATION_REGISTRY,
    build_reranker,
    normalization_probe,
)
from rcr.whoweave.ablation.subject_balanced_pooling import subject_balanced_pool
from rcr.whoweave.ablation.unbound_pooling import unbound_pool
from rcr.whoweave.grounding.ablation import (
    GROUNDING_ABLATIONS,
    build_grounder,
    grounding_variant_config,
)
from rcr.whoweave.grounding.model import GEOMETRY, decode_without_count, membership_loss
from rcr.whoweave.rerank.evaluate import score_shortlist
from rcr.whoweave.rerank.model import PersonEvidencePooling, reassign_condition_rows
from rcr.whoweave.rerank.probes import (
    collision_proxy,
    gate_probe,
    paired_probe_summary,
    pooling_population,
)
from rcr.whoweave.rerank.train import fit_normalization_moments, fit_reranker


@pytest.mark.parametrize("sizes", [(2, 1), (1, 0), (0, 0), (2, 2), (1,), (3,)])
def test_subject_balancing_exact_formula_padding_and_permutation(sizes):
    slots = torch.tensor(
        [[s for s, n in enumerate(sizes) for _ in range(n)] + [-1, -1]]
    )
    member = slots >= 0
    e = torch.arange(2 * slots.numel() * 3).float().reshape(2, -1, 3) / 10
    local = torch.zeros(2, dtype=torch.long)
    pool = PersonEvidencePooling()
    # Compute identical u_i once, without a reference-member reduction.
    u = torch.cat((e.sum(0) / 3, e.amax(0)), -1)
    expected = sum(
        (u[slots[0] == s].sum(0) / max(1, n) for s, n in enumerate(sizes)),
        torch.zeros(6),
    ) / len(sizes)
    actual = subject_balanced_pool(
        pool, e, local, member, slots, torch.tensor([len(sizes)]), 1, 1
    )
    torch.testing.assert_close(actual[0, 0], expected)
    order = torch.arange(slots.numel()).flip(0)
    other = subject_balanced_pool(
        pool,
        e[:, order],
        local,
        member[:, order],
        slots[:, order],
        torch.tensor([len(sizes)]),
        1,
        1,
    )
    torch.testing.assert_close(actual, other)
    if len(sizes) == 1 or (sizes[0] == sizes[-1] and sizes[0]):
        torch.testing.assert_close(actual, pool(e, local, member, 1, 1))


def brute_unbound(encoder, x, local, member, B, m):
    result = []
    for c in range(B * m):
        v = x[local == c]
        n = len(v)
        parts = []
        for r in range(member.shape[1]):
            if not n or not member[c // m, r]:
                parts.append(x.new_zeros(2 * encoder[2].out_features))
                continue
            a = v[:, r, :1, None].transpose(1, 2).expand(n, n, 1)
            b = v[:, r, 1:][None].expand(n, n, 2)
            e = encoder(torch.cat((a, b), -1).reshape(n * n, 3))
            parts.append(torch.cat((e.sum(0) / (n * (n + 1)), e.amax(0))))
        weight = member[c // m].to(x.dtype)
        result.append(
            (torch.stack(parts) * weight[:, None]).sum(0) / weight.sum().clamp_min(1)
        )
    return torch.stack(result).reshape(B, m, -1)


@pytest.mark.parametrize("chunk", [1, 2, 7, 256])
def test_unbound_chunked_forward_backward_bruteforce(chunk):
    torch.manual_seed(7)
    encoder = nn.Sequential(
        nn.Linear(3, 7), nn.GELU(), nn.Linear(7, 4), nn.GELU()
    ).double()
    other = copy.deepcopy(encoder)
    local = torch.repeat_interleave(torch.arange(6), torch.tensor([0, 1, 2, 3, 5, 0]))
    member = torch.tensor([[True, True, False], [True, False, False]])
    x = torch.randn(len(local), 3, 3, dtype=torch.double, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    actual = unbound_pool(encoder, x, local, member, 2, 3, chunk_size=chunk)
    expected = brute_unbound(other, y, local, member, 2, 3)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad)
    for a, b in zip(encoder.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)
    # n=1 exactly recovers the main formula at equal moments and weights.
    bound = PersonEvidencePooling()(
        encoder(x) * member[local // 3][..., None], local, member, 2, 3
    )
    torch.testing.assert_close(actual[0, 1], bound[0, 1])
    assert torch.count_nonzero(actual[0, 0]) == 0


def test_unbound_condition_permutation_changes_bound_but_not_unbound():
    torch.manual_seed(41)
    encoder = nn.Sequential(nn.Linear(3, 8), nn.GELU(), nn.Linear(8, 4), nn.GELU())
    x = torch.randn(4, 2, 3)
    y = x.clone()
    y[..., 1:] = x[torch.tensor([2, 0, 3, 1]), :, 1:]
    local = torch.zeros(4, dtype=torch.long)
    member = torch.ones(1, 2, dtype=torch.bool)
    a = unbound_pool(encoder, x, local, member, 1, 1, chunk_size=3)
    b = unbound_pool(encoder, y, local, member, 1, 1, chunk_size=7)
    torch.testing.assert_close(a, b)
    pool = PersonEvidencePooling()
    assert not torch.allclose(
        pool(encoder(x), local, member, 1, 1), pool(encoder(y), local, member, 1, 1)
    )


@pytest.mark.parametrize("seed", [0, 7, 21])
def test_reassignment_is_bijective_derangement_stable_ids(seed):
    counts = torch.tensor([0, 1, 2, 3, 8])
    seg = torch.repeat_interleave(torch.arange(5), counts)
    pos = torch.cat([torch.arange(n) for n in counts])
    keys = [("query", f"image-{i}") for i in range(5)]
    rng = torch.get_rng_state().clone()
    mapping = reassign_condition_rows(seg, pos, counts, seed, keys=keys)
    assert torch.equal(rng, torch.get_rng_state())
    for s, n in enumerate(counts):
        use = torch.where(seg == s)[0]
        assert sorted(mapping[use].tolist()) == use.tolist()
        assert torch.equal(seg[mapping[use]], seg[use])
        if n > 1:
            assert (mapping[use] != use).all()
    # Rebuild each image as a separate chunk and reorder its segment number.
    for s in [4, 2, 1, 3]:
        use = torch.where(seg == s)[0]
        mapped = reassign_condition_rows(
            torch.zeros(len(use), dtype=torch.long),
            pos[use],
            counts[s : s + 1],
            seed,
            keys=[keys[s]],
        )
        assert torch.equal(mapping[use], use[mapped])
    evidence = torch.arange(len(seg) * 3).reshape(-1, 3)
    assert sorted(map(tuple, evidence[mapping].tolist())) == sorted(
        map(tuple, evidence.tolist())
    )


def test_reject_removed_control_before_build():
    cfg = load_config("configs/whoweave.yaml")
    cfg["ablation"] = "sentence-condition"
    with pytest.raises(ValueError, match="unknown"):
        build_reranker(cfg)


def synthetic_case():
    from test_whoweave_consistency import RerankingTest

    case = RerankingTest()
    case.setUp()
    run = case.run_data
    run["within_candidate_position"] = torch.tensor([0, 1] * 4)
    run["flat_detection_counts"] = torch.full((4,), 2)
    run.update(
        sample_ids=["q0", "q1"],
        split="train",
        public_subject_counts=torch.tensor([2, 2]),
        candidate_keys=[("q0", "a"), ("q0", "b"), ("q1", "a"), ("q1", "b")],
        full_positive_mask=torch.tensor([[True, False], [False, True]]),
    )
    return case


@pytest.mark.parametrize("seed", [0, 7, 21])
@pytest.mark.parametrize("arm", [None, *ABLATION_REGISTRY])
def test_every_reranker_arm_initialization_rng_batches_gradients_and_repeat(seed, arm):
    case = synthetic_case()
    ev = case.ev
    run = case.run_data
    cfg = seed_config(load_config("configs/whoweave.yaml"), seed)
    cfg["rerank"]["train"].update(
        epochs=2, validation_epochs=[2], batch_size=1, normalization_batch_size=1
    )
    if arm == "image-level-fusion":
        run["initial_z_id"] = torch.tensor([[2.0, 3.0], [5.0, 4.0]])
    ev.banks = {"train": [run]}
    upstream = tensor_digest(run)
    seed_everything(seed)
    normalization_probe(cfg)
    main_rng = torch.get_rng_state().clone()
    main = build_reranker(cfg)
    final_rng = torch.get_rng_state().clone()
    cfg["ablation"] = arm
    seed_everything(seed)
    stats = fit_normalization_moments(ev, [run], torch.arange(2), cfg)
    assert torch.equal(torch.get_rng_state(), main_rng)
    torch.set_rng_state(main_rng)
    variant = build_reranker(cfg)
    assert torch.equal(torch.get_rng_state(), final_rng)
    for name, p in variant.named_parameters():
        shared = dict(main.named_parameters()).get(name)
        if shared is None:
            continue
        if arm == "image-level-fusion" and name == "fusion.hidden_layers.0.weight":
            assert p.shape == (shared.shape[0], 3)
        else:
            assert torch.equal(p, shared), (arm, name)
    # Production fitter owns an isolated sampler; record every query batch.
    torch.set_rng_state(main_rng)
    normalization = {"moments": stats, "rng_after_probe": rng_state()}
    seen = []

    def capture(module, args):
        seen.append(args[2].tolist())

    from unittest.mock import patch

    import rcr.whoweave.rerank.train as training

    def make(config):
        model = build_reranker(config)
        model.register_forward_pre_hook(capture)
        return model

    with patch.object(training, "build_reranker", make):
        a, _, _ = fit_reranker(cfg, ev, seed, normalization=normalization)
        order_a = copy.deepcopy(seen)
        seen.clear()
        b, _, _ = fit_reranker(cfg, ev, seed, normalization=normalization)
    g = torch.Generator().manual_seed(seed)
    expected = [[int(i)] for _ in range(2) for i in torch.randperm(2, generator=g)]
    assert order_a == seen == expected
    assert tensor_digest(a.state_dict()) == tensor_digest(b.state_dict())
    assert tensor_digest(run) == upstream
    grads = [p.grad for p in a.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_global_gate_scope_gradient_and_missing_scene():
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    cfg["ablation"] = "global-crop-share"
    model = build_reranker(cfg)
    model.fusion.output_layer.weight.data.fill_(0.2)
    out = model(case.ev, case.run_data, torch.arange(2), case.stats)
    out.sum().backward()
    gate = model.scene_interaction.crop_gate_bias
    assert gate.grad is not None and gate.grad.abs() > 0
    report = gate_probe(case.ev, model, case.stats, case.run_data, 1)
    assert (
        max(report["crop_share_quantiles"]) - min(report["crop_share_quantiles"]) == 0
    )
    assert report["scene_pairs"] <= report["valid_pairs"]
    context = model.scene_interaction
    cos = [torch.randn(3, 2), torch.randn(3, 2)]
    saved = cos[0].clone()
    context.mix(
        cos,
        torch.randn(3, 2),
        torch.randn(3, 2),
        torch.tensor([False, True, True]),
        case.ev,
        torch.tensor([1, 0]),
        torch.tensor([0, 1, 0]),
        torch.tensor([0, 1]),
    )
    assert torch.equal(cos[0][0], saved[0])
    share = cfg["rerank"]["model"]["apsi"]["initial_crop_share"]
    assert report["crop_share_quantiles"] == [torch.tensor(share).item()] * 5


def test_reassign_scores_batch_invariance_and_subject_relabel():
    case = synthetic_case()
    model = case.model
    run = case.run_data
    ev = case.ev
    stats = case.stats
    scores = [
        score_shortlist(ev, model, stats, run, b, reassignment_seed=21) for b in (1, 2)
    ]
    torch.testing.assert_close(*scores)
    changed = copy.deepcopy(run)
    changed["reference_subject_indices"] = 1 - changed["reference_subject_indices"]
    regular = score_shortlist(ev, model, stats, run, 2)
    torch.testing.assert_close(regular, score_shortlist(ev, model, stats, changed, 2))
    torch.testing.assert_close(
        regular, score_shortlist(ev, model, stats, run, 2, diagnostic="membership-swap")
    )
    assert not hasattr(model, "diagnostic")


def ground_fixture():
    torch.manual_seed(0)
    text = torch.randn(1, 2, 768)
    tokens = torch.randn(1, 2, 3, 768)
    body = torch.randn(1, 3, 768)
    head = torch.randn(1, 3, 768)
    geom = torch.randn(1, 3, GEOMETRY)
    geom[..., 2:4] = 1
    subj = torch.ones(1, 2, dtype=torch.bool)
    det = torch.ones(1, 3, dtype=torch.bool)
    gold = torch.tensor([[[True, False, False], [False, True, False]]])
    return [
        text,
        tokens,
        torch.ones(1, 2, 3, dtype=torch.bool),
        body,
        head,
        geom,
        subj,
        det,
        torch.tensor([[1, 2, 0]]),
        torch.zeros(1, 2, dtype=torch.long),
        gold,
    ]


@pytest.mark.parametrize("arm", GROUNDING_ABLATIONS)
def test_grounding_arms_isolate_contribution_loss_and_backward(arm):
    cfg = load_config("configs/whoweave.yaml")["grounding"]
    torch.manual_seed(7)
    main = build_grounder(cfg).eval()
    rng = torch.get_rng_state().clone()
    torch.manual_seed(7)
    model = build_grounder(cfg, arm).eval()
    assert torch.equal(torch.get_rng_state(), rng)
    model.load_state_dict(main.state_dict())
    with torch.no_grad():
        model.geometry_projection.weight.normal_(0, 0.001)
        model.context_gain.fill_(1)
        model.relative_geometry_kernel.weight.fill_(0.1)
    main.load_state_dict(model.state_dict())
    batch = ground_fixture()
    args = batch[:6] + [batch[7]]
    s, p = main(*args)
    v, prior = model(*args)
    lifted = torch.cat((batch[0], torch.ones_like(batch[0][..., :1])), -1)
    if arm == "without-learned-matching":
        torch.testing.assert_close(
            v, s - main.learned_matching_score(batch[0], batch[3], batch[4])
        )
    elif arm == "without-text-geometry":
        torch.testing.assert_close(
            v, s - main.text_geometry_score(batch[1], batch[2], batch[5])
        )
        assert (
            model.person_context and model.relative_geometry_kernel.weight.requires_grad
        )
    elif arm == "without-person-context":
        cos = 0.8 * batch[0] @ batch[3].transpose(1, 2) + 0.2 * batch[0] @ batch[
            4
        ].transpose(1, 2)
        torch.testing.assert_close(
            v, s - main.person_context_score(cos, lifted, batch[5], batch[7])
        )
    else:
        torch.testing.assert_close(v, s)
    terms = {}
    loss, _ = membership_loss(model, batch, terms=terms)
    loss.backward()
    assert torch.isfinite(loss) and all(
        p.grad is None or p.grad.isfinite().all() for p in model.parameters()
    )
    disabled = {
        "without-learned-matching": "description_projection.weight",
        "without-text-geometry": "geometry_projection.weight",
        "without-person-context": "context_gain",
        "without-count-prior": "count_prior.weight",
    }
    if arm in disabled:
        assert dict(model.named_parameters())[disabled[arm]].grad is None
    if arm == "without-count-prior":
        assert terms["count_nll"] == 0 and torch.count_nonzero(prior) == 0
    if arm == "without-within-set-contrast":
        assert terms["contrast"] == 0


def test_no_count_decoder_exact_exclusivity_nonempty_and_no_cap():
    rng = np.random.default_rng(3)
    for S, K in ((1, 0), (2, 1), (2, 2), (2, 4), (1, 8)):
        w = rng.normal(size=(S, K))
        sets = decode_without_count(w)
        used = [j for group in sets for j in group]
        assert len(used) == len(set(used))
        if K >= S:
            assert all(sets)
        value = sum(w[s, j] for s, group in enumerate(sets) for j in group)
        options = []
        for labels in itertools.product(range(-1, S), repeat=K):
            if K >= S and not all(s in labels for s in range(S)):
                continue
            if K < S and -1 in labels:
                continue
            options.append(sum(w[s, j] for j, s in enumerate(labels) if s >= 0))
        assert value == pytest.approx(max(options))
    assert decode_without_count(np.ones((1, 8))) == [list(range(8))]


def test_grounding_and_sentence_artifact_scopes(tmp_path):
    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"].update(output_root=str(tmp_path), seed=0)
    main = seed_config(cfg, 0)
    from rcr.whoweave.evidence.fitted import phase_path

    for arm in GROUNDING_ABLATIONS:
        bound = grounding_variant_config(main, arm)
        assert (
            bound["grounding"]["predictions_path"]
            != main["grounding"]["predictions_path"]
        )
        assert (
            bound["evidence"]["candidate_bank_dir"]
            != main["evidence"]["candidate_bank_dir"]
        )
        assert bound["data"] == main["data"]
    for arm in ABLATION_REGISTRY:
        bound = seed_config({**cfg, "ablation": arm}, 0)
        assert bound["evidence"] == main["evidence"]
        assert phase_path(bound, "scene-basis") == phase_path(main, "scene-basis")
        assert phase_path(bound, "normalization") != phase_path(main, "normalization")


def test_probe_populations_collision_ties_and_album_macro():
    case = synthetic_case()
    run = case.run_data
    ev = case.ev
    population = pooling_population(run)
    assert population["swap_eligible"].all()
    run["reference_detection_rows"][0, 1] = -1
    run["reference_subject_indices"][0, 1] = -1
    population = pooling_population(run)
    assert population["empty_subject"][0] and population["unequal_members"][0]
    assert not population["swap_eligible"][0]
    # Zero phi forces a tie: both roles select position 0, with explicit denominator.
    for p in case.model.person_encoder.parameters():
        p.data.zero_()
    report = collision_proxy(ev, case.model, case.stats, run, 2)
    assert report["eligible_candidate_images"] == 2 and report["rate"] == 1
    assert all(row["argmax"] == [0, 0] for row in report["records"])
    cases = np.array(["INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL"])
    result = paired_probe_summary(
        np.full(4, 0.1), cases, np.array(["a", "b", "c", "d"]), draws=200
    )
    assert result["delta_points"] == pytest.approx(10)
    assert result["macro"]["ci95"] == pytest.approx([10, 10])
    assert 0 < result["macro"]["valid_draws"] < 200


def test_oracle_refuses_other_splits_before_reading():
    from rcr.whoweave.grounding.oracle import (
        oracle_membership_probe,
        oracle_memberships,
    )

    for split in ("train", "test"):
        with pytest.raises(PermissionError, match="VAL diagnostic"):
            oracle_membership_probe(None, None, None, None, split=split)
        with pytest.raises(PermissionError, match="VAL diagnostic"):
            oracle_memberships(None, None, None, None, split=split)


@pytest.mark.parametrize("chunk", [1, 4, 256])
def test_unbound_tied_maximum_has_bruteforce_subgradient(chunk):
    encoder = nn.Sequential(
        nn.Linear(3, 4), nn.GELU(), nn.Linear(4, 2), nn.GELU()
    ).double()
    for p in encoder.parameters():
        p.data.zero_()
    other = copy.deepcopy(encoder)
    x = torch.ones(3, 2, 3, dtype=torch.double, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    local = torch.zeros(3, dtype=torch.long)
    member = torch.ones(1, 2, dtype=torch.bool)
    a = unbound_pool(encoder, x, local, member, 1, 1, chunk_size=chunk)
    b = brute_unbound(other, y, local, member, 1, 1)
    a.sum().backward()
    b.sum().backward()
    torch.testing.assert_close(a, b)
    for p, q in zip(encoder.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    torch.testing.assert_close(x.grad, y.grad)


@pytest.mark.parametrize("arm", GROUNDING_ABLATIONS)
def test_grounding_registry_training_resume_and_epoch_prediction(tmp_path, arm):
    from test_whoweave_protocol import _grounding_tiny

    from rcr.whoweave.grounding.train import fit_grounder, predict_member_sets

    cfg = load_config("configs/whoweave.yaml")["grounding"]
    cfg.update(epochs=2, validation_epochs=[1, 2], batch_size=2, token_length=4)
    cfg, items, tokens = _grounding_tiny()
    cfg.update(epochs=2, validation_epochs=[1, 2])
    folder = tmp_path / arm
    a = fit_grounder(
        items,
        cfg,
        tokens,
        "cpu",
        seed=7,
        output=folder,
        signature="same-public-inputs",
        arm=arm,
    )
    b = fit_grounder(
        items,
        cfg,
        tokens,
        "cpu",
        seed=7,
        output=folder,
        signature="same-public-inputs",
        arm=arm,
    )
    assert tensor_digest(a.state_dict()) == tensor_digest(b.state_dict())
    assert predict_member_sets(a, items, cfg, tokens, "cpu") == predict_member_sets(
        b, items, cfg, tokens, "cpu"
    )
    saved = torch.load(folder / "last.pt", weights_only=True)
    assert saved["grounding_arm"] == arm and saved["epoch"] == 2
    other = next(k for k in GROUNDING_ABLATIONS if k != arm)
    with pytest.raises(ValueError, match="cannot resume"):
        fit_grounder(
            items,
            cfg,
            tokens,
            "cpu",
            seed=7,
            output=folder,
            signature="same-public-inputs",
            arm=other,
        )


def test_architecture_does_not_require_preparation():
    cfg = load_config("configs/whoweave.yaml")
    assert "ownership_fit" not in cfg["evidence"]
    assert "sentence-condition" not in ABLATION_REGISTRY


def test_registries_match_study_order():
    assert len(ABLATION_REGISTRY) == 23
    assert list(ABLATION_REGISTRY) == official_methods()[1:]
    assert list(GROUNDING_ABLATIONS) == list(study()["grounding_only"])


def test_position_free_selection_and_crop_only_never_reads_patches():
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    model = build_reranker(cfg)
    model.fusion.output_layer.weight.data.fill_(0.1)
    a = model(case.ev, case.run_data, torch.arange(2), case.stats)
    case.ev.scene_tokens.position_buckets = 32 - case.ev.scene_tokens.position_buckets
    b = model(case.ev, case.run_data, torch.arange(2), case.stats)
    assert torch.equal(a, b)
    cfg["ablation"] = "without-apsi"
    crop = build_reranker(cfg)
    crop.fusion.output_layer.weight.data.fill_(0.1)
    del case.ev.scene_tokens
    assert crop(case.ev, case.run_data, torch.arange(2), case.stats).isfinite().all()


@pytest.mark.parametrize("stage", ["ablation", "grounding-ablation"])
def test_driver_scopes_and_preparation_before_training(tmp_path, stage):
    import json
    import os
    import subprocess
    import sys

    wrapper = tmp_path / "driver-python"
    log = tmp_path / "calls.jsonl"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        + """import json,os,sys
from pathlib import Path
if sys.argv[1] == '-c':
    os.execv(sys.executable,[sys.executable,*sys.argv[1:]])
with Path(os.environ['RCR_DRIVER_CALLS']).open('a') as f:
    f.write(json.dumps(sys.argv[1:])+'\\n')
"""
    )
    wrapper.chmod(0o755)
    env = {**os.environ, "PYTHON": str(wrapper), "RCR_DRIVER_CALLS": str(log)}
    subprocess.run(
        ["bash", "scripts/whoweave.bash", stage, "all"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert not any("test" in row or "predict-grounding" in row for row in calls)
    if stage == "ablation":
        assert len(calls) == 7 * len(ABLATION_REGISTRY)
        for arm in official_methods()[1:]:
            selected = [row for row in calls if f"ablation={arm}" in row]
            assert [row[1] for row in selected] == [
                "train-reranker",
                "train-role-term",
            ] * 3 + ["evaluate-reranker"]
    else:
        for arm in GROUNDING_ABLATIONS:
            selected = [row for row in calls if arm in row]
            expected = ["train-grounding"] * 3
            assert [row[1] for row in selected] == expected


def test_unbound_full_model_condition_row_permutation_at_nonzero_output():
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    torch.manual_seed(31)
    main = build_reranker(cfg)
    cfg["ablation"] = "unbound-pooling"
    torch.manual_seed(31)
    unbound = build_reranker(cfg)
    with torch.no_grad():
        main.fusion.output_layer.weight.normal_(0, 0.5)
        unbound.fusion.output_layer.weight.copy_(main.fusion.output_layer.weight)
    original = score_shortlist(case.ev, main, case.stats, case.run_data, 2)
    moved = score_shortlist(
        case.ev, main, case.stats, case.run_data, 2, reassignment_seed=7
    )
    assert (original - moved).abs().max() > torch.finfo(original.dtype).eps
    a = score_shortlist(case.ev, unbound, case.stats, case.run_data, 2)
    b = score_shortlist(
        case.ev, unbound, case.stats, case.run_data, 1, reassignment_seed=7
    )
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize(
    "arm",
    [
        "fixed-token-ownership",
        "frozen-init-ownership",
        "frozen-init-ownership-end-to-end",
    ],
)
def test_old_control_settings_rejected(arm):
    cfg = load_config("configs/whoweave.yaml")
    with pytest.raises(ValueError, match="unknown"):
        build_reranker({**cfg, "ablation": arm})


@pytest.mark.parametrize(
    "arm", ["without-apsi", "without-max-pooling", "without-bilinear-reader"]
)
def test_no_learning_control_refuses_incomplete_main_lock(tmp_path, arm):
    from rcr.common.io import write_json
    from rcr.common.protocol import require_locked_upstream

    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["output_root"] = str(tmp_path)
    cfg["ablation"] = arm
    cfg = seed_config(cfg, 0)
    root = Path(cfg["grounding"]["predictions_path"]).parent.parent
    selected = root / "rerank/main/seed-0.pt"
    selected.parent.mkdir(parents=True)
    selected.write_bytes(b"incomplete")
    write_json(root / "pipeline-lock.json", {"artifacts": {str(selected): "0" * 64}})
    with pytest.raises(ValueError, match="complete main reference"):
        require_locked_upstream(cfg)


def test_swap_term_uses_listed_nonempty_pairs_and_only_exchanges_members(
    tmp_path, monkeypatch
):
    import rcr.whoweave.rerank.train as training
    from rcr.whoweave.reader.pairs import swap_columns, swap_memberships

    case = synthetic_case()
    ev, run = case.ev, case.run_data
    ev.image_ids = ["a", "b"]
    ev.condition_views.vectors[:, 1].neg_()
    ev.banks = {"train": [run]}
    cfg = seed_config(load_config("configs/whoweave.yaml"), 0)
    cfg["data"]["final_dir"] = str(tmp_path)
    settings = cfg["rerank"]["train"]
    settings.update(epochs=2, validation_epochs=[2], batch_size=2)
    row = dict(status="verified", case_type="DUAL", negative_change="x")
    pairs = [
        dict(row, pair_id="0", split="train", sample_id="q0", target_image_id="b"),
        dict(row, pair_id="1", split="val", sample_id="q1", target_image_id="a"),
    ]
    (tmp_path / "context_pairs.jsonl").write_text(
        "\n".join(map(json.dumps, pairs)) + '\n{"split":"test","payload":INVALID}\n'
    )
    columns, counts = swap_columns(cfg, run, ev.image_ids)
    assert columns.tolist() == [1, -1] and counts["used"] == 1
    empty = dict(run, reference_detection_rows=torch.tensor([[0, -1], [0, 1]]))
    columns, counts = swap_columns(cfg, empty, ev.image_ids)
    assert columns.tolist() == [-1, -1] and counts["empty_prediction"] == 1

    swapped = swap_memberships(run)
    assert swapped["reference_subject_indices"].tolist() == [[1, 0], [1, 0]]
    assert all(swapped[k] is run[k] for k in run if k != "reference_subject_indices")
    scores, other = torch.tensor([[1.0, 5.0]]), torch.tensor([[9.0, 3.0]])
    actual = training.swap_loss(scores, other, torch.tensor([1]), 0.5)
    torch.testing.assert_close(actual, torch.tensor(0.5 - 2.0).exp().log1p())

    seed_everything(0)
    stats = fit_normalization_moments(ev, [run], torch.arange(2), cfg)
    norm = {"moments": stats, "rng_after_probe": rng_state()}

    def fit(weight):
        settings["swap_weight"] = weight
        return fit_reranker(cfg, ev, 0, normalization=norm)

    active, _, history = fit(1.0)
    assert all(math.isfinite(r["swap_loss"]) for r in history)
    plain, _, history = fit(0.0)
    assert "swap_loss" not in history[0]
    assert tensor_digest(active.state_dict()) != tensor_digest(plain.state_dict())
    monkeypatch.setattr(training, "swap_loss", lambda *_: 1 / 0)
    again, _, _ = fit(0.0)
    assert tensor_digest(again.state_dict()) == tensor_digest(plain.state_dict())
