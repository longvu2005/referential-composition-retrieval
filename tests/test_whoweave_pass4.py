"""B/C controls on synthetic public tensors; no RCR fitting or TEST inputs."""

import copy
import itertools
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rcr.common.config import load_config
from rcr.common.protocol import seed_config
from rcr.common.runtime import rng_state, seed_everything
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.ablation import ABLATION_REGISTRY, build_reranker, normalization_probe
from rcr.whoweave.ablation.subject_balanced_pooling import subject_balanced_pool
from rcr.whoweave.ablation.unbound_pooling import unbound_pool
from rcr.whoweave.evidence.condition_views import (
    encode_condition_vectors,
    fixed_ownership_visibility,
    initial_ownership_weights,
    ownership_visibility,
)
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
    nonempty = subject_balanced_pool(
        pool, e, local, member, slots, torch.tensor([len(sizes)]), 1, 1, nonempty=True
    )
    torch.testing.assert_close(
        nonempty, actual * len(sizes) / max(1, sum(n > 0 for n in sizes))
    )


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


class Tower(nn.Module):
    def forward(self, ids, visibility=None):
        visible = torch.ones_like(ids).float() if visibility is None else visibility
        v = torch.sin(ids[..., None].float() / (torch.arange(8) + 1))
        return torch.nn.functional.normalize((v * visible[..., None]).sum(1), dim=-1)


def token_fixture():
    ids = torch.arange(9)[None]
    mention = torch.zeros(1, 2, 9, dtype=torch.bool)
    mention[0, 0, 1:3] = True
    mention[0, 1, 6:8] = True
    content = torch.ones(1, 9, dtype=torch.bool)
    content[:, -1] = False
    return ids, mention, content


def test_ownership_fixed_ties_mentions_special_and_frozen_init_gradient():
    cfg = load_config("configs/whoweave.yaml")
    ids, mention, content = token_fixture()
    vis = fixed_ownership_visibility(mention, content)
    assert torch.equal(vis[0, 0], torch.tensor([1, 1, 1, 1, 1, 0, 0, 0, 1.0]))
    assert torch.equal(vis[0, 1], torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1.0]))
    init = initial_ownership_weights(cfg)
    expected = torch.zeros(9)
    expected[-1] = cfg["evidence"]["ownership_fit"]["initial_visibility_bias"]
    assert torch.equal(init, expected)
    tower = Tower().eval().requires_grad_(False)
    learned = init.clone().requires_grad_()
    vectors = encode_condition_vectors(tower, ids, mention, content, learned)
    vectors[:, 0, 0].sum().backward()
    assert learned.grad.isfinite().all() and learned.grad.abs().sum() > 0
    assert all(p.grad is None for p in tower.parameters())
    fixed = encode_condition_vectors(tower, ids, mention, content, init, mode="fixed")
    assert not torch.equal(fixed[:, 0], fixed[:, 1])
    assert not torch.equal(vectors[:, 0], vectors[:, 1])
    frozen = encode_condition_vectors(
        tower, ids, mention, content, init, mode="frozen-init"
    )
    assert torch.equal(vectors.detach(), frozen)
    assert torch.equal(
        ownership_visibility(mention, content, init),
        ownership_visibility(mention, content, learned.detach()),
    )
    # One Subject, missing role/truncation: every control uses exactly the sentence.
    mention[:, 1] = False
    for mode in ("fixed", "frozen-init", "learned"):
        v = encode_condition_vectors(tower, ids, mention, content, init, mode=mode)
        assert torch.equal(v[:, 0], v[:, 2]) and torch.equal(v[:, 1], v[:, 2])


def synthetic_case():
    from test_whoweave_consistency import RerankingTest

    case = RerankingTest()
    case.setUp()
    run = case.run_data
    run["within_candidate_position"] = torch.tensor([0, 1] * 4)
    run["flat_detection_counts"] = torch.full((4,), 2)
    case.ev.image_vectors = torch.nn.functional.normalize(torch.randn(2, 768), dim=-1)
    case.ev.scene_tokens.affinity = torch.zeros(10, case.ev.scene_tokens.token_count)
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
    # Same public inputs; view controls supply their own frozen table before moments.
    if arm in (
        "fixed-token-ownership",
        "frozen-init-ownership",
        "frozen-init-ownership-end-to-end",
        "sentence-condition",
    ):
        ids, mention, content = token_fixture()
        weights = initial_ownership_weights(cfg)
        if arm == "sentence-condition":
            ev.condition_views = (
                ev.condition_views[:, 2:3].expand(-1, 3, -1).contiguous()
            )
        else:
            mode = "fixed" if arm == "fixed-token-ownership" else "frozen-init"
            v = encode_condition_vectors(
                Tower(), ids, mention, content, weights, mode=mode
            )
            ev.condition_views = v.repeat(
                2, 1, 96
            )  # 8 -> 768; deterministic public tensor fixture
    ev.banks = {"train": [run]}
    upstream = tensor_digest(run)
    seed_everything(seed)
    normalization_probe(cfg)
    main_rng = torch.get_rng_state().clone()
    main_state = torch.get_rng_state().clone()
    main = build_reranker(cfg)
    final_rng = torch.get_rng_state().clone()
    cfg["ablation"] = arm
    seed_everything(seed)
    stats = fit_normalization_moments(ev, [run], torch.arange(2), cfg)
    assert torch.equal(torch.get_rng_state(), main_rng)
    torch.set_rng_state(main_state)
    variant = build_reranker(cfg)
    assert torch.equal(torch.get_rng_state(), final_rng)
    for name, p in variant.named_parameters():
        shared = dict(main.named_parameters()).get(name)
        if shared is None:
            continue
        actual = p if p.shape == shared.shape else p[:, : shared.shape[1]]
        assert torch.equal(actual, shared), (arm, name)
    # Production fitter owns an isolated sampler; record every query batch.
    normalization = {"moments": stats, "rng_after_probe": rng_state()}
    torch.set_rng_state(main_rng)
    normalization["rng_after_probe"] = rng_state()
    seen = []

    def capture(module, args):
        seen.append(args[2].tolist())

    from unittest.mock import patch

    import rcr.whoweave.rerank.train as training

    models = []

    def make(config):
        model = build_reranker(config)
        model.register_forward_pre_hook(capture)
        models.append(model)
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


def test_global_fixed_gate_scope_gradient_and_missing_scene():
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    reports = []
    for arm in ("global-crop-share", "fixed-crop-share"):
        cfg["ablation"] = arm
        model = build_reranker(cfg)
        model.residual_fusion.output_layer.weight.data.fill_(0.2)
        out = model(case.ev, case.run_data, torch.arange(2), case.stats)
        out.sum().backward()
        gate = model.scene_interaction.crop_gate_bias
        if arm == "global-crop-share":
            assert gate.grad is not None and gate.grad.abs() > 0
        else:
            assert gate.grad is None and not gate.requires_grad
        report = gate_probe(case.ev, model, case.stats, case.run_data, 1)
        reports.append(report)
        assert (
            max(report["crop_share_quantiles"]) - min(report["crop_share_quantiles"])
            == 0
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
    assert reports[0]["crop_share_quantiles"] == reports[1]["crop_share_quantiles"]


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
    swapped = copy.copy(ev)
    swapped.condition_views = ev.condition_views[:, [1, 0, 2]]
    torch.testing.assert_close(
        score_shortlist(ev, model, stats, run, 2),
        score_shortlist(swapped, model, stats, changed, 2),
    )
    cfg = load_config("configs/whoweave.yaml")
    cfg["ablation"] = "sentence-condition"
    sentence = build_reranker(cfg)
    sentence.residual_fusion.output_layer.weight.data.fill_(0.1)
    ev.condition_views = ev.condition_views[:, 2:3].expand(-1, 3, -1)
    torch.testing.assert_close(
        score_shortlist(ev, sentence, stats, run, 2),
        score_shortlist(ev, sentence, stats, run, 2, diagnostic="view-swap"),
    )
    assert model.diagnostic is None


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


def test_grounding_and_ownership_artifact_scopes(tmp_path):
    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"].update(output_root=str(tmp_path), seed=0)
    main = seed_config(cfg, 0)
    from rcr.whoweave.fitted import phase_path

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
    for arm in (
        "fixed-token-ownership",
        "frozen-init-ownership",
        "frozen-init-ownership-end-to-end",
    ):
        cfg["ablation"] = arm
        bound = seed_config(cfg, 0)
        assert (
            bound["evidence"]["condition_views_path"]
            != main["evidence"]["condition_views_path"]
        )
        assert (
            bound["evidence"]["candidate_bank_dir"]
            == main["evidence"]["candidate_bank_dir"]
        )
        refit = arm.endswith("end-to-end")
        assert (
            phase_path(bound, "scene-basis") != phase_path(main, "scene-basis")
        ) == refit
        assert (
            phase_path(bound, "ownership") != phase_path(main, "ownership")
        ) == refit
        assert (
            bound["evidence"]["scene_tokens_path"]
            != main["evidence"]["scene_tokens_path"]
        ) == refit


def test_probe_populations_collision_ties_and_album_macro():
    case = synthetic_case()
    run = case.run_data
    ev = case.ev
    population = pooling_population(run, ev.condition_views)
    assert population["swap_eligible"].all()
    run["reference_detection_rows"][0, 1] = -1
    run["reference_subject_indices"][0, 1] = -1
    population = pooling_population(run, ev.condition_views)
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
    from rcr.whoweave.grounding.oracle import oracle_membership_probe, oracle_ownership

    for split in ("train", "test"):
        with pytest.raises(PermissionError, match="VAL diagnostic"):
            oracle_membership_probe(None, None, None, None, split=split)
        with pytest.raises(PermissionError, match="VAL diagnostic"):
            oracle_ownership(None, None, None, None, split=split)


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


def test_ownership_preparation_refits_own_basis_without_learned_reads(
    tmp_path, monkeypatch
):
    from rcr.whoweave.ablation import prepare
    from rcr.whoweave.evidence import scene_tokens
    from rcr.whoweave.fitted import phase_path

    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["output_root"] = str(tmp_path)
    cfg["ablation"] = "frozen-init-ownership-end-to-end"
    cfg = seed_config(cfg, 0)
    calls = []
    monkeypatch.setattr(
        prepare,
        "publish_phase",
        lambda config, phase, values, inputs, **kw: calls.append(
            ("declare", phase, str(phase_path(config, phase)), inputs)
        ),
    )
    monkeypatch.setattr(
        prepare,
        "build_frozen_evidence",
        lambda config, **kw: calls.append(("build", kw["split"], kw["part"])),
    )
    monkeypatch.setattr(
        scene_tokens,
        "fit_scene_projection",
        lambda config: calls.append(
            ("fit-own-basis", str(phase_path(config, "scene-basis")))
        ),
    )
    prepare.prepare_ablation(cfg)
    assert calls[0][0:2] == ("declare", "ownership")
    assert cfg["ablation"] in calls[0][2] and all(
        p.name != "ownership.pt" for p in calls[0][3]
    )
    assert calls[1] == ("build", "train", "condition-views")
    assert calls[2][0] == "fit-own-basis" and cfg["ablation"] in calls[2][1]
    assert calls[-1] == ("build", "val", "condition-views")


def test_preregistration_and_priority_match_registries():
    import yaml

    from rcr.whoweave.ablation import PRIORITY_ABLATIONS

    plan = yaml.safe_load(Path("docs/whoweave_preregistration.yaml").read_text())
    assert list(plan["reranker"]) == list(ABLATION_REGISTRY)
    assert list(plan["grounding"]) == list(GROUNDING_ABLATIONS)
    assert tuple(plan["priority"]) == PRIORITY_ABLATIONS
    assert plan["equivalence_margin"] is None and plan["status"] == "no-real-val-runs"


def test_position_free_selection_and_crop_only_never_reads_patches():
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    cfg["ablation"] = "without-position-logits"
    model = build_reranker(cfg)
    model.residual_fusion.output_layer.weight.data.fill_(0.1)
    a = model(case.ev, case.run_data, torch.arange(2), case.stats)
    case.ev.scene_tokens.position_buckets = 32 - case.ev.scene_tokens.position_buckets
    b = model(case.ev, case.run_data, torch.arange(2), case.stats)
    assert torch.equal(a, b)
    cfg["ablation"] = "without-apsi"
    crop = build_reranker(cfg)
    crop.residual_fusion.output_layer.weight.data.fill_(0.1)
    del case.ev.scene_tokens
    assert crop(case.ev, case.run_data, torch.arange(2), case.stats).isfinite().all()


@pytest.mark.parametrize(
    "stage,name",
    [("ablation", "priority"), ("ablation", "all"), ("grounding-ablation", "all")],
)
def test_driver_scopes_and_preparation_before_training(
    tmp_path, monkeypatch, stage, name
):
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
        ["bash", "scripts/whoweave.bash", stage, name],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert not any("test" in row or "predict-grounding" in row for row in calls)
    if stage == "ablation":
        from rcr.whoweave.ablation import PRIORITY_ABLATIONS

        names = PRIORITY_ABLATIONS if name == "priority" else tuple(ABLATION_REGISTRY)
        for arm in names:
            selected = [row for row in calls if f"ablation={arm}" in row]
            assert [row[1] for row in selected] == [
                "prepare-ablation",
                "train-reranker",
            ] * 3 + ["evaluate-reranker"]
    else:
        for arm in GROUNDING_ABLATIONS:
            selected = [row for row in calls if arm in row]
            expected = (
                [
                    "train-grounding",
                    "train-coarse",
                    "fit-evidence",
                    "build-evidence",
                    "train-reranker",
                ]
                * 3
                + ["evaluate-reranker"]
                if arm == "without-person-context"
                else ["train-grounding"] * 3
            )
            assert [row[1] for row in selected] == expected


def test_unbound_full_model_condition_row_permutation_at_nonzero_residual():
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    torch.manual_seed(31)
    main = build_reranker(cfg)
    cfg["ablation"] = "unbound-pooling"
    torch.manual_seed(31)
    unbound = build_reranker(cfg)
    with torch.no_grad():
        main.residual_fusion.output_layer.weight.normal_(0, 0.5)
        unbound.residual_fusion.output_layer.weight.copy_(
            main.residual_fusion.output_layer.weight
        )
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
    "defect", ["weights", "procedure", "updates", "learned-input", "fake-training"]
)
def test_frozen_init_budget_contract_is_strict(tmp_path, monkeypatch, defect):
    from rcr.common import official
    from rcr.common.io import sha256_file
    from rcr.whoweave import fitted

    cfg = load_config("configs/whoweave.yaml")
    cfg["ablation"] = "frozen-init-ownership-end-to-end"
    cfg["pipeline"]["output_root"] = str(tmp_path)
    cfg = seed_config(cfg, 0)
    pretrained = fitted.phase_path(cfg, "pretrained")
    pretrained.parent.mkdir(parents=True)
    pretrained.write_bytes(b"pinned-test-pretrained")
    record = {
        "values": {"weights": initial_ownership_weights(cfg)},
        "details": {"procedure": "frozen-initialization", "updates": 0},
        "inputs": {str(pretrained): sha256_file(pretrained)},
    }
    if defect == "weights":
        record["values"]["weights"][0] = 1
    elif defect == "procedure":
        record["details"]["procedure"] = "learned"
    elif defect == "updates":
        record["details"]["updates"] = 150
    elif defect == "learned-input":
        record["inputs"]["main/ownership.pt"] = "0" * 64
    else:
        record["values"]["loss"] = [0] * 150
    monkeypatch.setattr(fitted, "load_phase", lambda *args: record)
    with pytest.raises(ValueError, match="registered initialization"):
        official.verify_training_completion(cfg)


@pytest.mark.parametrize(
    "arm",
    [
        "fixed-token-ownership",
        "frozen-init-ownership",
        "frozen-init-ownership-end-to-end",
    ],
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
