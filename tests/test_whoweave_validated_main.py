"""Validated position branch, frozen role calibration and cross-fitted inference."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from reader_helpers import resources
from test_whoweave_ablations import synthetic_case

from rcr.common.config import load_config, override_config, validate_config
from rcr.common.runtime import rng_state
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.evidence.fitted import phase_config_digest
from rcr.whoweave.reader.model import RoleReader, SubjectConditionReader
from rcr.whoweave.reader.pairs import swap_memberships
from rcr.whoweave.reader.views import CrossfitReader, ViewTable
from rcr.whoweave.rerank.fit_position import fit_position
from rcr.whoweave.rerank.model import Eq8Reranker, IdentityBoundReranker
from rcr.whoweave.rerank.position import PositionReader, relative_geometry, role_tokens
from rcr.whoweave.rerank.role_term import (
    estimate_sigma,
    fit_beta,
    frozen_features,
    image_contrast,
    member_assignment,
    role_components,
)


def position_case():
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    rows = [
        dict(
            sample_id=f"q{i}",
            final_change=text,
            subjects=[{"subject_id": 1}, {"subject_id": 2}],
        )
        for i, text in enumerate(
            ("Subject 1 is left of Subject 2", "Subject 2 is tall and Subject 1 sits")
        )
    ]
    vectors = case.ev.condition_views.vectors.clone()
    vectors[:, 1].neg_()
    case.ev.condition_views = ViewTable(
        SimpleNamespace(resources=resources(cfg)), rows, vectors
    )
    g = torch.Generator().manual_seed(91)
    case.ev.scene_tokens.people = torch.cat(
        (
            torch.randn(10, 2, generator=g) * 50,
            torch.rand(10, 2, generator=g) * 40 + 10,
        ),
        1,
    )
    case.ev.people = case.ev.scene_tokens.people
    case.ev.condition_views.fitted_relation = torch.randn(2, 2, 5, generator=g)
    return cfg, case


def test_main_is_eq8_plus_pair_and_position_is_frozen():
    cfg, case = position_case()
    model = IdentityBoundReranker(cfg["rerank"]["model"])
    old = Eq8Reranker(cfg["rerank"]["model"])
    old.load_state_dict(
        {k: v for k, v in model.state_dict().items() if k in old.state_dict()}
    )
    pick = torch.arange(2)
    assert torch.equal(
        model(case.ev, case.run_data, pick, case.stats),
        old(case.ev, case.run_data, pick, case.stats),
    )
    with torch.no_grad():
        model.pair_output.fill_(0.5)
    x, local, member, owner = model.features(case.ev, case.run_data, pick)
    pair = model.pair_evidence(
        case.ev, case.run_data, pick, case.stats, x, local, member, owner
    )
    assert pair.abs().sum() > 0
    torch.testing.assert_close(
        model(case.ev, case.run_data, pick, case.stats),
        old(case.ev, case.run_data, pick, case.stats) + pair @ model.pair_output,
    )
    model(case.ev, case.run_data, pick, case.stats).sum().backward()
    assert model.pair_output.grad.abs().sum() > 0
    assert all(
        p.grad is not None and p.grad.isfinite().all()
        for p in model.pair_encoder.parameters()
    )
    assert not any(
        "geometry_projection" in name for name, _ in model.named_parameters()
    )


def test_position_training_matches_equations_complete_budget_and_replays():
    cfg, case = position_case()
    cfg["pipeline"]["seed"] = 0
    cfg["position_reader"]["batch_size"] = 1
    tokens = role_tokens(case.ev.condition_views, "cpu")
    rows = torch.arange(2)
    people = case.ev.scene_tokens.people[:4].view(2, 2, 4)
    d12, d21 = (
        relative_geometry(people[:, 0], people[:, 1]),
        relative_geometry(people[:, 1], people[:, 0]),
    )
    change = torch.stack((d12 - d21, d21 - d12), 1)
    args = (cfg, tokens, rows, change, rows[:1], rows[1:], 3)
    history, states = fit_position(*args)
    replay, other = fit_position(*args)
    assert history == replay and tensor_digest(states) == tensor_digest(other)
    assert len(states) == 3 and [h["epoch"] for h in history] == [1, 2, 3]
    reader = PositionReader().eval()
    reader.load_state_dict(states[-1])
    g = reader(tokens, rows[1:])
    correct = (g[:, 0] * d12[1:]).sum(-1) + (g[:, 1] * d21[1:]).sum(-1)
    wrong = (g[:, 0] * d21[1:]).sum(-1) + (g[:, 1] * d12[1:]).sum(-1)
    assert history[-1]["inner"]["loss"] == float(F.softplus(-(correct - wrong)).mean())


def test_changed_text_position_uses_full_fit_and_preserves_rng():
    cfg, case = position_case()
    ev = case.ev
    reader = PositionReader().eval()
    with torch.no_grad():
        reader.geometry_projection.weight.normal_(0, 0.02)
    ev.position_state = reader.state_dict()
    tokens = role_tokens(ev.condition_views, "cpu")
    expected = reader(tokens, torch.arange(2))
    del ev.condition_views.fitted_relation
    from rcr.whoweave.rerank.position import position_vectors

    before = tensor_digest(rng_state())
    actual = position_vectors(ev, tokens)
    assert tensor_digest(rng_state()) == before
    torch.testing.assert_close(actual, expected)


def test_f1_original_and_changed_text_use_own_fold_or_fold_mean():
    cfg = load_config("configs/whoweave.yaml")
    res = resources(cfg)
    rows = [
        dict(
            sample_id=s,
            final_change="Subject 1 sees Subject 2",
            subjects=[{"subject_id": 1}, {"subject_id": 2}],
        )
        for s in ("train", "val", "test")
    ]
    readers = {}
    for fold in range(5):
        raw = RoleReader(cfg, "cpu", res)
        with torch.no_grad():
            raw.R.weight.normal_(0, 0.02 * (fold + 1))
        readers[fold] = SubjectConditionReader(raw)
    dispatch = CrossfitReader(readers, {"train": 2})
    base = F.normalize(torch.randn(3, 768), dim=-1)
    table = ViewTable(dispatch, rows, dispatch(rows, base))
    for changed in (
        rows,
        [{**s, "final_change": "Subject 2 sees Subject 1"} for s in rows],
    ):
        value = table.reencode(changed, base).vectors
        assert torch.equal(value[:1], readers[2](changed[:1], base[:1]))
        expected = sum(r(changed[1:], base[1:]).float() for r in readers.values()) / 5
        assert torch.equal(value[1:], expected)


def test_role_term_matches_manual_assignment_and_is_weight_independent():
    _, case = position_case()
    ev, run = case.ev, case.run_data
    pick = torch.arange(2)
    sigma = torch.tensor([0.2, 0.3])
    before = role_components(ev, run, pick, sigma)
    x, local, member, owner = frozen_features(ev, run, pick)
    other, *_ = frozen_features(ev, swap_memberships(run), pick)
    own = image_contrast(x[..., 1:], local, member[owner], 4) / sigma
    oth = image_contrast(other[..., 1:], local, member[owner], 4) / sigma
    assignment = member_assignment(x[..., 0], local, member, owner, 4)
    expected = torch.zeros(4, 2)
    for image in range(4):
        rows = local == image
        assert (assignment[rows].sum(0) <= 1).all()
        assert (assignment[rows].sum(1) <= 1).all()
        expected[image] = (
            0.5
            * (assignment[rows, :, None] * (own - oth)[rows]).sum((0, 1))
            / member[image // 2].sum()
        )
    torch.testing.assert_close(before.flatten(0, 1), expected.mean(-1))
    from rcr.whoweave.rerank.evaluate import score_shortlist

    case.model.role_beta = torch.tensor([1.7])
    case.model.role_sigma = sigma
    score = case.model(ev, run, pick, case.stats)
    combined = score_shortlist(ev, case.model, case.stats, run, 2)
    torch.testing.assert_close(combined, score + 1.7 * expected.mean(-1).reshape(2, 2))
    torch.testing.assert_close(
        before, -role_components(ev, swap_memberships(run), pick, sigma)
    )
    for p in case.model.parameters():
        with torch.no_grad():
            p.normal_()
    assert torch.equal(before, role_components(ev, run, pick, sigma))
    one = dict(run, public_subject_counts=torch.tensor([1, 2]))
    assert not role_components(ev, one, pick, sigma)[0].any()
    std, n = estimate_sigma(ev, run, 2)
    dense = image_contrast(x[..., 1:], local, member[owner], 4)[member[owner]]
    assert n == len(dense)
    torch.testing.assert_close(std, dense.std(0))


def test_beta_is_offset_logistic_fit_and_scales_only_rescale_beta():
    dr = torch.tensor([1.0, -1.0, 0.5, -0.5, 1.5])
    m0 = torch.tensor([-0.2, 0.1, -0.5, 0.3, -0.2])
    beta = fit_beta(m0, dr)
    assert beta.shape == (1,)
    assert F.softplus(-(m0 + dr * beta)).mean() < F.softplus(-m0).mean()
    gradient = -(
        dr.double() * torch.sigmoid(-(m0.double() + dr.double() * beta.double()))
    ).mean()
    assert gradient.abs() < 1e-4
    scaled = fit_beta(m0, dr / 3)
    torch.testing.assert_close(dr * beta, (dr / 3) * scaled, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="verified TRAIN margins"):
        fit_beta(m0, dr[:, None].expand(-1, 2))


def test_phase_config_boundaries_defaults_and_schema():
    cfg = load_config("configs/whoweave.yaml")
    assert cfg["role_reader"]["targets"] == "single"
    assert cfg["rerank"]["train"]["swap_weight"] == 0.1
    assert cfg["position_reader"] == dict(
        epochs=40, batch_size=64, lr=0.003, weight_decay=0.0001, dropout=0.1
    )
    modified = override_config(cfg, {"role_term.max_iter": 201})
    assert phase_config_digest(cfg, "role-term") != phase_config_digest(
        modified, "role-term"
    )
    for phase in ("role-reader", "position-reader", "normalization"):
        assert phase_config_digest(cfg, phase) == phase_config_digest(modified, phase)
    bad = copy.deepcopy(cfg)
    bad["position_reader"]["epochs"] = 0
    with pytest.raises(ValueError):
        validate_config(bad)
    with pytest.raises(ValueError):
        validate_config(
            override_config(cfg, {"rerank.model.apsi.initial_position_decay": 1.0})
        )
    driver = Path("scripts/whoweave.bash").read_text()
    for seed in ("selected", "seed"):
        commands = [
            f'run {s} --seed "${seed}" ablation=null'
            for s in (
                "train-role-reader",
                "train-position-reader",
                "train-reranker",
                "train-role-term",
            )
        ]
        assert [driver.index(c) for c in commands] == sorted(
            driver.index(c) for c in commands
        )
