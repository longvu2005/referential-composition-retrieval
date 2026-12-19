"""Component contracts for the validated-main replacements."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from test_whoweave_validated_main import position_case

from rcr.common.config import (
    load_config,
    override_config,
    scientific_config,
    validate_config,
)
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.ablation import ABLATION_REGISTRY, build_reranker
from rcr.whoweave.ablation.refit_views import RefitRouting
from rcr.whoweave.ablation.sentence_free_position import ConstantPositionReader
from rcr.whoweave.reader.pairs import swap_memberships
from rcr.whoweave.reader.views import CrossfitReader, ViewTable
from rcr.whoweave.rerank.metrics import listwise_loss
from rcr.whoweave.rerank.position import role_tokens
from rcr.whoweave.rerank.role_term import role_components
from rcr.whoweave.rerank.train import swap_loss


@pytest.mark.parametrize("arm", ABLATION_REGISTRY)
def test_registered_config_changes_only_arm(arm):
    main = load_config("configs/whoweave.yaml")
    variant = override_config(main, {"ablation": arm})
    validate_config(variant)
    expected = scientific_config(main)
    expected["ablation"] = arm
    assert scientific_config(variant) == expected
    schema = json.loads(Path("src/rcr/common/config_schema.json").read_text())
    assert list(ABLATION_REGISTRY) == schema["ablations"]


@pytest.mark.parametrize(
    "arm,removed,added",
    [
        ("without-role-term", set(), set()),
        ("joint-role-coefficient", set(), {"role_coefficient"}),
        ("swap-gradient-role-coefficient", set(), {"role_coefficient"}),
        ("non-antisymmetric-role-term", set(), set()),
        (
            "with-position-bias",
            set(),
            {
                "scene_interaction.position_bucket_factors",
                "scene_interaction.position_text_projection",
                "scene_interaction.position_bias",
            },
        ),
        ("without-swap-loss", set(), set()),
        (
            "without-position-reader",
            {
                "pair_output",
                "log_temperature",
                "absent_similarity",
                "pair_encoder.0.weight",
                "pair_encoder.0.bias",
                "pair_encoder.2.weight",
                "pair_encoder.2.bias",
            },
            set(),
        ),
        (
            "unary-position",
            {
                "pair_encoder.0.weight",
                "pair_encoder.0.bias",
                "pair_encoder.2.weight",
                "pair_encoder.2.bias",
            },
            {
                "unary_encoder.0.weight",
                "unary_encoder.0.bias",
                "unary_encoder.2.weight",
                "unary_encoder.2.bias",
            },
        ),
        ("sentence-free-position", set(), set()),
        ("refit-views", set(), set()),
        ("without-cross-fitting", set(), set()),
    ],
)
def test_component_parameter_contract(arm, removed, added):
    cfg = load_config("configs/whoweave.yaml")
    torch.manual_seed(7)
    main = build_reranker(cfg)
    torch.manual_seed(7)
    variant = build_reranker({**cfg, "ablation": arm})
    a, b = dict(main.named_parameters()), dict(variant.named_parameters())
    assert a.keys() - b.keys() == removed
    assert b.keys() - a.keys() == added
    for name in a.keys() & b.keys():
        assert torch.equal(a[name], b[name]), name
        assert b[name].requires_grad


def test_h18_beta_gradient_only_from_explicit_swap_loss():
    cfg, case = position_case()
    model = build_reranker({**cfg, "ablation": "swap-gradient-role-coefficient"})
    ev, run, stats, pick = case.ev, case.run_data, case.stats, torch.arange(2)
    before = tensor_digest(run)
    with torch.no_grad():
        model.role_coefficient.copy_(torch.tensor([1.2]))
        model.pair_output.fill_(0.2)
    model.train()
    score = model(ev, run, pick, stats)
    loss = listwise_loss(score, run["full_positive_mask"])
    loss.backward()
    assert model.role_coefficient.grad is None
    model.zero_grad(set_to_none=True)
    score = model(ev, run, pick, stats)
    swapped_run = swap_memberships(run)
    swapped = model(ev, swapped_run, pick, stats, swap=True)
    columns = torch.tensor([0, 1])
    penalty = swap_loss(score, swapped, columns, 0.0)
    (listwise_loss(score, run["full_positive_mask"]) + 0.1 * penalty).backward()
    other = model.role_components(ev, swapped_run, pick, model.role_sigma)
    gap = (score - swapped).detach()[pick, columns]
    expected = 0.1 * (torch.sigmoid(-gap) * other[pick, columns]).mean().reshape(1)
    assert expected.abs().sum() > 0
    torch.testing.assert_close(model.role_coefficient.grad, expected)
    assert tensor_digest(run) == before
    assert not hasattr(swapped_run["reference_subject_indices"], "role_swap")
    joint = build_reranker({**cfg, "ablation": "joint-role-coefficient"})
    joint.load_state_dict(model.state_dict())
    joint.train()
    listwise_loss(joint(ev, run, pick, stats), run["full_positive_mask"]).backward()
    assert joint.role_coefficient.grad.abs().sum() > 0
    model.eval()
    joint.eval()
    torch.testing.assert_close(model(ev, run, pick, stats), joint(ev, run, pick, stats))


def test_h16_is_own_contrast_and_retains_symmetric_component():
    cfg, case = position_case()
    model = build_reranker({**cfg, "ablation": "non-antisymmetric-role-term"})
    ev, run, pick = case.ev, case.run_data, torch.arange(2)
    ev.condition_views.vectors += ev.condition_sentences[:, None]
    run["reference_detection_rows"][:, 1] = -1
    sigma = torch.ones(2)
    own = model.role_components(ev, run, pick, sigma)
    other = model.role_components(ev, swap_memberships(run), pick, sigma)
    centered = role_components(ev, run, pick, sigma)
    torch.testing.assert_close((own - other) / 2, centered)
    assert (own + other).abs().sum() > 0
    single = dict(run, public_subject_counts=torch.ones(2, dtype=torch.long))
    assert torch.equal(model.role_components(ev, single, pick, sigma), own)
    assert role_components(ev, single, pick, sigma).count_nonzero() == 0


@pytest.mark.parametrize("in_sample", [False, True])
def test_refit_train_public_and_changed_text_routing(in_sample):
    def reader(value):
        return lambda samples, cached: cached[:, None].expand(-1, 2, -1) + value

    crossfit = CrossfitReader({f: reader(f) for f in range(5)}, {"train": 3})
    routed = RefitRouting(crossfit, reader(19), in_sample)
    samples = [{"sample_id": "train"}, {"sample_id": "val"}, {"sample_id": "test"}]
    cached = torch.zeros(3, 768)
    vectors = routed(samples, cached)
    assert vectors[:, 0, 0].tolist() == ([19, 19, 19] if in_sample else [3, 19, 19])
    changed = ViewTable(routed, samples, vectors).reencode(samples, cached + 2)
    torch.testing.assert_close(changed.vectors, vectors + 2)


def test_sentence_free_reader_reads_only_mention_order_and_has_ten_parameters():
    cfg, case = position_case()
    tokens = role_tokens(case.ev.condition_views, "cpu")
    model = ConstantPositionReader()
    with torch.no_grad():
        model.value.copy_(torch.arange(10).view(2, 5))
    original = model(tokens, torch.arange(2))
    poisoned = {"reverse": tokens["reverse"]}
    assert torch.equal(original, model(poisoned, torch.arange(2)))
    assert sum(p.numel() for p in model.parameters()) == 10
    assert torch.equal(original[0], original[1].flip(0))


def test_new_main_golden_generator_requires_recorded_torch(tmp_path):
    from golden_runtime import generate_validated_main

    if torch.__version__.split("+")[0] != "2.5.1":
        with pytest.raises(RuntimeError, match="torch 2.5.1"):
            generate_validated_main(tmp_path)
        assert not list(tmp_path.iterdir())


def test_new_main_golden_when_available():
    from golden_runtime import capture_validated_main, runtime_key

    path = Path(__file__).parent / "data/rerank_simplified_main.pt"
    if not path.exists():
        pytest.skip("new-main golden awaits torch 2.5.1 clean-machine generation")
    sidecar = json.loads(path.with_suffix(".runtime.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sidecar["golden_sha256"]
    actual = capture_validated_main()
    golden = torch.load(path, weights_only=True)
    assert actual.keys() == golden.keys()
    if runtime_key() == sidecar["runtime"]:
        for key in actual:
            assert torch.equal(actual[key], golden[key]), key
    else:
        for key in ("initial_scores", "pair_feature_mean", "pair_feature_std"):
            torch.testing.assert_close(actual[key], golden[key], rtol=1e-5, atol=1e-6)


def test_new_main_capture_exercises_fitted_position_swap_and_calibration():
    from golden_runtime import capture_validated_main

    values = capture_validated_main()
    assert all(torch.isfinite(v).all() for v in values.values())
    assert values["position_vectors"].abs().sum() > 0
    assert values["role_components"].abs().sum() > 0
    assert not torch.equal(values["initial_scores"], values["trained_scores"])
    assert not torch.equal(values["trained_scores"], values["combined_scores"])


def test_unary_geometry_replaces_relative_geometry_only():
    cfg, case = position_case()
    ev, run, pick = case.ev, case.run_data, torch.arange(2)
    ev.scene_tokens.unary = torch.randn(len(ev.people), 5)
    model = build_reranker({**cfg, "ablation": "unary-position"})
    with torch.no_grad():
        model.pair_output.fill_(0.3)
    original = model(ev, run, pick, case.stats)
    ev.people.add_(torch.randn_like(ev.people) * 20)
    assert torch.equal(original, model(ev, run, pick, case.stats))
    ev.scene_tokens.unary.mul_(3)
    changed = model(ev, run, pick, case.stats)
    assert not torch.allclose(original, changed)
    changed.sum().backward()
    assert model.unary_encoder[0].weight.grad.abs().sum() > 0
    assert not hasattr(model, "pair_encoder")


def test_swap_removal_changes_effective_weight_and_bias_has_one_registration():
    cfg = load_config("configs/whoweave.yaml")
    assert cfg["rerank"]["train"]["swap_weight"] == 0.1
    assert build_reranker({**cfg, "ablation": "without-swap-loss"}).swap_weight == 0
    assert "without-position-logits" not in ABLATION_REGISTRY
    with pytest.raises(ValueError, match="registered"):
        validate_config(override_config(cfg, {"ablation": "without-position-logits"}))
    with pytest.raises(ValueError, match="registered"):
        validate_config(override_config(cfg, {"ablation": "without-position-bias"}))


def test_bias_restoration_equals_text_only_main_when_adjustment_disabled():
    from unittest.mock import patch

    cfg, case = position_case()
    torch.manual_seed(21)
    main = build_reranker(cfg)
    torch.manual_seed(21)
    biased = build_reranker({**cfg, "ablation": "with-position-bias"})
    with torch.no_grad():
        main.fusion.output_layer.weight.fill_(0.2)
        main.pair_output.fill_(0.4)
    missing, unexpected = biased.load_state_dict(main.state_dict(), strict=False)
    assert not unexpected
    assert set(missing) == {
        "scene_interaction.position_bucket_factors",
        "scene_interaction.position_text_projection",
        "scene_interaction.position_bias",
    }
    pick = torch.arange(2)
    expected = main(case.ev, case.run_data, pick, case.stats)
    assert not torch.equal(biased(case.ev, case.run_data, pick, case.stats), expected)
    with patch.object(
        biased.scene_interaction,
        "selection",
        return_value=lambda logit, local, frow, own, part: logit,
    ):
        torch.testing.assert_close(
            biased(case.ev, case.run_data, pick, case.stats),
            expected,
            rtol=1e-6,
            atol=1e-6,
        )


@pytest.mark.parametrize("beta", [torch.tensor(1.0), torch.ones(2), torch.ones(1, 1)])
def test_role_artifact_rejects_non_scalar_vector_beta(monkeypatch, beta):
    from rcr.whoweave.rerank import role_term

    cfg, case = position_case()
    monkeypatch.setattr(
        role_term,
        "load_phase",
        lambda *args: {"values": {"beta": beta, "sigma": torch.ones(2)}},
    )
    with pytest.raises(ValueError, match="invalid fitted role"):
        role_term.attach_role_term(cfg, case.model, "cpu")


@pytest.mark.parametrize(
    "arm,phase",
    [
        ("without-cross-fitting", "role-reader-refit"),
        ("unary-position", "position-reader"),
    ],
)
def test_local_fitted_publication_has_independent_tracking(tmp_path, arm, phase):
    from rcr.common.protocol import seed_config
    from rcr.common.tracking import Tracker
    from rcr.whoweave.evidence.fitted import phase_path, publish_phase

    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["output_root"] = str(tmp_path)
    cfg = seed_config({**cfg, "ablation": arm}, 0)
    path = phase_path(cfg, phase)
    # Role refits already have an optimizer checkpoint, without a Tracker journal.
    checkpoint = path.parent / phase / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save({"epoch": 1}, checkpoint)
    publish_phase(cfg, phase, {"selected_epochs": 1}, [checkpoint])
    publish_phase(cfg, phase, {"selected_epochs": 1}, [checkpoint])
    # The following reranker owns a different stage/journal in its normal folder.
    with Tracker(cfg, cfg["rerank"]["output_dir"], "rerank"):
        pass
