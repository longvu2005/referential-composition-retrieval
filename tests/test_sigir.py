"""Mechanical, paired and evaluation-boundary checks for the paper matrix."""

import copy

import pytest
import torch
from test_whoweave_ablations import brute_unbound, synthetic_case

from rcr.common.config import load_config
from rcr.common.official import official_methods
from rcr.whoweave.ablation import build_reranker
from rcr.whoweave.ablation.unbound_pooling import segmented_unbound
from rcr.whoweave.rerank.evaluate import prefix_metrics, score_shortlist
from rcr.whoweave.rerank.train import fit_normalization_moments


@pytest.mark.parametrize("arm", ["independent-pooling", "unbound-pooling"])
def test_post_apsi_permutation(arm):
    torch.manual_seed(42)
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    cfg["ablation"] = arm
    model = build_reranker(cfg)
    with torch.no_grad():
        model.fusion.output_layer.weight.normal_()
    run = case.run_data
    scores = score_shortlist(case.ev, model, case.stats, run, 2)
    assert scores.std() > 0
    for b in (1, 2):
        moved = score_shortlist(
            case.ev, model, case.stats, run, b, reassignment_seed=11
        )
        torch.testing.assert_close(scores, moved, atol=1e-6, rtol=1e-5)
    if arm == "independent-pooling":
        a, b = model.person_encoder.values()
        assert (
            a[0].in_features,
            b[0].in_features,
            a[0].out_features,
            b[0].out_features,
            a[2].out_features,
            b[2].out_features,
        ) == (1, 2, 16, 16, 4, 4)
        x = torch.randn(5, 2, 3)
        index = torch.zeros(5, dtype=torch.long)
        mask = torch.tensor([[True, True]])

        def pooled(x):
            return model.pool_person_features(x, index, mask, index, 1, 1, {}, None)

        z = pooled(x)
        assert z.shape == (1, 1, 16)
        y = x.clone()
        y[..., 0] = y[[3, 4, 0, 1, 2], :, 0]
        torch.testing.assert_close(pooled(y), z)
        y[..., 1:] *= 0
        torch.testing.assert_close(pooled(y)[..., :8], z[..., :8])


@pytest.mark.parametrize("exact_tie", [False, True])
def test_vector_cartesian_ties_gradients(exact_tie):
    torch.manual_seed(3)
    cfg = load_config("configs/whoweave.yaml")
    encoder = build_reranker(cfg).person_encoder.double()
    if exact_tie:
        # Force exact zero activations independent of BLAS row tiling. A few
        # ulps on identical nonzero inputs can turn an amax tie into one winner.
        with torch.no_grad():
            for layer in (encoder[0], encoder[2]):
                layer.bias.zero_()
    other = copy.deepcopy(encoder)
    seg = torch.tensor([1, 1, 2, 3, 3, 3, 4, 4, 5])
    x = torch.randn(9, 2, 3, dtype=torch.double)
    if exact_tie:
        x[:2].zero_()
    x.requires_grad_()
    y = x.detach().clone().requires_grad_()
    mask = torch.tensor([[True, True], [True, False]])
    a = segmented_unbound(encoder, x, seg, mask, 2, 3, limit=9)
    b = brute_unbound(other, y, seg, mask, 2, 3)
    torch.testing.assert_close(a, b)
    (a.square() + a).sum().backward()
    (b.square() + b).sum().backward()
    if exact_tie:
        assert x.grad[0].abs().sum() > 0
        torch.testing.assert_close(x.grad[0], x.grad[1])
    torch.testing.assert_close(x.grad, y.grad)
    for i, j in zip(encoder.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(i.grad, j.grad)


def test_baseline_inputs_and_fitting():
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    cfg["ablation"] = "image-level-fusion"
    assert cfg["ablation"] in official_methods()
    run = case.run_data
    pick = torch.arange(2)
    with pytest.raises(ValueError, match="initial_z_id"):
        fit_normalization_moments(case.ev, [run], pick, cfg)
    run["initial_z_id"] = torch.tensor([[2.0, 3.0], [5.0, 4.0]])
    stats = fit_normalization_moments(case.ev, [run], pick, cfg)
    assert set(stats) == {"initial_z_id", "image_features"}
    model = build_reranker(cfg)
    net = model.fusion
    with torch.no_grad():
        net.output_layer.weight.fill_(0.1)
    inp = torch.cat((run["initial_z_id"][..., None], run["image_features"]), -1)
    d = (inp - inp.mean((0, 1))) / inp.std((0, 1)).clamp_min(1e-6)
    pred = model(
        None,
        {"initial_z_id": run["initial_z_id"], "image_features": run["image_features"]},
        pick,
        stats,
    )
    torch.testing.assert_close(pred, net.output_layer(net.hidden_layers(d))[..., 0])
    pred.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    with pytest.raises(PermissionError):
        fit_normalization_moments(case.ev, [{**run, "split": "val"}], pick, cfg)


def test_prefix_ranking_does_not_promote_tail():
    run = dict(
        candidate_image_indices=torch.tensor([[1, 2, 3]]),
        tail_image_indices=torch.tensor([[4]]),
        full_positive_mask=torch.tensor([[False, True, True]]),
        tail_full_positive_mask=torch.tensor([[False]]),
        num_full_positives=torch.tensor([2]),
        id_positive_mask=torch.tensor([[True, True, True]]),
        tail_id_positive_mask=torch.tensor([[False]]),
        gallery_image_indices=torch.arange(5),
        reference_image_indices=torch.tensor([0]),
        sample_ids=["q"],
    )
    scores = torch.tensor([[1.0, 2.0, 9.0]])
    assert prefix_metrics(run, scores, 2)["full_ap"][0] == pytest.approx(
        (1 + 2 / 3) / 2
    )
    assert prefix_metrics(run, scores, 3)["full_ap"][0] == 1.0
    assert prefix_metrics(run, torch.zeros_like(scores), 2)["full_ap"][
        0
    ] == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_queue_is_closed_and_ordered():
    from rcr.whoweave.grounding.paper import ARMS
    from tools.sigir import plan

    cfg = load_config("configs/whoweave.yaml")
    pairs = list(plan(cfg, "configs/whoweave.yaml", "configs/runtime/local.yaml"))
    steps = dict(pairs)
    assert len(steps) == len(pairs)
    assert list(steps)[-4:] == ["report-val", "lock", "test", "report-test"]
    assert sum("train-reranker" in command for command in steps.values()) == 3 * (
        len(official_methods()) - 1
    )
    assert not any(
        set(command)
        & {
            "train-coarse",
            "train-role-reader",
            "build-evidence",
            "fit-evidence",
            "build-features",
        }
        for command in steps.values()
    )
    expected = []
    for seed in (0, 7, 21):
        for method in official_methods()[1:]:
            expected.extend(
                [
                    f"fit-{method}-{seed}",
                    f"role-term-{method}-{seed}",
                    f"val-{method}-{seed}",
                ]
            )
        expected.extend(f"fit-{arm}-{seed}" for arm in ARMS)
        expected.extend([f"val-grounders-{seed}", f"interim-{seed}"])
    assert list(steps)[:-5] == expected
    for arm in ARMS:
        commands = [c for c in steps.values() if arm in c]
        assert len(commands) == 3 and all("train-grounding" in c for c in commands)
    for method in official_methods()[1:]:
        assert all(f"val-{method}-{seed}" in steps for seed in (0, 7, 21))
    assert not any("test" in command for _, command in pairs[:-2])


def test_weighted_grounding_and_failures():
    import numpy as np

    from tools.sigir_report import failures, weighted_interval

    r = weighted_interval(
        np.array([1.0, 0.0, 1.0]), np.array([2, 1, 0]), np.array(["a", "b", "b"])
    )
    assert r["delta_points"] == pytest.approx(200 / 3)
    assert r["ci95"] == [0.0, 100.0]
    q = dict(
        case_types=np.array(["DUAL"] * 4),
        candidate_recall=np.array([0.0, 0.1, 0.1, 0.1]),
        full_r1=np.array([0, 0, 0, 1]),
        id_r1=np.array([0, 0, 1, 1]),
    )
    assert failures(q)["all"] == dict(missed=1, wrong_ID=1, ID_only=1, success=1)
