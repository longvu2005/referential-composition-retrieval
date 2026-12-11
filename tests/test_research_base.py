import pytest
import torch

from scripts.experiments.research_base.single import (
    NativeReadings,
    person_readings,
    single_delta,
    target_membership,
)

RECIPE = {
    "lambda": 2.88,
    "tau": 3.817,
    "body_weight": 29.498,
    "scene_weight": 6.674,
    "fallback": {"stat": "mean", "a": 0.7249, "b": 29.8401, "rho": 1.25},
}


def test_shared_assignment_handles_multimember_unequal_subjects_and_null():
    membership = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 0]])
    matched = torch.tensor([[2, 0, 3, -1], [1, -1, 0, -1]])
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
    allocation = target_membership(membership, matched, valid)
    assert allocation.sum(-1).tolist() == [[2, 1], [1, 1]]
    assert allocation[0].tolist() == [
        [True, False, True, False],
        [False, False, False, True],
    ]
    with pytest.raises(ValueError, match="reuses"):
        target_membership(
            membership, torch.tensor([[2, 2, 3, -1], [1, -1, 0, -1]]), valid
        )
    with pytest.raises(ValueError, match="padding"):
        target_membership(
            membership, torch.tensor([[2, 0, 3, -1], [2, -1, 0, -1]]), valid
        )


def test_bound_compares_exact_members_and_is_permutation_consistent():
    membership = torch.tensor([[1, 1]])
    matched = torch.tensor([[0, 2], [1, -1]])
    valid = torch.ones((2, 4), dtype=torch.bool)
    cosine = torch.tensor([[0.2, 0.99, 0.4, 0.5], [0.9, 0.3, 0.7, 0.1]])
    scene = torch.tensor([0.3, 0.2])
    first = person_readings(
        cosine, valid, target_membership(membership, matched, valid)[:, 0], scene
    )
    torch.testing.assert_close(first.bound, torch.tensor([0.3, 0.3]))
    torch.testing.assert_close(
        first.unbound, torch.tensor([(0.3 + 0.99 + 0.5) / 3, 0.5])
    )
    permute = torch.tensor([2, 0, 3, 1])
    inverse = torch.argsort(permute)
    relink = torch.where(matched >= 0, inverse[matched.clamp_min(0)], matched)
    new = target_membership(membership.flip(1), relink.flip(1), valid[:, permute])
    second = person_readings(cosine[:, permute], valid[:, permute], new[:, 0], scene)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b)


def test_unmatched_fallback_uses_mean_and_leaves_unsupported_queries_inactive():
    body = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    support = torch.tensor([[True, False, False], [False, False, False]])
    mean_body = torch.tensor([[0.4, 0.3, 0.0], [0.0, 0.3, 0.2]])
    scene = torch.tensor([[0.4, 0.7, 0.8], [0.4, 0.5, 0.6]])
    reads = NativeReadings(body, body * 0.5, mean_body, scene, support)
    with_fallback = single_delta(reads, RECIPE)
    off = single_delta(reads, RECIPE, fallback=False)
    assert with_fallback[0, 0] == off[0, 0]
    assert off[0, 1] == off[0, 2] == 0
    h = 0.7249 + 29.8401 * mean_body[0, 1:]
    center = RECIPE["body_weight"] * 0.25 + RECIPE["scene_weight"] * 0.4
    torch.testing.assert_close(
        with_fallback[0, 1:], 2.88 * 1.25 * ((h - center) / 3.817).tanh()
    )
    assert not with_fallback[1].any()
