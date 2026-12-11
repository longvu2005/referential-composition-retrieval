import itertools

import pytest
import torch

from scripts.experiments.context_acrr.model import ACRR, assignment_readings
from scripts.experiments.context_acrr.text_cache import pointer_rows
from scripts.experiments.context_acrr.train import (
    image_crossover_objective,
    strict_crossover_loss,
)


@pytest.mark.parametrize("sizes,expected", [([2, 1], [2, 2]), ([2, 0], [3, 0])])
def test_exact_marginals_preserve_subject_sizes_and_nulls(sizes, expected):
    n = 4
    rng = torch.Generator().manual_seed(11)
    unary = torch.randn(1, 2, n, generator=rng)
    pair = torch.randn(1, 2, 3, n, n, generator=rng)
    valid = torch.ones(1, n, dtype=torch.bool)
    arity = torch.tensor([expected])

    def read(order):
        a = torch.zeros(1, 2, n)
        a[0, 0, list(order[: sizes[0]])] = 1
        a[0, 1, list(order[sizes[0] :])] = 1
        return assignment_readings(unary, pair, a, arity, valid)

    bound = tuple(range(sum(sizes)))
    readings = read(bound)
    role_mean = torch.stack(
        [read(p).bound for p in itertools.permutations(bound)]
    ).mean(0)
    unbound = torch.stack(
        [read(p).bound for p in itertools.permutations(range(n), sum(sizes))]
    ).mean(0)
    torch.testing.assert_close(readings.selected_mean, role_mean)
    torch.testing.assert_close(readings.unbound, unbound)
    torch.testing.assert_close(readings.selection + readings.role, readings.residual)
    if sizes[1] == 0:
        assert torch.equal(readings.role, torch.zeros_like(readings.role))


@pytest.mark.parametrize(
    "text_reader", ["pointer", "guided", "ownership", "direct", "shared"]
)
def test_role_reindexing_and_person_order_are_equivariant(text_reader):
    torch.manual_seed(47)
    model = ACRR(12, text_reader, "attention")
    text = torch.randn(2, 4, 768)
    mask = torch.ones(2, 4, dtype=torch.bool)
    pointer = torch.tensor([[[1, 0, 0, 0], [0, 0, 1, 0]]] * 2).bool()
    person, scene, coords = (
        torch.randn(2, 4, 768),
        torch.randn(2, 768),
        torch.rand(2, 4, 4),
    )
    assigned = torch.tensor([[[1, 1, 0, 0], [0, 0, 1, 0]]] * 2).bool()
    expected = torch.tensor([[2, 1], [2, 1]])
    orig = model(text, mask, pointer, person, scene, coords, assigned, expected, mask)
    swapped = model(
        text,
        mask,
        pointer.flip(1),
        person.flip(1),
        scene,
        coords.flip(1),
        assigned.flip((1, 2)),
        expected.flip(1),
        mask.flip(1),
    )
    for a, b in zip(orig, swapped, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    orig.residual.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_symmetric_edge_can_contribute_selection_with_no_role_effect():
    unary = torch.zeros(1, 2, 3)
    pair = torch.zeros(1, 2, 3, 3, 3)
    pair[0, 0, 1, 0, 1] = pair[0, 0, 1, 1, 0] = 4
    assigned = torch.tensor([[[1, 0, 0], [0, 1, 0]]]).bool()
    readings = assignment_readings(
        unary, pair, assigned, torch.ones(1, 2), torch.ones(1, 3, dtype=torch.bool)
    )
    assert readings.role.item() == 0
    assert readings.residual.item() > 0


def test_all_null_and_no_alternative_return_zero_residual():
    unary = torch.randn(2, 2, 4)
    pair = torch.randn(2, 2, 3, 4, 4)
    assigned = torch.tensor(
        [[[0, 0, 0, 0], [0, 0, 0, 0]], [[1, 0, 0, 0], [0, 0, 0, 0]]]
    ).bool()
    expected = torch.tensor([[2, 1], [1, 0]])
    valid = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]]).bool()
    assert torch.equal(
        assignment_readings(unary, pair, assigned, expected, valid).residual,
        torch.zeros(2),
    )


def test_pointer_reads_original_offsets_and_repeated_mentions():
    text = "Subject 2, alongside Subject 1, points to Subject 2."
    offsets = [(i, i + 1) for i in range(len(text))]
    owners = pointer_rows(text, offsets)
    assert owners[0] == owners[8] == owners[-4] == 2
    assert owners[21] == 1
    assert owners[-1] == 0


def test_strict_crossover_detects_a_failed_margin_at_fixed_contrast():
    balanced = torch.tensor([[[2.0, 1.5], [1.5, 2.0]]])
    biased = torch.tensor([[[2.0, 3.0], [0.0, 2.0]]])
    assert strict_crossover_loss(biased) > strict_crossover_loss(balanced)
    torch.testing.assert_close(
        strict_crossover_loss(biased), strict_crossover_loss(biased.flip((1, 2)))
    )


@pytest.mark.parametrize("strict", [False, True])
def test_image_crossover_respects_both_verified_label_orders(strict):
    scores = torch.tensor([[[1.4, -0.1], [0.2, 1.2]]])
    diagonal = image_crossover_objective(scores, torch.tensor([True]), strict=strict)
    flipped = image_crossover_objective(
        scores.flip(-1), torch.tensor([False]), strict=strict
    )
    wrong = image_crossover_objective(scores, torch.tensor([False]), strict=strict)
    torch.testing.assert_close(diagonal, flipped)
    assert diagonal < wrong


def test_relative_coordinate_edges_use_offsets_and_keep_direction():
    torch.manual_seed(9)
    model = ACRR(12, "pointer", "set", relative_coordinates=True)
    query, common = torch.randn(1, 2, 12), torch.randn(1, 12)
    tokens = (query, common, None, None)
    person, scene = torch.randn(1, 3, 768), torch.randn(1, 768)
    coords = torch.tensor(
        [[[0.1, 0.2, 0.3, 0.6], [0.3, 0.1, 0.6, 0.7], [0.6, 0.1, 0.8, 0.7]]]
    )
    unary, pair = model.kernels(tokens, person, scene, coords)
    shifted_unary, shifted_pair = model.kernels(tokens, person, scene, coords + 0.1)
    torch.testing.assert_close(unary, shifted_unary)
    torch.testing.assert_close(pair, shifted_pair)
    _, reversed_pair = model.kernels(tokens, person, scene, -coords)
    assert not torch.allclose(pair[..., 0, 1], reversed_pair[..., 0, 1])
