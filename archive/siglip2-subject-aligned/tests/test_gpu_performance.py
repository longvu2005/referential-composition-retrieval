"""Identity numerics, transfer bounds and bounded prefetch."""

from collections import Counter
from threading import Event

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from rcr.proposed import losses
from rcr.proposed.identity import IdentityLayout, select_identity_observations
from rcr.proposed.matching import partial_identity_matching, unique_box_mask
from rcr.proposed.prefetch import OrderedPrefetch
from tools.profile_gpu import TransferAudit

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA is unavailable"
        ),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cosine", [0.19999, 0.20001])
def test_matching_threshold_uses_fp32_cosine_under_autocast(device, cosine):
    query = torch.tensor([[[1.0, 0.0]]], device=device)
    target = torch.tensor([[[cosine, (1 - cosine**2) ** 0.5]]], device=device)
    membership = torch.ones(1, 1, 1, device=device)
    subjects = torch.ones(1, 1, dtype=torch.bool, device=device)
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    with torch.autocast(device, dtype=dtype):
        matching = partial_identity_matching(query, target, membership, subjects)
    assert matching.indices.item() == (0 if cosine > 0.2 else -1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "labels", [[-1, -1, -1], [7, -1, -1], [2, -1, 2, 3, 3], [1, 2, -1]]
)
def test_identity_unknown_rows_match_filtered_loss_and_gradients_without_dynamic_shapes(
    device, labels
):
    torch.manual_seed(41)
    labels = torch.tensor(labels, device=device)
    features = (
        torch.randn(len(labels), 7, device=device)
        .masked_fill((labels < 0)[:, None], torch.nan)
        .requires_grad_()
    )
    original = features.detach().clone().requires_grad_()
    keep = labels >= 0
    valid = torch.nn.functional.normalize(original[keep].float(), dim=-1)
    ids = labels[keep]
    if len(valid) < 2:
        expected = valid.sum() * 0
    else:
        logits = valid @ valid.T / 0.2
        diagonal = torch.eye(len(valid), device=device, dtype=torch.bool)
        positive = (ids[:, None] == ids[None]) & ~diagonal
        probability = logits - logits.masked_fill(diagonal, -torch.inf).logsumexp(
            1, keepdim=True
        )
        counts = positive.sum(1)
        per_anchor = -probability.masked_fill(~positive, 0).sum(1) / counts.clamp_min(1)
        expected = per_anchor.masked_fill(counts == 0, 0).sum() / (
            counts > 0
        ).sum().clamp_min(1)
    with TransferAudit() as audit:
        actual = losses.identity_loss(features, labels, 0.2)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(features.grad, original.grad, rtol=3e-5, atol=3e-6)
    assert torch.isfinite(features.grad).all()
    assert (
        audit.counts["cuda_scalar_reads"]
        == audit.counts["cuda_dynamic_shapes"]
        == audit.counts["cuda_boolean_index"]
        == 0
    )


@pytest.mark.parametrize("device", DEVICES)
def test_hard_identity_layout_reads_only_hardness_and_preserves_reserved_slots(device):
    source = {
        "query_identity_labels": torch.tensor([[0, 1]]),
        "query_identity_mask": torch.ones(1, 2, dtype=torch.bool),
        "target_identity_labels": torch.tensor([[[0, 2], [1, 0]]]),
        "target_identity_mask": torch.ones(1, 2, 2, dtype=torch.bool),
        "identity_anchor_mask": torch.ones(1, 2, dtype=torch.bool),
        "supplemental_target_indices": torch.tensor([1, 2, 3]),
        "supplemental_target_labels": torch.tensor([2, 1, 0]),
        "extra_identity_positive_mask": torch.tensor([True, False, False, False]),
        "extra_identity_target_indices": torch.tensor([2, -1, 1, 3]),
        "extra_identity_labels": torch.tensor([0, 2, 2, 0]),
    }
    query = torch.eye(2, device=device)[None]
    targets = torch.tensor(
        [[[[1.0, 0], [0, 1]], [[0.9, 0.1], [0.1, 0.9]]]], device=device
    )
    settings = {"max_crops": 3, "hard_negative_fraction": 0.5}
    batch = {key: value.to(device) for key, value in source.items()}
    expected = select_identity_observations(query, targets, batch, settings)
    batch["identity_layout"] = IdentityLayout.from_batch(source)
    batch["identity_layout"].bind(batch)
    with TransferAudit() as audit:
        hard, extra = select_identity_observations(query, targets, batch, settings)
    torch.testing.assert_close(hard, expected[0].cpu())
    torch.testing.assert_close(extra, expected[1].cpu())
    assert hard.tolist() == [1] and extra.tolist() == [0, 1]
    assert audit.counts["cuda_to_cpu"] == (1 if device == "cuda" else 0)
    assert (
        audit.counts["cuda_scalar_reads"]
        == audit.counts["cuda_boolean_index"]
        == audit.counts["cuda_dynamic_shapes"]
        == 0
    )


def test_prefetch_bounds_future_work_and_joins_on_early_exit():
    produced, ready = [], Event()

    def prepare(index):
        produced.append(index)
        if index == 1:
            ready.set()
        return index

    with OrderedPrefetch(range(5), prepare, enabled=True) as queue:
        iterator = iter(queue)
        assert next(iterator) == 0
        assert ready.wait(5)
        assert produced == [0, 1]
        iterator.close()
    assert queue.pool is None
    assert produced == [0, 1]


def test_prefetch_propagates_worker_errors_and_closes():
    def prepare(index):
        if index == 1:
            raise ValueError("broken cache shard")
        return index

    with OrderedPrefetch(range(3), prepare, enabled=True) as queue:
        iterator = iter(queue)
        assert next(iterator) == 0
        with pytest.raises(ValueError, match="broken cache shard"):
            next(iterator)
    assert queue.pool is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "priority,mask,threshold,expected",
    [
        (None, [True, True, True], 0.8, [True, False, True]),
        ([1, 3, 2], [True, True, True], 0.8, [False, True, False]),
        (None, [False, True, True], 0.8, [False, True, False]),
        (None, [True, True, True], 1.0, [True, True, True]),
        (None, [False, False, False], 0.8, [False, False, False]),
    ],
)
def test_box_suppression_keeps_stable_greedy_semantics(
    device, priority, mask, threshold, expected
):
    # A overlaps B, B overlaps C, A does not overlap C at this threshold.
    boxes = torch.tensor(
        [[[0, 0, 1, 1], [0.1, 0, 1.1, 1], [0.2, 0, 1.2, 1]]], device=device
    )
    valid = torch.tensor([mask], device=device)
    boxes.masked_fill_(~valid[..., None], torch.nan)
    priority = None if priority is None else torch.tensor([priority], device=device)
    actual = unique_box_mask(boxes, valid, threshold=threshold, priority=priority)
    assert actual.cpu().tolist() == [expected]


def test_box_suppression_has_no_per_box_tensor_scalar_reads():
    class Counts(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.calls = Counter()

        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            self.calls[str(function)] += 1
            return function(*args, **(kwargs or {}))

    boxes = torch.rand(64, 8, 4)
    mask = torch.ones(64, 8, dtype=torch.bool)
    with Counts() as counts:
        unique_box_mask(boxes, mask, threshold=0.9)
    assert not counts.calls["aten.nonzero.default"]
    assert not counts.calls["aten._local_scalar_dense.default"]


def test_single_member_matches_solver_ties_and_threshold_in_mixed_batch(monkeypatch):
    from scipy import optimize

    calls = []
    solve = optimize.linear_sum_assignment

    def counted(cost, **kwargs):
        calls.append(cost.shape)
        return solve(cost, **kwargs)

    monkeypatch.setattr(optimize, "linear_sum_assignment", counted)
    query = torch.eye(2).expand(4, 2, 2)
    target = torch.tensor([[float("nan"), 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    member = torch.tensor([[[0.0, 0.4]], [[0.7, 0.4]], [[0.0, 0.4]], [[0.0, 0.0]]])
    valid = torch.tensor([[False, True, True, True]]).expand(4, 4).clone()
    valid[2, 1:3] = False  # Remaining real edge ties the null threshold.
    result = partial_identity_matching(
        query,
        target.expand(4, 4, 2),
        member,
        torch.ones(4, 1, dtype=torch.bool),
        valid,
        identity_threshold=0.0,
    )
    assert result.indices.tolist() == [[-1, 1], [3, 1], [-1, -1], [-1, -1]]
    assert len(calls) == 1


@pytest.mark.parametrize("device", DEVICES)
def test_matching_preserves_private_nulls_duplicates_and_masked_nan(device):
    query = torch.tensor([[[1.0, 0], [0, 1], [torch.nan, torch.nan]]], device=device)
    target = torch.tensor([[[1.0, 0], [torch.nan, torch.nan], [0, 1]]], device=device)
    membership = torch.tensor([[[0.9, 0, 0], [0, 0.8, 0]]], device=device)
    subjects = torch.ones(1, 2, device=device, dtype=torch.bool)
    boxes = torch.tensor([[[0.0, 0, 1, 1], [0, 0, 1, 1], [2, 0, 3, 1]]], device=device)
    matched = partial_identity_matching(
        query, target, membership, subjects, target_boxes=boxes
    )
    assert matched.indices.cpu().tolist() == [[0, 2, -1]]
    torch.testing.assert_close(matched.coverage, torch.ones(1, device=device))
    nulls = partial_identity_matching(
        query, target, membership, subjects, target_boxes=boxes, identity_threshold=1.0
    )
    assert nulls.indices.cpu().tolist() == [[-1, -1, -1]]
    assert nulls.coverage.cpu().tolist() == [0.0]


@pytest.mark.parametrize("device", DEVICES)
def test_single_person_suppression_has_no_cpu_readback(device):
    mask = torch.tensor([[True], [False]], device=device)
    boxes = torch.tensor([[[0.0, 0, 1, 1]], [[torch.nan, 0, 0, 0]]], device=device)
    with TransferAudit() as audit:
        actual = unique_box_mask(boxes, mask, threshold=0.9)
    torch.testing.assert_close(actual, mask)
    assert audit.counts["cuda_to_cpu"] == audit.counts["cuda_scalar_reads"] == 0
    with pytest.raises(ValueError, match="boxes must have shape"):
        unique_box_mask(boxes[..., :3], mask, threshold=0.9)
