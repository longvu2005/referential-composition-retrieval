"""CUDA execution of the D + A4 scorer matches the CPU contract."""

import pytest
import torch

from rcr.proposed.identity import crop_representation, identity_similarity
from rcr.proposed.ranking import IdentityTable, assign_targets

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


def test_cuda_identity_similarity_and_assignment_match_cpu():
    generator = torch.Generator().manual_seed(3)
    body = torch.randn(9, 768, generator=generator)
    head = torch.randn(9, 768, generator=generator)
    valid = torch.ones(9, dtype=torch.bool)
    weights = (
        torch.randn(256, 768, generator=generator),
        torch.randn(256, 768, generator=generator),
    )
    tables = {}
    for device in ("cpu", "cuda"):
        values = crop_representation(
            body.to(device), head.to(device), valid.to(device), weights
        )
        tables[device] = IdentityTable(
            values,
            torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3]),
            torch.tensor([0, 2, 5, 7]),
            torch.tensor([2, 3, 2, 2]),
        )
    membership = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    results = {}
    for device, table in tables.items():
        sim, mask = table.similarity(table.values[:2], torch.tensor([1, 2, 3]))
        results[device] = (sim.cpu(), assign_targets(sim, mask, membership, -1.0))
    torch.testing.assert_close(
        results["cpu"][0], results["cuda"][0], atol=1e-5, rtol=1e-5
    )
    assert torch.equal(results["cpu"][1][0], results["cuda"][1][0])
    reference = tables["cuda"].values[:2]
    assert identity_similarity(
        "qd,td->qt", reference, reference, body_head=True
    ).is_cuda
