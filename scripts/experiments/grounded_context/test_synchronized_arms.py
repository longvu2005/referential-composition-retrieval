import torch
from synchronized_arms import base_with_grounding, score_arms


def test_fafa_recomputes_the_terms_that_depend_on_assignment():
    frozen = {
        "base": torch.ones(2, 1),
        "components": torch.zeros(2, 1, 6),
        "provenance": {"recipe": {"weights": [1, 2, 3, 4, 5, 6]}},
    }
    capture = {"routed": torch.tensor([1]), "source": {"frozen_sha256": "source"}}
    gpu = {
        "indices": torch.tensor([1]),
        "input_frozen_sha256": "source",
        "old": torch.zeros(1, 1, 5),
        "new": torch.ones(1, 1, 5),
    }
    updated, identity_only, drift = base_with_grounding(frozen, capture, gpu, "FAFA")
    torch.testing.assert_close(updated, torch.tensor([[1.0], [20.0]]))
    torch.testing.assert_close(identity_only, torch.tensor([[1.0], [13.0]]))
    assert drift == 0


def test_context_arms_share_a2_center_gate_and_support():
    table = {
        "fixed": {"base": torch.zeros(1, 3)},
        "A1": torch.tensor([[2.0, 0.0, -2.0]]),
        "state": {
            "support": torch.tensor([[True, True, False]]),
            "confidence": torch.tensor([[0.5, 0.5, 0.9]]),
            "h": {
                "unordered": torch.tensor([[1.0, 1.0, 0.0]]),
                "ordered": torch.tensor([[2.0, 0.0, 0.0]]),
                "residual": torch.tensor([[0.5, 0.0, 3.0]]),
            },
        },
    }
    result = score_arms(table, 0.5, 1.0, 1.0)
    torch.testing.assert_close(result["A0"], table["fixed"]["base"])
    torch.testing.assert_close(result["A3"], result["A2"])
    torch.testing.assert_close(
        result["A4"] - result["A2"], 0.5 * torch.tensor([[1.0, -1.0, 0.0]]).tanh()
    )
    expected = 0.5 * (torch.tensor(1.5).tanh() - torch.tensor(1.0).tanh())
    torch.testing.assert_close(
        result["A5"] - result["A4"], expected * torch.tensor([[1.0, 0.0, 0.0]])
    )
