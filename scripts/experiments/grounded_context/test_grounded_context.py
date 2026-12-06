from types import SimpleNamespace

import torch
from conditions import condition
from context_inputs import condition_record
from reasoner import LearnedReasoner, PairVisual, features, fixed_scores
from selector_model import joint_decode, selector_description
from spatial_anchors import anchor_scores, anchors


def claim(text, ids=(1, 2)):
    return condition(
        {
            "subjects": [{"subject_id": sid} for sid in ids],
            "final_change": text,
        }
    )


def test_joint_grounding_remains_distinct_and_allows_a_shared_null():
    logits = torch.tensor([[[4.0, 2.0, 0.0], [5.0, 1.0, -1.0]]])
    null = torch.tensor(0.0)
    valid = torch.tensor([[True, True, True]])
    active = torch.tensor([[True, True]])
    choices, confidence, tie = joint_decode(logits, null, valid, active)
    assert choices.tolist() == [[1, 0]]
    assert 0 < confidence.item() <= 1
    assert not tie.item()
    missing, _, _ = joint_decode(logits, null, torch.zeros_like(valid), active)
    assert missing.tolist() == [[-1, -1]]


def test_selector_does_not_apply_another_persons_location():
    _, own = selector_description("the man on the left wearing a shirt")
    _, someone_else = selector_description(
        "the woman standing beside the man in a red shirt on the left"
    )
    assert own == (-1, 0)
    assert someone_else == (0, 0)


def test_horizontal_relation_renaming_and_binding_ablation():
    a = claim("Subject 1 is standing to the left of Subject 2")
    b = claim("Subject 9 is standing to the left of Subject 7", ids=(9, 7))
    inverse = claim("Subject 2 is standing to the left of Subject 1")
    assert a == b
    assert a.flipped() == inverse
    assert claim("Subject 1 is not standing to the left of Subject 2") is None
    body = torch.zeros(1, 2, 16)
    geometry = torch.zeros(1, 2, 9)
    geometry[0, :, 6] = torch.tensor([0.3, 0.7])
    view = PairVisual(
        body,
        body.clone(),
        torch.zeros(1, 16),
        geometry,
        torch.tensor([[[1, 2], [2, 1]]]),
    )
    a, b = (condition_record(entry, {"": 0}) for entry in (a, inverse))
    language = torch.zeros(1, 16)
    h = fixed_scores(features(language, a, view), "spatial")
    other = fixed_scores(features(language, b, view), "spatial")
    assert h.item() > 0.99
    torch.testing.assert_close(other, -h)
    torch.testing.assert_close(
        fixed_scores(features(language, a, view.flipped()), "spatial"), other
    )
    assert LearnedReasoner()(features(language, a, view.blank())).item() == 0


def test_external_anchor_reuses_same_person_and_excludes_matched_slots():
    condition_text = (
        "Subject 1 is standing to the left of a man wearing a red tie, "
        "while Subject 2 is standing to the right of the same man"
    )
    spec = anchors(
        {
            "subjects": [{"subject_id": 1}, {"subject_id": 2}],
            "final_change": condition_text,
        }
    )
    assert len(spec) == 1
    assert spec[0]["text"] == "a man wearing a red tie"
    assert spec[0]["constraints"] == [(0, -1), (1, 1)]
    spec[0]["text"] = 0
    positions = torch.zeros(3, 9)
    positions[:, 6] = torch.tensor([0.2, 0.8, 0.5])
    visuals = SimpleNamespace(
        offsets=torch.tensor([0, 3]),
        geometry=positions,
        body=torch.ones(3, 1),
        head=torch.ones(3, 1),
    )
    recipe = {
        "head_weight": 0.15,
        "unknown_cosine": 0.10,
        "cosine_temperature": 0.035,
        "position_softness": 0.035,
    }
    for order, direction in (([0, 1], 1), ([1, 0], -1)):
        score = anchor_scores(
            visuals,
            torch.tensor([0]),
            torch.tensor([order]),
            spec,
            torch.ones(1, 1),
            recipe,
        )
        assert direction * score.item() > 0.99
    visuals.offsets = torch.tensor([0, 2])
    score = anchor_scores(
        visuals,
        torch.tensor([0]),
        torch.tensor([[0, 1]]),
        spec,
        torch.ones(1, 1),
        recipe,
    )
    assert score.item() == 0
