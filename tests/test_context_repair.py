from types import SimpleNamespace

import torch
from PIL import Image

from scripts.experiments.context_reasoner.scorer import FEATURES
from scripts.experiments.context_repair.binding import directional_visual, score_arms
from scripts.experiments.context_repair.conjunction import (
    compress_spatial,
    witness_correction,
)
from scripts.experiments.context_repair.depth import relative_depth
from scripts.experiments.context_repair.detail import frames
from scripts.experiments.context_repair.pose_pairs import subject_poses
from scripts.experiments.context_repair.pose_reader import veto
from scripts.experiments.context_repair.region_readout import anonymized_caption
from scripts.experiments.context_repair.witnesses import Gallery, attributes, witnesses


def public(change, slots=(1, 2)):
    return {"final_change": change, "subjects": [{"subject_id": i} for i in slots]}


def test_research_readers_use_referents_and_reject_ambiguous_posture():
    row = public("Subject 1 is seated and Subject 2 is standing up")
    renamed = public("Subject 9 is seated and Subject 5 is standing up", (9, 5))
    swapped = public("Subject 2 is seated and Subject 1 is standing up")
    assert subject_poses(row) == subject_poses(renamed) == {0: "seated"}
    assert subject_poses(swapped) == {1: "seated"}
    assert not subject_poses(public("Subject 1 is not sitting and Subject 2 looks on"))
    assert {anonymized_caption(r["final_change"]) for r in (row, renamed, swapped)} == {
        "a photo of a person is seated and another person is standing up"
    }
    logits = torch.tensor([[[0.0, 2.0, 0.0], [2.0, 0.0, 0.0]]])
    assert veto(logits, {0: "seated"}).item() == 0.0
    assert veto(logits.flip(1), {0: "seated"}).item() < 0.0


def test_witness_between_is_role_invariant_and_has_explicit_attribute_anchor():
    text = (
        "Subject 1 is left of Subject 2, with a woman wearing a red jacket between them"
    )
    (parsed,) = witnesses(public(text))
    (swapped,) = witnesses(
        public(text.replace("1", "3").replace("2", "1").replace("3", "2"))
    )
    assert parsed == swapped
    assert parsed.relation == "between"
    assert (
        "body",
        "a photo of a person wearing a red jacket",
        "a photo of a person wearing a jacket",
    ) in attributes(parsed)
    candidates = torch.tensor([[[0.1, 0.9, 0.2], [0.1, 0.0, 0.2]]])
    result = witness_correction(candidates, torch.tensor([True]), mode="joint")
    assert result[0, 0] < 0.0 and result[0, 1] == 0.0


def test_binding_splits_appearance_and_geometry_without_changing_the_mean():
    raw = torch.arange(2 * len(FEATURES), dtype=torch.float32).reshape(1, 2, -1)
    directions = directional_visual(raw)
    assert torch.equal(directions.flip(1), -directions)
    geometry = torch.tensor([[1.1, -1.1]])
    bounded = geometry + compress_spatial(geometry, torch.tensor([True]))
    assert torch.allclose(bounded, torch.tensor([[0.35, -1.1]]))
    h = torch.tensor([[2.0, 0.25]])
    active = torch.tensor([True])
    result = score_arms(h, geometry, directions, active, torch.zeros(5))
    assert torch.allclose(result["selective_bound"], h)
    assert torch.equal(
        result["conjunction_unbound"], h.mean(1, keepdim=True).expand_as(h)
    )
    for arm in result.values():
        assert torch.allclose(arm.mean(1), h.mean(1))


def test_depth_uses_relative_boxes_without_missing_head_artifacts():
    det = SimpleNamespace(
        offsets=torch.tensor([0, 2]),
        image_sizes=torch.tensor([[100, 100]]),
        boxes=torch.tensor([[10.0, 15.0, 60.0, 85.0], [50.0, 10.0, 84.0, 61.0]]),
        head_boxes=torch.tensor([[12.0, 13.0, 26.0, 30.0], [0.0, 0.0, 0.0, 0.0]]),
        head_valid=torch.tensor([True, False]),
    )
    ids, slots = torch.tensor([0]), torch.tensor([[0, 1]])
    p1 = relative_depth(det, ids, slots)
    p2 = relative_depth(det, ids, slots.flip(1))
    assert torch.equal(p1, -p2)
    assert p1[0, 0] == 0.0 and p1[0, 1] > 0.0


def test_original_region_render_produces_two_nonempty_views():
    rgb = Image.new("RGB", (800, 500), "gray")
    boxes = torch.tensor([[44.0, 120.0, 200.0, 460.0], [310.0, 72.0, 640.0, 490.0]])
    views = list(frames(rgb, boxes))
    assert len(views) == 2 and all(view.startswith(b"\xff\xd8") for view in views)
    assert views[0] != views[1]


def test_witness_reader_is_invariant_to_detection_permutation():
    query = public("Subject 1 is left of Subject 2, with a woman between them")
    claims = witnesses(query)
    bank = {
        claims[0].prompt: torch.tensor([1.0, 0.0]),
        "a photo of a man": torch.tensor([0.0, 1.0]),
    }
    geometry = torch.zeros((4, 9))
    geometry[:, 6] = torch.tensor([0.13, 0.71, 0.42, 0.92])
    geometry[:, 8] = 1
    views = torch.tensor([[0.1, 0.9], [0.6, 0.4], [0.9, 0.1], [0.2, 0.8]])
    slots = torch.tensor([[0, 1]])
    image = torch.tensor([0])

    def read(order, assignment):
        g = object.__new__(Gallery)
        g.det = SimpleNamespace(offsets=torch.tensor([0, 4]))
        g.geometry = geometry[order]
        g.body = views[order]
        g.head = views[order]
        return g.score(image, assignment, claims, bank, contrast=True)

    order = torch.tensor([1, 3, 0, 2])
    reference = read(torch.arange(4), slots)
    assert torch.equal(reference, read(order, torch.argsort(order)[slots]))
