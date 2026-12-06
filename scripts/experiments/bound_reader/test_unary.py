"""Regression checks for the staged bound-reader experiment."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from rcr.common.runtime import seed_everything
from rcr.proposed.cache.scene import SceneEvidence

from unary import NativeReader, extract, joint_rename, matrix, native_controls, paired_readout, single_slots


CASE = {
    "sample_id": "check",
    "final_desc": "Identify Subject 1 as the woman in a white shirt and Subject 2 as the man in black",
    "final_change": "then retrieve target images where Subject 1 is not holding a cup while Subject 2 is sitting",
    "subjects": [{"subject_id": 1}, {"subject_id": 2}],
}


def test_public_parser_uses_ordered_ids_and_keeps_grammar():
    q, why = extract(CASE)
    assert why == "supported" and q.captions == ("a person is not holding a cup", "a person is sitting")
    assert extract({**CASE, "target_image_id": "ignored", "case_type": "RELATIONAL",
                    "positive_image_ids": ["ignored"], "oracle_assignment": [42, 18]})[0] == q
    renamed, order = joint_rename(CASE)
    other = extract(renamed)[0]
    assert other.captions == tuple(q.captions[i] for i in order)
    assert other.full == q.full


@pytest.mark.parametrize("condition", [
    "Subject 1 is sitting while Subject 2 stands nearby",
    "Subject 1 is holding a cup while Subject 2 is giving a cup to Subject 1",
    "Subject 1 is interacting with her while Subject 2 is standing",
    "Subject 1 is either seated or kneeling while Subject 2 is standing",
])
def test_parser_abstains_on_relations_and_complex_logic(condition):
    assert extract({**CASE, "final_change": condition})[0] is None


def test_group_and_missing_evidence():
    group = {**CASE, "subjects": [{"subject_id": 1}],
             "final_desc": "Identify Subject 1 as the pair on the left", "final_change": "Subject 1 is sitting"}
    assert extract(group)[0] is None
    membership = torch.tensor([[.8, .6, 0.], [0., 0., .5]])
    assignments = torch.tensor([[3, 2, 1], [3, -1, 2], [3, -1, -1], [-1, -1, -1]])
    slots, eligible = single_slots(membership, assignments)
    assert eligible.tolist() == [False, True, True, True]
    assert slots.tolist() == [[-1, -1], [3, 2], [3, -1], [-1, -1]]
    reversed_slots, _ = single_slots(membership[:, [2, 0, 1]], assignments[:, [2, 0, 1]])
    assert torch.equal(slots, reversed_slots)
    sample = torch.tensor([[[1., 0.], [0., 1.]]]).expand(2, -1, -1)
    is_valid = torch.tensor([[True, False], [False, False]])
    scores, m = native_controls(sample, sample[:, 0], sample, sample[:, 0], is_valid)
    assert scores["N3"].tolist() == [0.5, 0.]
    assert scores["N4"].tolist() == [0.5, 0.] and not m[1].any()


def test_best_permutation_is_matched_input_control():
    a = torch.tensor([[[2., 7.], [4., 1.]]], requires_grad=True)
    order = torch.tensor([[[0, 1], [1, 0]]])
    bound = paired_readout(a, order, bound=True)
    unbound = paired_readout(a, order, bound=False)
    assert bound.tolist() == [[1.5, 5.5]]
    assert unbound.tolist() == [[5.5, 5.5]]
    loss = F.softplus((unbound[:, 1] - unbound[:, 0]) / .12).mean()
    torch.testing.assert_close(loss, torch.tensor(2.).log())
    loss.backward()
    assert not a.grad.any()


def reader_fixture(device):
    rng = torch.Generator().manual_seed(32)

    def draw(*shape):
        return torch.randn(shape, generator=rng).to(device)

    valid = torch.tensor([[True, True], [True, False], [False, False]], device=device)
    people, text = F.normalize(draw(3, 2, 768), dim=-1), F.normalize(draw(3, 2, 768), dim=-1)
    box = torch.tensor([[[0., 0., .3, .4], [.3, .4, .8, 1.]]], device=device).expand(3, -1, -1)
    scene = SceneEvidence(draw(3, 64, 768), valid.any(-1)[:, None].expand(-1, 64),
                          draw(3, 2, 16, 768), valid[..., None].expand(-1, -1, 16),
                          box, box * .5, valid, box)
    return text, people, scene, valid


@pytest.mark.parametrize("use_scene", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_zero_init_masks_and_bf16_gradients(device, use_scene):
    torch.set_num_threads(2)
    seed_everything(17)
    text, people, scene, valid = reader_fixture(device)
    model = NativeReader(scene=use_scene, epsilon=.1, dropout=0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.eval()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            m, norms = model(text, people, scene, valid)
        if not step:
            assert torch.equal(m, matrix(text, people, valid)) and not norms.any()
        assert m.isfinite().all() and not m[2].any() and not m[1, :, 1].any()
        m.square().sum().backward()
        assert model.output.weight.grad.norm() > 0
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
        if step:
            assert model.reader.region_attn.in_proj_weight.grad.norm() > 0
        optimizer.step()
    swapped_scene = replace(scene, **{k: getattr(scene, k).flip(1) for k in
                            ("roi", "roi_mask", "boxes", "heads", "head_valid", "original_boxes")})
    with torch.inference_mode():
        actual, _ = model(text, people, scene, valid)
        permuted, _ = model(text.flip(1), people.flip(1), swapped_scene, valid.flip(1))
        torch.testing.assert_close(actual, permuted.flip((1, 2)), rtol=1e-6, atol=1e-6)
