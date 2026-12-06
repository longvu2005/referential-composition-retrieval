from dataclasses import replace

import pytest
import torch

from rcr.common.data import inference_sample
from rcr.common.torch_io import save_torch
from rcr.proposed.cache.scene import SceneEvidence
from rcr.proposed.nn.encoders import POINTER_TEXT_POLICY, QueryTextCache, _text_key
from rcr.proposed.nn.pointers import canonical_subject_ids, condition_pointers
from rcr.proposed.nn.reasoning import _directed_geometry
from rcr.proposed.nn.subject_bound import SubjectBoundReasoner


def sample(condition, ids=(1, 2)):
    return {
        "sample_id": "example",
        "final_change": condition,
        "subjects": [{"subject_id": sid} for sid in ids],
    }


def test_ordered_pointer_spans_preserve_groups_repetitions_and_renaming():
    original = sample("The members of Subject 1 push Subject 2 while Subject 2 sits.")
    renamed = sample("The members of Subject 50 push Subject 7 while Subject 7 sits.", (50, 7))
    switched = sample("The members of Subject 2 push Subject 1 while Subject 1 sits.")
    normalized, spans = condition_pointers(original)
    assert normalized == "the people push the person while the person sits."
    assert [(slot, normalized[a:b]) for slot, a, b in spans] == [
        (0, "the people"), (1, "the person"), (1, "the person")
    ]
    assert condition_pointers(renamed) == (normalized, spans)
    assert canonical_subject_ids(renamed) == original
    assert condition_pointers(switched) == (
        normalized, [(1 - slot, a, b) for slot, a, b in spans]
    )
    with pytest.raises(ValueError, match="unknown Subject"):
        condition_pointers(sample("Subject 1 pushes Subject 9."))


def test_pointer_cache_checks_offsets_and_deduplicates_swapped_text(tmp_path):
    original = sample("Subject 1 lifts Subject 2.")
    swapped = sample("Subject 2 lifts Subject 1.")
    condition, spans = condition_pointers(original)
    offsets = torch.tensor([(0, 3), (4, 10), (11, 16), (17, 20), (21, 27), (27, 28), (0, 0)])
    root = tmp_path / "pointers"
    (root / "features").mkdir(parents=True)
    signature = {"policy": POINTER_TEXT_POLICY, "dim": 768, "dtype": "float32", "cache_id": "example"}
    key = _text_key(condition)
    save_torch({**signature, "keys": [key]}, root / "index.pt")
    contents = {"key": key, "signature": signature, "tokens": torch.randn(len(offsets), 768)}
    feature = root / "features" / f"{key}.pt"
    save_torch({**contents, "offsets": offsets}, feature)
    cache = QueryTextCache(root, pointer_binding=True, lru_mib=0)
    cache.validate_samples([original, swapped], selections=False)
    result = cache.batch([original, swapped], selections=False)
    assert torch.equal(result["change"][0], result["change"][1])
    assert result["pointer_slots"].tolist() == [[0, 1], [1, 0]]
    assert result["pointer_token_mask"][0].nonzero().tolist() == [[0, 0], [0, 1], [1, 3], [1, 4]]
    offsets[4, 1] -= 1
    save_torch({**contents, "offsets": offsets}, feature)
    with pytest.raises(ValueError, match="truncate"):
        cache.batch([original], selections=False)


def fixture(device):
    torch.manual_seed(17)
    boxes = torch.tensor([[[0., 0., .2, .3], [.1, .5, .55, .9],
                           [.4, .2, .8, .8], [.7, .2, .9, .45]]], device=device)
    evidence = SceneEvidence(
        torch.randn(1, 64, 24, device=device),
        torch.ones(1, 64, dtype=torch.bool, device=device),
        torch.randn(1, 4, 16, 24, device=device),
        torch.ones(1, 4, 16, dtype=torch.bool, device=device),
        boxes, torch.zeros_like(boxes),
        torch.zeros(1, 4, dtype=torch.bool, device=device), boxes,
    )
    text = {"change": torch.randn(1, 5, 24, device=device),
            "change_mask": torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool, device=device),
            "subject_mask": torch.tensor([[True, True]], device=device),
            "pointer_slots": torch.tensor([[0, 1, 0, -1]], device=device),
            "pointer_token_mask": torch.eye(5, dtype=torch.bool, device=device)[:4][None]}
    membership = torch.tensor([[[1., 0., .8, 0.], [0., 1., 0., 0.]]], device=device)
    matched = torch.tensor([[True, True, True, False]], device=device)
    rows = torch.zeros(1, dtype=torch.long, device=device)
    return evidence, text, membership, matched, rows


def test_alignment_group_order_no_evidence_and_no_gt_access():
    evidence, text, member, matched, rows = fixture("cpu")
    model = SubjectBoundReasoner(24, 24, 32, 4).eval()

    def score(ev, membership=member, mask=matched, condition=text):
        query = model.prepare_reference(condition, ev, membership, rows)
        return model(query, ev, rows, rows, mask)

    h = score(evidence)
    corrupt = evidence.roi.clone()
    corrupt[:, -1] = 100
    torch.testing.assert_close(score(replace(evidence, roi=corrupt)), h, atol=0, rtol=0)
    perm = torch.tensor([2, 1, 0, 3])
    changed = replace(
        evidence, roi=evidence.roi[:, perm], roi_mask=evidence.roi_mask[:, perm],
        boxes=evidence.boxes[:, perm], original_boxes=evidence.original_boxes[:, perm],
        heads=evidence.heads[:, perm], head_valid=evidence.head_valid[:, perm],
    )
    torch.testing.assert_close(score(changed, member[:, :, perm], matched[:, perm]), h)
    flipped = replace(evidence, roi=evidence.roi[:, [1, 0, 2, 3]])
    assert float(score(flipped)) != float(h)
    assert score(evidence, mask=~torch.ones_like(matched)).item() == 0
    assert score(replace(evidence, roi_mask=torch.zeros_like(evidence.roi_mask))).item() == 0
    assert score(evidence, membership=torch.zeros_like(member)).item() == 0
    padded = {**text, "change": text["change"].masked_fill(~text["change_mask"][..., None], float("nan"))}
    torch.testing.assert_close(score(evidence, condition=padded), h, atol=0, rtol=0)
    private = {**sample("Subject 1 pushes Subject 2."), "case_type": "RELATIONAL",
               "target_image_id": "x", "positive_image_ids": ["x"],
               "subjects": [{"subject_id": 1, "identity_ids": [42]}, {"subject_id": 2, "identity_ids": [91]}]}
    assert inference_sample(private) == sample("Subject 1 pushes Subject 2.")


def test_directed_pair_geometry_has_order_and_missing_relation_is_masked():
    a = torch.tensor([[.2, .3, .2, .5]])
    b = torch.tensor([[.6, .55, .35, .7]])
    ab, ba = _directed_geometry(a, b), _directed_geometry(b, a)
    assert ab[0, 0] > 0 and ba[0, 0] < 0
    torch.testing.assert_close(ab[:, 2:4], -ba[:, 2:4])
    evidence, text, member, matched, rows = fixture("cpu")
    model = SubjectBoundReasoner(24, 24, 32, 4).eval()
    head = model.action[-1]
    relation_head = model.relation[-1]
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(1)
        relation_head.weight.zero_()
        relation_head.bias.fill_(2)
    query = model.prepare_reference(text, evidence, member, rows)
    full = model(query, evidence, rows, rows, matched)
    only_group = model(query, evidence, rows, rows, torch.tensor([[True, False, True, False]]))
    half_group = model(query, evidence, rows, rows, torch.tensor([[True, False, False, False]]))
    torch.testing.assert_close(full, torch.tensor([1.5]))
    torch.testing.assert_close(only_group, torch.tensor([1 / 3]))
    torch.testing.assert_close(half_group, torch.tensor([1 / 6]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16")
def test_bf16_all_masked_backward_has_finite_gradients():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    evidence, text, membership, matched, rows = fixture("cuda")
    evidence = replace(evidence, scene_mask=torch.zeros_like(evidence.scene_mask))
    model = SubjectBoundReasoner(24, 24, 32, 4).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        query = model.prepare_reference(text, evidence, membership, rows)
        active = model(query, evidence, rows, rows, matched)
        empty = model(query, evidence, rows, rows, torch.zeros_like(matched))
        (active - empty).square().mean().backward()
    assert empty.item() == 0
    assert all(parameter.grad.isfinite().all() for parameter in model.parameters())
