"""Single-Subject scores from the frozen production assignment and native cache."""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from rcr.proposed.scores import context_readout
from scripts.experiments.context_general.build_plan_all import single_text


class NativeReadings(NamedTuple):
    bound: torch.Tensor
    unbound: torch.Tensor
    mean_body: torch.Tensor
    scene: torch.Tensor
    support: torch.Tensor


def query_prompt(query, members):
    if len(query["subjects"]) == 1 and members:
        return single_text(query, plural=members > 1)
    return None


def target_membership(membership, matched, valid):
    """Return [candidate, Subject, target slot] from Hungarian indices and NULLs."""
    owner = membership.gt(0)
    width = valid.shape[1]
    linked = matched.ge(0)
    if (
        owner.sum(0).gt(1).any()
        or matched.lt(-1).any()
        or (linked & ~owner.any(0)).any()
        or matched.ge(width).any()
    ):
        raise ValueError("invalid Subject membership or Hungarian target index")
    if (linked & ~valid.gather(1, matched.clamp_min(0).long())).any():
        raise ValueError("Hungarian link points to target padding")
    indices = matched[:, None].expand(-1, len(owner), -1)
    indices = indices.masked_fill(~(linked[:, None] & owner), width).long()
    counts = torch.zeros(
        len(matched), len(owner), width + 1, dtype=torch.int32, device=matched.device
    )
    counts.scatter_add_(2, indices, torch.ones_like(indices, dtype=counts.dtype))
    counts = counts[..., :width]
    if counts.sum(1).gt(1).any():
        raise ValueError("Hungarian link reuses a target detection")
    return counts.bool()


def person_readings(cosine, valid, assigned, scene):
    """A bound group is one reading. Each unassigned person is an alternative."""
    bound_count = assigned.sum(-1)
    body = (cosine * valid).sum(-1)
    bound_sum = (cosine * assigned).sum(-1)
    bound = bound_sum / bound_count.clamp_min(1)
    rest = valid.sum(-1) - bound_count
    support = bound_count.gt(0)
    unbound = (bound + body - bound_sum) / (1 + rest)
    return NativeReadings(
        bound, unbound, body / valid.sum(-1).clamp_min(1), scene, support
    )


def single_delta(evidence, recipe, *, fallback=True, affine_only=False):
    """Apply the locked Single readout. D's caption score stays in its base term."""
    weights = recipe["fallback"]
    if affine_only:
        body, scene = weights["b"], weights["a"]
    else:
        body, scene = recipe["body_weight"], recipe["scene_weight"] * evidence.scene
    bound = body * evidence.bound + scene
    unbound = body * evidence.unbound + scene
    readout, center = context_readout(bound, unbound, evidence.support, recipe["tau"])
    if fallback:
        # The historical plan enabled fallback only where a query had support.
        free = ~evidence.support & evidence.support.any(dim=1, keepdim=True)
        imputed = weights["a"] + weights["b"] * evidence.mean_body
        value = ((imputed - center[:, None]) / recipe["tau"]).tanh()
        readout = readout + weights["rho"] * value.masked_fill(~free, 0.0)
    return recipe["lambda"] * readout


@torch.inference_mode()
def read_shortlist(output, public, gallery, offsets, body, scene, vector_for, device):
    """Read one body vector per detection and one native scene per gallery image."""
    body = F.normalize(body.to(device=device, dtype=torch.float32), dim=-1)
    scene = F.normalize(scene.to(device=device, dtype=torch.float32), dim=-1)
    top = output["coarse_topm"].long()
    result = NativeReadings(
        *(torch.zeros(top.shape) for _ in range(4)),
        torch.zeros(top.shape, dtype=torch.bool),
    )
    counts = offsets.diff()
    tally = {
        "queries": len(public),
        "single_queries": 0,
        "single_prompts": 0,
        "single_queries_with_support": 0,
        "matched_candidates": 0,
        "partial_single_candidates": 0,
        "max_bound_members": 0,
        "fallback_candidates": 0,
        "fallback_candidates_without_detections": 0,
        "checked_assignments": int(top.numel()),
    }
    for i, query in enumerate(public):
        subjects = len(query["subjects"])
        owner = output["membership"][i, :subjects]
        targets = gallery[top[i]]
        n = counts[targets]
        slot = torch.arange(max(1, int(n.max())))
        valid = slot[None] < n[:, None]
        allocation = target_membership(owner, output["matched_indices"][i], valid)
        if subjects != 1:
            continue
        tally["single_queries"] += 1
        n_ref = int(owner.gt(0).sum())
        text = query_prompt(query, n_ref)
        if not text:
            continue
        tally["single_prompts"] += 1
        valid_device = valid.to(device)
        flat = (offsets[targets, None] + slot).masked_fill(~valid, 0)
        text_vector = vector_for(text)
        cosine = (
            body[flat.to(device)] @ text_vector
            if body.numel()
            else valid_device.float()
        )
        reads = person_readings(
            cosine,
            valid_device,
            allocation[:, 0].to(device),
            scene[top[i].to(device)] @ text_vector,
        )
        for arr, row in zip(result, reads, strict=True):
            arr[i] = row.cpu()
        members = allocation[:, 0].sum(-1)
        has_person = members.gt(0)
        tally["matched_candidates"] += int(has_person.sum())
        tally["partial_single_candidates"] += int(
            (has_person & members.lt(n_ref)).sum()
        )
        tally["max_bound_members"] = max(tally["max_bound_members"], int(members.max()))
        if has_person.any():
            tally["single_queries_with_support"] += 1
            tally["fallback_candidates"] += int((~has_person).sum())
            tally["fallback_candidates_without_detections"] += int(n.eq(0).sum())
    return result, tally
