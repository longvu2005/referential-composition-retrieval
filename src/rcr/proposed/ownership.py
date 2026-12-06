"""Reference ownership: public selector route with the frozen grounding fallback.

Ownership reads only the reference image, its BPJDet slots and the public
Subject selectors. The requested change never enters ownership.
"""

from dataclasses import dataclass

import torch

from rcr.proposed.conditions import selector_route
from rcr.proposed.nn.grounding import fallback_membership
from rcr.proposed.nn.selector import joint_decode, selector_views

ROUTES = (
    "selector",
    "fallback-tie",
    "fallback-null",
    "fallback-unsupported",
    "no-detections",
)


@dataclass
class Ownership:
    """Membership [S, K] and the selector evidence kept for confidence features."""

    membership: torch.Tensor
    route: str
    eligible: bool  # Two parsed selectors and a reference detection.
    selector_confidence: float | None = None
    selector_slots: tuple[int, int] | None = None
    tied: bool = False


def _fallback(samples, cache, text_cache, grounding, device, batch_size):
    """Frozen SubjectGrounding membership for every query, in batch order."""
    result = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        indices = torch.tensor([cache.by_id[row["query_image_id"]] for row in batch])
        counts = cache.counts[indices]
        width = int(counts.max()) if len(counts) else 0
        person_mask = torch.arange(width)[None] < counts[:, None]
        evidence = cache.load_evidence(indices).to(device)
        text = {key: value.to(device) for key, value in text_cache.batch(batch).items()}
        with torch.autocast(device.type, enabled=False):
            membership = fallback_membership(
                grounding, evidence, text, person_mask.to(device)
            ).cpu()
        for i, (row, count) in enumerate(zip(batch, counts.tolist(), strict=True)):
            result.append(membership[i, : len(row["subjects"]), :count].clone())
    return result


def selector_inputs(rows, cache, prompts, device):
    """Pad route rows to one width: text, FP16 views, geometry, ranks and cues."""
    counts = [int(cache.counts[row["image"]]) for row in rows]
    width = max(counts)
    batch = len(rows)
    visual = torch.zeros(batch, width, 2, 768)
    coords = torch.zeros(batch, width, 9)
    ranks = torch.zeros(batch, width, 2, dtype=torch.long)
    text = torch.zeros(batch, 2, 2, 768)
    cues = torch.zeros(batch, 2, 2, dtype=torch.long)
    active = torch.zeros(batch, 2, dtype=torch.bool)
    for i, (row, count) in enumerate(zip(rows, counts, strict=True)):
        slots = cache.slots([row["image"]])
        body, head, _ = cache.crop_views(slots)
        visual[i, :count] = selector_views(body, head).float()
        coords[i, :count], ranks[i, :count] = cache.positions(row["image"])
        roles = len(row["texts"])
        for r, variants in enumerate(row["texts"]):
            text[i, r] = prompts.get(list(variants))
        cues[i, :roles] = torch.tensor(row["cues"])
        active[i, :roles] = True
    valid = torch.arange(width)[None] < torch.tensor(counts)[:, None]
    tensors = (text, visual, coords, ranks, cues)
    return tuple(t.to(device) for t in tensors), valid.to(device), active.to(device)


@torch.no_grad()
def selector_predictions(rows, cache, prompts, selector, null, device, batch_size):
    """Joint two-slot MAP with private NULLs, tie flags and the MAP posterior."""
    out = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        inputs, valid, active = selector_inputs(chunk, cache, prompts, device)
        logits, _ = selector(*inputs)
        choices, confidence, tied = joint_decode(
            logits, logits.new_tensor(null), valid, active
        )
        out.extend(
            zip(
                choices.cpu().tolist(),
                confidence.cpu().tolist(),
                tied.cpu().tolist(),
                strict=True,
            )
        )
    return out


def route_rows(samples, cache):
    """Selector route requests: two parsed public selectors and a detection."""
    rows = {}
    for i, sample in enumerate(samples):
        parsed = selector_route(sample)
        image = cache.by_id[sample["query_image_id"]]
        if parsed is None or not int(cache.counts[image]):
            continue
        rows[i] = {
            "image": image,
            "texts": [prompts for prompts, _ in parsed],
            "cues": [cue for _, cue in parsed],
        }
    return rows


@torch.inference_mode()
def ground_queries(
    samples,
    cache,
    text_cache,
    prompts,
    selector,
    selector_null,
    grounding,
    device,
    *,
    query_batch_size=16,
    selector_batch_size=128,
):
    """Return one Ownership per public sample."""
    fallback = _fallback(
        samples, cache, text_cache, grounding, device, query_batch_size
    )
    requests = route_rows(samples, cache)
    keys = list(requests)
    decoded = selector_predictions(
        [requests[i] for i in keys],
        cache,
        prompts,
        selector,
        selector_null,
        device,
        selector_batch_size,
    )
    by_query = dict(zip(keys, decoded, strict=True))
    result = []
    for i, original in enumerate(fallback):
        if i not in by_query:
            route = (
                "no-detections" if original.shape[-1] == 0 else "fallback-unsupported"
            )
            result.append(Ownership(original, route, False))
            continue
        slots, confidence, tied = by_query[i]
        if tied or min(slots) < 0:
            route = "fallback-tie" if tied else "fallback-null"
            result.append(
                Ownership(original, route, True, confidence, tuple(slots), tied)
            )
            continue
        membership = torch.zeros_like(original)
        membership[torch.arange(2), torch.tensor(slots)] = 1
        result.append(
            Ownership(membership, "selector", True, confidence, tuple(slots), tied)
        )
    return result
