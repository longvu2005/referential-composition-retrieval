"""SigLIP 2 D coarse retrieval, shared assignment, confidence and A4 reranking."""

import math
from dataclasses import dataclass
from time import perf_counter

import torch
import torch.nn.functional as F
from tqdm import tqdm

from rcr.common.data import inference_samples
from rcr.proposed.conditions import caption_prompt, condition
from rcr.proposed.contracts import DUPLICATE_IOU, SCORE_SCHEMA_VERSION
from rcr.proposed.identity import crop_representation, identity_similarity
from rcr.proposed.matching import partial_identity_matching
from rcr.proposed.nn.reasoning import bound_context, pair_visual
from rcr.proposed.scores import (
    base_scores,
    coarse_identity,
    confidence_features,
    context_readout,
    final_scores,
    identity_confidence,
    matched_identity,
    normalize_fusion_rows,
    pair_evidence,
    population_zscore,
    subject_weights,
)

BATCH_DEFAULTS = {
    "query_batch_size": 16,
    "selector_batch_size": 128,
    "coarse_batch_size": 64,
    "fine_batch_size": 500,
}


def retrieval_settings(cfg):
    """Validate batching only; scoring settings live in the checkpoint recipe."""
    cfg = dict(cfg or {})
    if unknown := cfg.keys() - BATCH_DEFAULTS.keys():
        raise ValueError(f"unknown retrieval settings: {sorted(unknown)}")
    values = {**BATCH_DEFAULTS, **cfg}
    for key, value in values.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"retrieval.{key} must be a positive integer")
    return values


def rerank_topm(order, top_indices, scores):
    """Stable sort inside the shortlist; ties keep coarse order; append the tail."""
    head = top_indices.gather(1, scores.argsort(dim=1, descending=True, stable=True))
    return torch.cat((head, order[:, top_indices.shape[1] :]), 1)


@dataclass
class IdentityTable:
    """D representation of every split-gallery detection, kept on one device."""

    values: torch.Tensor  # [N, 2*256+1]
    image: torch.Tensor  # [N] gallery position of each detection
    start: torch.Tensor  # [G] first row of each gallery image
    count: torch.Tensor  # [G]

    def similarity(self, reference, positions):
        """FP32 identity cosine [N, Kref, Tmax] to the detections of each candidate.

        Cosines are computed once against the unique target rows and gathered
        back, with a validity mask for padded target slots.
        """
        counts = self.count[positions]
        width = int(counts.max()) if len(counts) else 0
        slots = torch.arange(width)
        valid = slots[None] < counts[:, None]
        flat = (self.start[positions, None] + slots).clamp_max(len(self.values) - 1)
        unique, inverse = torch.unique(flat, return_inverse=True)
        device = self.values.device
        values = identity_similarity(
            "qd,td->qt", reference, self.values[unique.to(device)], body_head=True
        )
        return values.T[inverse.to(device)].transpose(1, 2).contiguous(), valid


def identity_table(cache, gallery, weights, device):
    slots = cache.slots(gallery.tolist())
    body, head, head_valid = cache.crop_views(slots)
    values = crop_representation(
        body.to(device), head.to(device), head_valid.to(device), weights
    )
    count = cache.counts[gallery]
    start = torch.cat((torch.zeros(1, dtype=torch.long), count.cumsum(0)[:-1]))
    image = torch.repeat_interleave(torch.arange(len(gallery)), count)
    return IdentityTable(values, image, start, count)


def selected_columns(membership):
    return membership.gt(0).any(0).nonzero().flatten()


@torch.inference_mode()
def coarse_scores(samples, ownership, table, positions, captions, images, device):
    """Population z-scored D identity affinity and caption cosine over the gallery."""
    gallery_size = len(table.count)
    eligible = torch.ones(len(samples), gallery_size, dtype=torch.bool)
    query_positions = torch.tensor(
        [positions[row["query_image_id"]] for row in samples]
    )
    eligible[torch.arange(len(samples)), query_positions] = False
    image_index = table.image.to(device)
    rows = []
    for owner, position in zip(ownership, query_positions.tolist(), strict=True):
        members = owner.membership
        chosen = selected_columns(members)
        member = members[:, chosen]
        importance = subject_weights(member).to(device)
        reference = table.values[(table.start[position] + chosen).to(device)]
        sim = identity_similarity("qd,td->qt", reference, table.values, body_head=True)
        maxima = sim.new_full((len(chosen), gallery_size), -1.0)
        maxima.scatter_reduce_(1, image_index.expand_as(sim), sim, reduce="amax")
        rows.append(coarse_identity(importance, maxima).cpu())
    identity = normalize_fusion_rows(torch.stack(rows), eligible)
    text = F.normalize(captions.float().to(device), dim=-1)
    pixels = F.normalize(images.float().to(device), dim=-1)
    caption = normalize_fusion_rows((text @ pixels.T).cpu(), eligible)
    return identity, caption, eligible


def coarse_order(identity, caption, weights, top_m):
    score = weights[0] * identity + weights[1] * caption
    # The self image is -inf and last; gallery order resolves ties.
    order = score.argsort(dim=1, descending=True, stable=True)[:, :-1]
    return order, order[:, : min(top_m, order.shape[1])].contiguous()


def assign_targets(similarity, valid, membership, threshold):
    """One partial Hungarian assignment of selected reference crops per candidate."""
    batch, references, _ = similarity.shape
    chosen = selected_columns(membership)
    device = similarity.device
    result = partial_identity_matching(
        torch.zeros(batch, len(chosen), 1, device=device),
        torch.zeros(batch, similarity.shape[-1], 1, device=device),
        membership[None, :, chosen].expand(batch, -1, -1).to(device),
        torch.ones(batch, len(membership), dtype=torch.bool, device=device),
        valid.to(device),
        identity_threshold=threshold,
        duplicate_iou=DUPLICATE_IOU,
        body_head=True,
        similarity=similarity[:, chosen],
    )
    indices = torch.full((batch, references), -1, dtype=torch.long)
    indices[:, chosen] = result.indices_cpu
    return indices, result.coverage.cpu()


def candidate_evidence(
    sample,
    owner,
    similarity,
    valid,
    assignment,
    targets,
    cache,
    prompts,
    threshold,
    calibration,
):
    """Confidence g and raw A4 H on candidates with complete Subject support."""
    width = len(assignment)
    zero = torch.zeros(width)
    out = {
        "confidence": zero.clone(),
        "support": torch.zeros(width, dtype=torch.bool),
        "h_bound": zero.clone(),
        "h_unbound": zero.clone(),
        "complete": torch.zeros(width, dtype=torch.bool),
        "target_slots": torch.full((width, len(owner.membership)), -1),
        "minimum": torch.full((width,), -1.0),
        "features": None,
    }
    if not owner.eligible:
        return out
    membership = owner.membership
    slots, complete, minimum = pair_evidence(similarity, assignment, membership)
    out["complete"], out["target_slots"], out["minimum"] = complete, slots, minimum
    if not complete.any():
        return out
    chosen_targets = targets[complete]
    chosen_slots = slots[complete]
    heads = cache.head_valid[cache.offsets[chosen_targets, None] + chosen_slots]
    features = confidence_features(
        similarity[complete],
        valid[complete],
        chosen_slots,
        membership,
        owner.selector_confidence,
        heads,
    )
    out["features"] = features
    out["confidence"] = identity_confidence(
        complete, minimum, threshold, calibration, features
    )
    parsed = condition(sample)
    if parsed is None:
        return out
    out["support"] = complete.clone()
    flat = cache.offsets[chosen_targets, None] + chosen_slots
    body, head, _ = cache.crop_views(flat.flatten())
    geometry, rank = zip(
        *(
            tuple(value[slot] for value in cache.positions(int(image)))
            for image, pair in zip(chosen_targets.tolist(), chosen_slots, strict=True)
            for slot in pair.tolist()
        ),
        strict=True,
    )
    visuals = pair_visual(
        body.view(-1, 2, body.shape[-1]),
        head.view(-1, 2, head.shape[-1]),
        cache.global_features(chosen_targets),
        torch.stack(geometry).view(-1, 2, 9),
        torch.stack(rank).view(-1, 2, 2),
    )
    bound, swapped = bound_context(
        prompts.get(list(parsed.prompts)),
        parsed.cues,
        [(e.actor, e.other, e.kind, e.sign) for e in parsed.edges],
        visuals,
    )
    out["h_bound"][complete] = bound
    out["h_unbound"][complete] = (bound + swapped) * 0.5
    return out


@torch.inference_mode()
def fine_scores(
    samples,
    ownership,
    table,
    positions,
    gallery,
    order,
    top,
    identity_z,
    caption_z,
    cache,
    prompts,
    recipe,
    calibration,
    device,
    batch_size,
    collect=None,
    *,
    description="D fine",
):
    """Shared assignment, D components, confidence and A4 inputs per shortlist."""
    threshold = recipe["identity_threshold"]
    queries = len(samples)
    width = top.shape[1]
    coverage = torch.zeros(queries, width)
    matched = torch.zeros(queries, width)
    evidence = {
        key: torch.zeros(queries, width)
        for key in ("confidence", "h_bound", "h_unbound")
    }
    support = torch.zeros(queries, width, dtype=torch.bool)
    complete = torch.zeros_like(support)
    people = max(1, max(owner.membership.shape[-1] for owner in ownership))
    assignments = torch.full((queries, width, people), -1, dtype=torch.int16)
    for i, (sample, owner) in enumerate(
        tqdm(
            zip(samples, ownership, strict=True),
            total=queries,
            desc=description,
            leave=False,
        )
    ):
        position = positions[sample["query_image_id"]]
        count = int(table.count[position])
        reference = table.values[
            (table.start[position] + torch.arange(count)).to(table.values.device)
        ]
        parts = []
        for chunk in top[i].split(batch_size):
            sim, valid = table.similarity(reference, chunk)
            assignment, cover = assign_targets(sim, valid, owner.membership, threshold)
            parts.append((sim.cpu(), valid, assignment, cover))
        tmax = max(part[0].shape[-1] for part in parts)
        similarity = torch.cat(
            [F.pad(part[0], (0, tmax - part[0].shape[-1])) for part in parts]
        )
        valid = torch.cat(
            [F.pad(part[1], (0, tmax - part[1].shape[-1])) for part in parts]
        )
        assignment = torch.cat([part[2] for part in parts])
        coverage[i] = torch.cat([part[3] for part in parts])
        matched[i] = matched_identity(similarity, assignment, owner.membership)
        assignments[i, :, :count] = assignment.to(torch.int16)
        targets = gallery[top[i]]
        row = candidate_evidence(
            sample,
            owner,
            similarity,
            valid,
            assignment,
            targets,
            cache,
            prompts,
            threshold,
            calibration,
        )
        for key in evidence:
            evidence[key][i] = row[key]
        support[i], complete[i] = row["support"], row["complete"]
        if collect is not None:
            collect.append(
                {
                    "eligible": owner.eligible,
                    "membership": owner.membership,
                    "targets": targets,
                    "complete": row["complete"],
                    "target_slots": row["target_slots"],
                    "minimum": row["minimum"],
                    "features": row["features"],
                    "h_bound": row["h_bound"],
                    "support": row["support"],
                }
            )
    components = torch.stack(
        (
            identity_z.gather(1, top),
            caption_z.gather(1, top),
            coverage,
            population_zscore(matched),
        ),
        -1,
    )
    return components, coverage, matched, assignments, evidence, support, complete


def retrieve_rankings(
    samples,
    cache,
    model,
    prompts,
    text_cache,
    device,
    *,
    gallery_ids,
    description="retrieval",
    settings=None,
    ownership=None,
    collect=None,
):
    """Rank every eligible split image once with the D + A4 recipe."""
    from rcr.proposed.ownership import ground_queries

    settings = retrieval_settings(settings)
    if not samples or len(gallery_ids) < 2 or len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError("retrieval needs queries and a gallery of distinct images")
    samples = inference_samples(samples)
    recipe, calibration = model.recipe, model.calibration
    started = perf_counter()
    positions = {image: i for i, image in enumerate(gallery_ids)}
    gallery = torch.tensor([cache.by_id[image] for image in gallery_ids])
    references = [cache.by_id[row["query_image_id"]] for row in samples]
    cache.require(gallery, references)
    if ownership is None:
        ownership = ground_queries(
            samples,
            cache,
            text_cache,
            prompts,
            model.selector,
            model.selector_null,
            model.grounding,
            device,
            query_batch_size=settings["query_batch_size"],
            selector_batch_size=settings["selector_batch_size"],
        )
    grounding_seconds = perf_counter() - started
    table = identity_table(cache, gallery, model.identity_weights, device)
    captions = prompts.get([caption_prompt(row["final_change"]) for row in samples])
    identity_z, caption_z, _ = coarse_scores(
        samples,
        ownership,
        table,
        positions,
        captions,
        cache.global_features(gallery),
        device,
    )
    order, top = coarse_order(
        identity_z, caption_z, recipe["coarse_weights"], recipe["top_m"]
    )
    coarse_seconds = perf_counter() - started - grounding_seconds
    components, coverage, matched, assignments, evidence, support, complete = (
        fine_scores(
            samples,
            ownership,
            table,
            positions,
            gallery,
            order,
            top,
            identity_z,
            caption_z,
            cache,
            prompts,
            recipe,
            calibration,
            device,
            settings["fine_batch_size"],
            collect,
            description=description,
        )
    )
    base = base_scores(components, recipe["fine_weights"])
    readout, center = context_readout(
        evidence["h_bound"],
        evidence["h_unbound"],
        support,
        calibration["context_scale"],
    )
    final = final_scores(
        base,
        evidence["confidence"],
        readout,
        recipe["identity_weight"],
        recipe["context_weight"],
    )
    if not torch.isfinite(final).all():
        raise FloatingPointError("non-finite final retrieval scores")
    rankings = rerank_topm(order, top, final)
    subjects = max(len(row["subjects"]) for row in samples)
    people = assignments.shape[-1]
    membership = torch.zeros(len(samples), subjects, people)
    for i, owner in enumerate(ownership):
        s, k = owner.membership.shape
        membership[i, :s, :k] = owner.membership
    return {
        "sample_ids": [row["sample_id"] for row in samples],
        "gallery_ids": list(gallery_ids),
        "query_image_indices": torch.tensor(
            [positions[row["query_image_id"]] for row in samples]
        ),
        "coarse_rankings": order.int(),
        "coarse_topm": top.int(),
        "rankings": rankings.int(),
        "components": components,
        "base_scores": base,
        "coverage": coverage,
        "matched_identity": matched,
        "confidence": evidence["confidence"],
        "complete_support": complete,
        "context_support": support,
        "h_bound": evidence["h_bound"],
        "h_unbound": evidence["h_unbound"],
        "context_center": center,
        "context_readout": readout,
        "final_scores": final,
        "membership": membership,
        "matched_indices": assignments,
        "routes": [owner.route for owner in ownership],
        "selector_confidence": torch.tensor(
            [
                math.nan
                if owner.selector_confidence is None
                else owner.selector_confidence
                for owner in ownership
            ]
        ),
        "schema_version": SCORE_SCHEMA_VERSION,
        "score_schema_version": SCORE_SCHEMA_VERSION,
        "score_config": {"recipe": recipe, "calibration": calibration},
        "timings_seconds": {
            "grounding": grounding_seconds,
            "coarse": coarse_seconds,
            "fine": perf_counter() - started - grounding_seconds - coarse_seconds,
        },
    }
