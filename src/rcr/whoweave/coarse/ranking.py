"""SigLIP 2 coarse retrieval, shared assignment, confidence and Bound Hybrid Context
reranking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm

from rcr.common.data import inference_samples
from rcr.whoweave.coarse.conditions import caption_prompt, parse_subject_conditions
from rcr.whoweave.coarse.contracts import SCORE_SCHEMA_VERSION
from rcr.whoweave.coarse.hybrid_context import (
    bound_swapped_context_scores,
    matched_pair_features,
)
from rcr.whoweave.coarse.identity import crop_representation, identity_similarity
from rcr.whoweave.coarse.matching import partial_identity_matching
from rcr.whoweave.coarse.scores import (
    assigned_identity_score,
    assignment_support,
    coarse_retrieval_scores,
    confidence_features,
    correspondence_base_scores,
    gallery_identity_score,
    gallery_population_zscore,
    identity_confidence,
    normalized_context_scores,
    population_zscore,
    subject_weights,
)

if TYPE_CHECKING:
    from rcr.whoweave.coarse.membership import ReferenceMembership
    from rcr.whoweave.coarse.model import CoarseRetrievalModel
    from rcr.whoweave.features.encoders import PooledTextCache
    from rcr.whoweave.features.store import GalleryCache

BATCH_KEYS = {"query_batch_size", "candidate_batch_size"}


def retrieval_settings(cfg: dict) -> dict:
    """Require explicit batching; the checkpoint supplies scientific score settings."""
    if not isinstance(cfg, dict):
        raise ValueError("coarse.retrieve requires explicit batching settings")
    if unknown := cfg.keys() - BATCH_KEYS:
        raise ValueError(f"unknown retrieval settings: {sorted(unknown)}")
    if missing := BATCH_KEYS - cfg.keys():
        raise ValueError(f"missing required retrieval settings: {sorted(missing)}")
    for key, value in cfg.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"coarse.retrieve.{key} must be a positive integer")
    return dict(cfg)


def rerank_shortlist(order: Tensor, top_indices: Tensor, scores: Tensor) -> Tensor:
    """Stable sort inside the shortlist; ties keep coarse order; append the tail."""
    head = top_indices.gather(1, scores.argsort(dim=1, descending=True, stable=True))
    return torch.cat((head, order[:, top_indices.shape[1] :]), 1)


@dataclass
class IdentityTable:
    """Identity representation of every split-gallery detection, kept on one device."""

    values: torch.Tensor  # [N, 2*256+1]
    image: torch.Tensor  # [N] gallery position of each detection
    start: torch.Tensor  # [G] first row of each gallery image
    count: torch.Tensor  # [G]

    def similarity(self, reference: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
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
            "qd,td->qt", reference, self.values[unique.to(device)]
        )
        return values.T[inverse.to(device)].transpose(1, 2).contiguous(), valid


def identity_table(
    cache: GalleryCache,
    gallery: Tensor,
    weights: tuple[Tensor, Tensor],
    device: str | torch.device,
) -> IdentityTable:
    """Project gallery crops once into a packed identity correspondence table."""
    slots = cache.slots(gallery.tolist())
    body, head, head_valid = cache.crop_vectors(slots)
    values = crop_representation(
        body.to(device), head.to(device), head_valid.to(device), weights
    )
    count = cache.counts[gallery]
    start = torch.cat((torch.zeros(1, dtype=torch.long), count.cumsum(0)[:-1]))
    image = torch.repeat_interleave(torch.arange(len(gallery)), count)
    return IdentityTable(values, image, start, count)


def reference_member_indices(membership: Tensor) -> Tensor:
    """Reference detection indices owned by any Subject in M [S, Kref]."""
    return membership.gt(0).any(0).nonzero().flatten()


@torch.inference_mode()
def initial_retrieval_components(
    samples: list[dict],
    ownership: list[ReferenceMembership],
    table: IdentityTable,
    positions: dict[str, int],
    captions: Tensor,
    images: Tensor,
    device: str | torch.device,
) -> tuple[Tensor, Tensor]:
    """Population z-scored identity affinity and caption cosine over the gallery."""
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
        chosen = reference_member_indices(members)
        member = members[:, chosen]
        importance = subject_weights(member).to(device)
        reference = table.values[(table.start[position] + chosen).to(device)]
        sim = identity_similarity("qd,td->qt", reference, table.values)
        maxima = sim.new_full((len(chosen), gallery_size), -1.0)
        maxima.scatter_reduce_(1, image_index.expand_as(sim), sim, reduce="amax")
        rows.append(gallery_identity_score(importance, maxima).cpu())
    identity = gallery_population_zscore(torch.stack(rows), eligible)
    text = F.normalize(captions.float().to(device), dim=-1)
    pixels = F.normalize(images.float().to(device), dim=-1)
    caption = gallery_population_zscore((text @ pixels.T).cpu(), eligible)
    return identity, caption, eligible


def initial_retrieval_order(
    identity: Tensor, caption: Tensor, weights: list[float], shortlist_size: int
) -> tuple[Tensor, Tensor]:
    """Stable identity/caption ranking and its Top-M prefix, excluding self."""
    score = weights[0] * identity + weights[1] * caption
    # The self image is -inf and last; gallery order resolves ties.
    order = score.argsort(dim=1, descending=True, stable=True)[:, :-1]
    return order, order[:, : min(shortlist_size, order.shape[1])].contiguous()


def assign_targets(
    similarity: Tensor, valid: Tensor, membership: Tensor, threshold: float
) -> tuple[Tensor, Tensor]:
    """One partial Hungarian assignment of selected reference crops per candidate."""
    batch, references, _ = similarity.shape
    chosen = reference_member_indices(membership)
    device = similarity.device
    assigned, coverage = partial_identity_matching(
        similarity[:, chosen],
        membership[None, :, chosen].expand(batch, -1, -1).to(device),
        valid.to(device),
        threshold,
    )
    indices = torch.full((batch, references), -1, dtype=torch.long)
    indices[:, chosen] = assigned
    return indices, coverage.cpu()


def candidate_evidence(
    sample: dict,
    owner: ReferenceMembership,
    similarity: Tensor,
    valid: Tensor,
    assignment: Tensor,
    targets: Tensor,
    cache: GalleryCache,
    prompts: PooledTextCache,
    threshold: float,
    calibration: dict,
) -> dict:
    """Confidence g and raw Bound Hybrid Context H on candidates with complete Subject
    support.
    """
    width = len(assignment)
    zero = torch.zeros(width)
    out = {
        "identity_confidence": zero.clone(),
        "support": torch.zeros(width, dtype=torch.bool),
        "bound_context_scores": zero.clone(),
        "average_context_scores": zero.clone(),
        "complete": torch.zeros(width, dtype=torch.bool),
        "target_slots": torch.full((width, len(owner.membership)), -1),
        "minimum": torch.full((width,), -1.0),
        "features": None,
    }
    if not owner.confidence_eligible:
        return out
    membership = owner.membership
    slots, complete, minimum = assignment_support(similarity, assignment, membership)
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
        owner.membership_posterior,
        heads,
    )
    out["features"] = features
    out["identity_confidence"] = identity_confidence(
        complete, minimum, threshold, calibration, features
    )
    parsed = parse_subject_conditions(sample)
    if parsed is None:
        return out
    out["support"] = complete.clone()
    flat = cache.offsets[chosen_targets, None] + chosen_slots
    body, head, _ = cache.crop_vectors(flat.flatten())
    geometry, rank = zip(
        *(
            tuple(value[slot] for value in cache.positions(int(image)))
            for image, pair in zip(chosen_targets.tolist(), chosen_slots, strict=True)
            for slot in pair.tolist()
        ),
        strict=True,
    )
    visuals = matched_pair_features(
        body.view(-1, 2, body.shape[-1]),
        head.view(-1, 2, head.shape[-1]),
        cache.global_features(chosen_targets),
        torch.stack(geometry).view(-1, 2, 9),
        torch.stack(rank).view(-1, 2, 2),
    )
    bound, swapped = bound_swapped_context_scores(
        prompts.get(list(parsed.prompts)),
        parsed.cues,
        [(e.source_subject, e.target_subject, e.kind, e.sign) for e in parsed.edges],
        visuals,
    )
    out["bound_context_scores"][complete] = bound
    out["average_context_scores"][complete] = (bound + swapped) * 0.5
    return out


@torch.inference_mode()
def shortlist_evidence(
    samples: list[dict],
    ownership: list[ReferenceMembership],
    table: IdentityTable,
    positions: dict[str, int],
    gallery: Tensor,
    order: Tensor,
    top: Tensor,
    identity_z: Tensor,
    caption_z: Tensor,
    cache: GalleryCache,
    prompts: PooledTextCache,
    scoring: dict,
    calibration: dict,
    device: str | torch.device,
    batch_size: int,
    collect: list[dict] | None = None,
    *,
    description: str = "shortlist evidence",
) -> tuple[Tensor, Tensor, Tensor, Tensor, dict, Tensor, Tensor]:
    """Shared assignment, correspondence components, confidence and Bound Hybrid
    Context inputs per shortlist.
    """
    threshold = scoring["assignment_threshold"]
    queries = len(samples)
    width = top.shape[1]
    coverage = torch.zeros(queries, width)
    matched = torch.zeros(queries, width)
    evidence = {
        key: torch.zeros(queries, width)
        for key in (
            "identity_confidence",
            "bound_context_scores",
            "average_context_scores",
        )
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
        matched[i] = assigned_identity_score(similarity, assignment, owner.membership)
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
                    "eligible": owner.confidence_eligible,
                    "reference_membership": owner.membership,
                    "targets": targets,
                    "complete": row["complete"],
                    "target_slots": row["target_slots"],
                    "minimum": row["minimum"],
                    "features": row["features"],
                    "bound_context_scores": row["bound_context_scores"],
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
    samples: list[dict],
    cache: GalleryCache,
    model: CoarseRetrievalModel,
    prompts: PooledTextCache,
    device: str | torch.device,
    *,
    gallery_ids: list[str],
    description: str = "retrieval",
    settings: dict,
    ownership: list[ReferenceMembership] | None = None,
    collect: list[dict] | None = None,
) -> dict:
    """Rank every eligible split image once with the identity correspondence + Bound
    Hybrid Context coarse.scoring.
    """
    from rcr.whoweave.coarse.membership import load_reference_membership

    settings = retrieval_settings(settings)
    if not samples or len(gallery_ids) < 2 or len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError("retrieval needs queries and a gallery of distinct images")
    samples = inference_samples(samples)
    scoring, calibration = model.scoring, model.calibration
    started = perf_counter()
    positions = {image: i for i, image in enumerate(gallery_ids)}
    gallery = torch.tensor([cache.by_id[image] for image in gallery_ids])
    references = [cache.by_id[row["query_image_id"]] for row in samples]
    cache.require(gallery, references)
    if ownership is None:
        ownership = load_reference_membership(samples, cache, model.memberships)
    grounding_seconds = perf_counter() - started
    table = identity_table(cache, gallery, model.identity_weights, device)
    captions = prompts.get([caption_prompt(row["final_change"]) for row in samples])
    identity_z, caption_z, _ = initial_retrieval_components(
        samples,
        ownership,
        table,
        positions,
        captions,
        cache.global_features(gallery),
        device,
    )
    order, top = initial_retrieval_order(
        identity_z, caption_z, scoring["initial_weights"], scoring["shortlist_size"]
    )
    coarse_seconds = perf_counter() - started - grounding_seconds
    components, coverage, matched, assignments, evidence, support, complete = (
        shortlist_evidence(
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
            scoring,
            calibration,
            device,
            settings["candidate_batch_size"],
            collect,
            description=description,
        )
    )
    base = correspondence_base_scores(components, scoring["correspondence_weights"])
    readout, center = normalized_context_scores(
        evidence["bound_context_scores"],
        evidence["average_context_scores"],
        support,
        calibration["hybrid_context_scale"],
    )
    final = coarse_retrieval_scores(
        base,
        evidence["identity_confidence"],
        readout,
        scoring["confidence_weight"],
        scoring["context_weight"],
    )
    if not torch.isfinite(final).all():
        raise FloatingPointError("non-finite final retrieval scores")
    rankings = rerank_shortlist(order, top, final)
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
        "initial_rankings": order.int(),
        "shortlist_indices": top.int(),
        "rankings": rankings.int(),
        "correspondence_components": components,
        "correspondence_base_scores": base,
        "subject_coverage": coverage,
        "assigned_identity_scores": matched,
        "identity_confidence": evidence["identity_confidence"],
        "complete_assignment_mask": complete,
        "context_support_mask": support,
        "bound_context_scores": evidence["bound_context_scores"],
        "average_context_scores": evidence["average_context_scores"],
        "context_center": center,
        "normalized_context_scores": readout,
        "coarse_scores": final,
        "reference_membership": membership,
        "assigned_target_indices": assignments,
        "grounding_statuses": [owner.status for owner in ownership],
        "membership_posterior": torch.tensor(
            [
                math.nan
                if owner.membership_posterior is None
                else owner.membership_posterior
                for owner in ownership
            ]
        ),
        "score_schema_version": SCORE_SCHEMA_VERSION,
        "score_config": {"scoring": scoring, "calibration": calibration},
        "timings_seconds": {
            "grounding": grounding_seconds,
            "coarse": coarse_seconds,
            "fine": perf_counter() - started - grounding_seconds - coarse_seconds,
        },
    }
