"""Initial retrieval, partial one-to-one assignment and base ranking."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm

from rcr.common.data import inference_samples
from rcr.whoweave.coarse.conditions import caption_prompt
from rcr.whoweave.coarse.contracts import SCORE_SCHEMA_VERSION
from rcr.whoweave.coarse.identity import crop_representation, identity_similarity
from rcr.whoweave.coarse.matching import partial_identity_matching
from rcr.whoweave.coarse.scores import (
    assigned_identity_score,
    correspondence_base_scores,
    gallery_identity_score,
    gallery_population_zscore,
    population_zscore,
    subject_weights,
)

if TYPE_CHECKING:
    from rcr.whoweave.coarse.membership import ReferenceMembership
    from rcr.whoweave.coarse.model import CoarseRetrievalModel
    from rcr.whoweave.features.encoders import PooledTextCache
    from rcr.whoweave.features.store import GalleryCache

BATCH_KEYS = {"candidate_batch_size"}


def retrieval_settings(cfg: dict) -> dict:
    """Require explicit batching; the checkpoint supplies scientific score settings."""
    if not isinstance(cfg, dict):
        raise ValueError("coarse.retrieve requires explicit batching settings")
    if "query_batch_size" in cfg:
        raise ValueError(
            "query_batch_size was never implemented; delete the unused key"
        )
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
        if width == 0:
            return self.values.new_empty((len(positions), len(reference), 0)), valid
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


@torch.inference_mode()
def shortlist_evidence(
    samples: list[dict],
    ownership: list[ReferenceMembership],
    table: IdentityTable,
    positions: dict[str, int],
    top: Tensor,
    identity_z: Tensor,
    caption_z: Tensor,
    scoring: dict,
    batch_size: int,
    *,
    description: str = "shortlist evidence",
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Four base components in original S_init shortlist order."""
    threshold = scoring["assignment_threshold"]
    queries = len(samples)
    width = top.shape[1]
    coverage = torch.zeros(queries, width)
    matched = torch.zeros(queries, width)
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
    components = torch.stack(
        (
            identity_z.gather(1, top),
            caption_z.gather(1, top),
            coverage,
            population_zscore(matched),
        ),
        -1,
    )
    return components, coverage, matched, assignments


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
) -> dict:
    """Sort the base head stably and preserve the full S_init tail."""
    from rcr.whoweave.coarse.membership import load_reference_membership

    settings = retrieval_settings(settings)
    if not samples or len(gallery_ids) < 2 or len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError("retrieval needs queries and a gallery of distinct images")
    samples = inference_samples(samples)
    scoring = model.scoring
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
    components, coverage, matched, assignments = shortlist_evidence(
        samples,
        ownership,
        table,
        positions,
        top,
        identity_z,
        caption_z,
        scoring,
        settings["candidate_batch_size"],
        description=description,
    )
    base = correspondence_base_scores(components, scoring["correspondence_weights"])
    if not torch.isfinite(base).all():
        raise FloatingPointError("non-finite correspondence base scores")
    rankings = rerank_shortlist(order, top, base)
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
        "reference_membership": membership,
        "assigned_target_indices": assignments,
        "grounding_statuses": [owner.status for owner in ownership],
        "score_schema_version": SCORE_SCHEMA_VERSION,
        "score_config": {"scoring": scoring},
        "timings_seconds": {
            "grounding": grounding_seconds,
            "coarse": coarse_seconds,
            "fine": perf_counter() - started - grounding_seconds - coarse_seconds,
        },
    }
