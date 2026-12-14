"""Stable identity/caption retrieval over the non-self gallery."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from rcr.common.data import inference_samples
from rcr.whoweave import PUBLIC_TEXT_POLICY
from rcr.whoweave.coarse.conditions import caption_prompt
from rcr.whoweave.coarse.contracts import SCORE_SCHEMA_VERSION
from rcr.whoweave.coarse.identity import crop_representation, identity_similarity
from rcr.whoweave.coarse.scores import (
    gallery_identity_score,
    gallery_population_zscore,
    subject_weights,
)

if TYPE_CHECKING:
    from rcr.whoweave.coarse.membership import ReferenceMembership
    from rcr.whoweave.coarse.model import CoarseRetrievalModel
    from rcr.whoweave.features.encoders import PooledTextCache
    from rcr.whoweave.features.store import GalleryCache


@dataclass
class IdentityTable:
    """Identity representation of every split-gallery detection, kept on one device."""

    values: torch.Tensor  # [N, 2*256+1]
    image: torch.Tensor  # [N] gallery position of each detection
    start: torch.Tensor  # [G] first row of each gallery image
    count: torch.Tensor  # [G]


def identity_table(
    cache: GalleryCache,
    gallery: Tensor,
    weights: tuple[Tensor, Tensor],
    device: str | torch.device,
) -> IdentityTable:
    """Project gallery crops once into a packed identity table."""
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
    reference_sets: list[ReferenceMembership],
    table: IdentityTable,
    positions: dict[str, int],
    captions: Tensor,
    images: Tensor,
    device: str | torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Population z-scored identity affinity and caption cosine over the gallery."""
    gallery_size = len(table.count)
    eligible = torch.ones(len(samples), gallery_size, dtype=torch.bool)
    query_positions = torch.tensor(
        [positions[row["query_image_id"]] for row in samples]
    )
    eligible[torch.arange(len(samples)), query_positions] = False
    image_index = table.image.to(device)
    rows = []
    for owner, position in zip(reference_sets, query_positions.tolist(), strict=True):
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
    """Stable identity/caption ranking and its Top-K prefix, excluding self."""
    score = weights[0] * identity + weights[1] * caption
    score.masked_fill_(torch.isneginf(identity), -torch.inf)
    # The self image is -inf and last; gallery order resolves ties.
    order = score.argsort(dim=1, descending=True, stable=True)[:, :-1]
    return order, order[:, : min(shortlist_size, order.shape[1])].contiguous()


def retrieve_rankings(
    samples: list[dict],
    cache: GalleryCache,
    model: CoarseRetrievalModel,
    prompts: PooledTextCache,
    device: str | torch.device,
    *,
    gallery_ids: list[str],
    reference_sets: list[ReferenceMembership] | None = None,
) -> dict:
    """Return the full S_init order and its unmodified prefix."""
    from rcr.whoweave.coarse.membership import load_reference_membership

    if not samples or len(gallery_ids) < 2 or len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError("retrieval needs queries and a gallery of distinct images")
    samples = inference_samples(samples)
    scoring = model.scoring
    started = perf_counter()
    positions = {image: i for i, image in enumerate(gallery_ids)}
    gallery = torch.tensor([cache.by_id[image] for image in gallery_ids])
    references = [cache.by_id[row["query_image_id"]] for row in samples]
    cache.require(gallery, references)
    if reference_sets is None:
        reference_sets = load_reference_membership(samples, cache, model.memberships)
    grounding_seconds = perf_counter() - started
    table = identity_table(cache, gallery, model.identity_weights, device)
    captions = prompts.get([caption_prompt(row) for row in samples])
    identity_z, caption_z, _ = initial_retrieval_components(
        samples,
        reference_sets,
        table,
        positions,
        captions,
        cache.global_features(gallery),
        device,
    )
    order, top = initial_retrieval_order(
        identity_z, caption_z, scoring["initial_weights"], scoring["shortlist_size"]
    )
    top_caption = caption_z.gather(1, top)
    if (
        not torch.isfinite(top_caption).all()
        or not torch.isfinite(identity_z.gather(1, top)).all()
    ):
        raise FloatingPointError("non-finite initial shortlist features")
    coarse_seconds = perf_counter() - started - grounding_seconds
    subjects = max(len(row["subjects"]) for row in samples)
    people = max(1, max(owner.membership.shape[-1] for owner in reference_sets))
    membership = torch.zeros(len(samples), subjects, people)
    for i, owner in enumerate(reference_sets):
        s, k = owner.membership.shape
        membership[i, :s, :k] = owner.membership
    return {
        "sample_ids": [row["sample_id"] for row in samples],
        "gallery_ids": list(gallery_ids),
        "query_image_indices": torch.tensor(
            [positions[row["query_image_id"]] for row in samples]
        ),
        "rankings": order.int(),
        "z_caption": top_caption,
        "initial_z_id": identity_z.gather(1, top),
        "shortlist_indices": top.int(),
        "reference_membership": membership,
        "grounding_statuses": [owner.status for owner in reference_sets],
        "score_schema_version": SCORE_SCHEMA_VERSION,
        "score_config": {"scoring": scoring, "text_policy": PUBLIC_TEXT_POLICY},
        "timings_seconds": {
            "grounding": grounding_seconds,
            "coarse": coarse_seconds,
        },
    }
