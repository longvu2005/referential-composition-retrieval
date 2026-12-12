"""Compute Bound Hybrid Context context scores from ordered target crops, image globals
and box
geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from rcr.whoweave.coarse.contracts import (
    HORIZONTAL_SCALE,
    HYBRID_WEIGHTS,
    LOCAL_BODY_WEIGHT,
    LOCAL_HEAD_WEIGHT,
)

FEATURES = (
    "body",
    "head",
    "local_scene_delta",
    "role_margin",
    "horizontal",
    "position",
)


def cue_features(cues: Tensor, geometry: Tensor, ranks: Tensor) -> Tensor:
    """Bound Hybrid Context positional cues [N, S, K, 3] from boxes and left/right
    ranks.
    """
    x = geometry[:, None, :, 6]
    side, ordinal = cues.unbind(-1)
    signed_rank = side[..., None] * geometry[:, None, :, 7]
    signed_x = side[..., None] * (x - 0.5) * 2
    center = 1 - 4 * (x - 0.5).abs()
    order = torch.where(side[..., None] < 0, ranks[:, None, :, 0], ranks[:, None, :, 1])
    penalty = (order - ordinal[..., None]).abs().clamp_max(4).float()
    explicit = torch.where(
        ordinal[..., None] > 0, 1 - penalty, (signed_rank + signed_x) * 0.5
    )
    explicit = torch.where(side[..., None] == 2, center, explicit)
    return torch.stack((explicit, signed_rank.clamp(-1, 1), signed_x.clamp(-1, 1)), -1)


@dataclass
class MatchedPairFeatures:
    """Native evidence of ordered target pairs: [N, 2, ...] per person view."""

    body: torch.Tensor
    head: torch.Tensor
    scene: torch.Tensor
    geometry: torch.Tensor
    rank: torch.Tensor

    def flipped(self) -> MatchedPairFeatures:
        """Exchange the two target slots; text, scene and candidate stay fixed."""
        return MatchedPairFeatures(
            self.body.flip(1),
            self.head.flip(1),
            self.scene,
            self.geometry.flip(1),
            self.rank.flip(1),
        )


def matched_pair_features(
    body: Tensor, head: Tensor, scene: Tensor, geometry: Tensor, rank: Tensor
) -> MatchedPairFeatures:
    """Normalize the person views and the global scene vector (FP16 scene bank)."""
    return MatchedPairFeatures(
        F.normalize(body.float(), dim=-1),
        F.normalize(head.float(), dim=-1),
        F.normalize(scene.half().float(), dim=-1),
        geometry.float(),
        rank.long(),
    )


def context_features(
    vectors: Tensor,
    spatial: tuple[tuple[int, int], ...],
    edges: list[tuple[int, int, str, int]],
    visuals: MatchedPairFeatures,
) -> Tensor:
    """Six Bound Hybrid Context inputs per candidate.

    ``vectors`` [2,768] are the native role prompts (zero for an empty clause),
    ``spatial`` the per-role (side, ordinal) cues and ``edges`` the parsed
    relations as (actor, other, kind, sign).
    """
    vectors = vectors.float()
    included = vectors.norm(dim=-1).gt(0)
    active = included.sum().clamp_min(1)
    body = torch.einsum("bpd,sd->bsp", visuals.body, vectors)
    head = torch.einsum("bpd,sd->bsp", visuals.head, vectors)
    head = torch.where(visuals.geometry[:, None, :, 8].bool(), head, body)
    diagonal = body.diagonal(dim1=1, dim2=2).sum(-1) / active
    head_diagonal = head.diagonal(dim1=1, dim2=2).sum(-1) / active
    scene = (visuals.scene @ vectors.T).sum(-1) / active
    cross = (body[:, 0, 1] + body[:, 1, 0]) / active
    spatial = visuals.geometry.new_tensor(spatial, dtype=torch.long)
    cue = cue_features(
        spatial[None].expand(len(body), -1, -1), visuals.geometry, visuals.rank
    )[..., 0].diagonal(dim1=1, dim2=2)
    position = cue.sum(-1) / spatial[:, 0].ne(0).sum().clamp_min(1)
    position = position.masked_fill(visuals.geometry.abs().sum((1, 2)) == 0, 0)
    horizontal = body.new_zeros(len(body))
    used = 0
    for actor, other, kind, sign in edges:
        if kind != "horizontal":
            continue
        # Head centers are the horizontal anchors for seated or leaning people.
        dx = visuals.geometry[:, actor, 6] - visuals.geometry[:, other, 6]
        horizontal += (sign * dx / HORIZONTAL_SCALE).tanh()
        used += 1
    horizontal /= max(used, 1)
    return torch.stack(
        (
            diagonal * 10,
            head_diagonal * 10,
            (diagonal - scene) * 10,
            (diagonal - cross) * 10,
            horizontal,
            position,
        ),
        -1,
    )


def hybrid_context_scores(values: Tensor) -> Tensor:
    """Combine six Bound Hybrid Context channels [N, 6] into H_bound or H_swap [N]."""
    body, head, delta, margin, horizontal, position = values[:, : len(FEATURES)].unbind(
        -1
    )
    local = LOCAL_BODY_WEIGHT * body + LOCAL_HEAD_WEIGHT * head
    return (
        HYBRID_WEIGHTS["local"] * local
        + HYBRID_WEIGHTS["local_scene_delta"] * delta
        + HYBRID_WEIGHTS["role_margin"] * margin
        + HYBRID_WEIGHTS["horizontal"] * horizontal
        + HYBRID_WEIGHTS["position"] * position
    )


def bound_swapped_context_scores(
    vectors: Tensor,
    spatial: tuple[tuple[int, int], ...],
    edges: list[tuple[int, int, str, int]],
    visuals: MatchedPairFeatures,
) -> tuple[Tensor, Tensor]:
    """Return H_bound and H_swap for the same crops with the target slots exchanged."""
    bound = hybrid_context_scores(context_features(vectors, spatial, edges, visuals))
    swapped = hybrid_context_scores(
        context_features(vectors, spatial, edges, visuals.flipped())
    )
    return bound, swapped
