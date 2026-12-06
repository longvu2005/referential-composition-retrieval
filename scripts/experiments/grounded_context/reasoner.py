"""Read ordered local appearance and spatial relations from two matched people."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from conditions import EDGE_TYPES
from selector_model import cue_features, relative_positions
from torch import nn

FEATURES = (
    "body",
    "head",
    "local_scene_delta",
    "role_margin",
    "horizontal",
    "position",
)
EDGE_DIM = 7


@dataclass
class PairVisual:
    body: torch.Tensor
    head: torch.Tensor
    scene: torch.Tensor
    geometry: torch.Tensor
    rank: torch.Tensor

    def flipped(self):
        return PairVisual(
            self.body.flip(1),
            self.head.flip(1),
            self.scene,
            self.geometry.flip(1),
            self.rank.flip(1),
        )

    def blank(self):
        return PairVisual(
            *(
                torch.zeros_like(view)
                for view in (
                    self.body,
                    self.head,
                    self.scene,
                    self.geometry,
                    self.rank,
                )
            )
        )


class PairVisuals:
    def __init__(self, archive, scene):
        detector = archive.det
        self.offsets = detector.offsets
        self.body = F.normalize(archive.crop["body"].float(), dim=1)
        self.head = F.normalize(archive.crop["head"].float(), dim=1)
        self.scene = F.normalize(scene.float(), dim=1)
        self.geometry, self.ranks = [], []
        for i in range(len(detector.image_ids)):
            row = detector.load_geometry(i)
            wh = torch.tensor(row["image_size"]).repeat(2)
            coords, ranks = relative_positions(
                row["boxes_pixel"].float() / wh,
                row["head_boxes_pixel"].float() / wh,
                row["head_valid"],
            )
            self.geometry.append(coords)
            self.ranks.append(ranks)
        self.geometry = torch.cat(self.geometry)
        self.ranks = torch.cat(self.ranks)

    def gather(self, images, slots):
        counts = self.offsets.diff()[images, None]
        if slots.shape != (len(images), 2) or (slots.lt(0) | (slots >= counts)).any():
            raise ValueError("Reasoner requires two valid ordered BPJDet slots")
        index = self.offsets[images, None] + slots.long()
        return PairVisual(
            self.body[index],
            self.head[index],
            self.scene[images],
            self.geometry[index],
            self.ranks[index],
        )


def geometry_between(geometry, actor, other):
    a, b = geometry[:, actor], geometry[:, other]
    # Head centers are stronger x anchors for seated or leaning people.
    dx = a[:, 6] - b[:, 6]
    dy = a[:, 1] - b[:, 1]
    person_width = ((a[:, 2] + b[:, 2]) * 0.5).clamp_min(0.03)
    person_height = ((a[:, 3] + b[:, 3]) * 0.5).clamp_min(0.06)
    size_ratio = (
        a[:, 2:4].prod(-1).clamp_min(0.0001).log()
        - b[:, 2:4].prod(-1).clamp_min(0.0001).log()
    ).tanh()
    x_over_width, y_over_height = (
        (dx / person_width).tanh(),
        (dy / person_height).tanh(),
    )
    close = 1 - (x_over_width.abs() + y_over_height.abs()) * 0.5
    return dx, torch.stack(
        (
            x_over_width,
            y_over_height,
            size_ratio,
            x_over_width.abs(),
            y_over_height.abs(),
            close,
            a[:, 8] * b[:, 8],
        ),
        -1,
    )


def features(text_bank, claim, visuals):
    vectors = text_bank[claim["text"]].float()
    included = vectors.norm(dim=-1).gt(0)
    active = included.sum().clamp_min(1)
    body = torch.einsum("bpd,sd->bsp", visuals.body, vectors)
    head = torch.einsum("bpd,sd->bsp", visuals.head, vectors)
    head = torch.where(visuals.geometry[:, None, :, 8].bool(), head, body)
    diagonal = body.diagonal(dim1=1, dim2=2).sum(-1) / active
    head_diagonal = head.diagonal(dim1=1, dim2=2).sum(-1) / active
    scene = (visuals.scene @ vectors.T).sum(-1) / active
    cross = (body[:, 0, 1] + body[:, 1, 0]) / active
    spatial = visuals.geometry.new_tensor(claim["spatial"], dtype=torch.long)
    cue = cue_features(
        spatial[None].expand(len(body), -1, -1), visuals.geometry, visuals.rank
    )[..., 0].diagonal(dim1=1, dim2=2)
    position = cue.sum(-1) / spatial[:, 0].ne(0).sum().clamp_min(1)
    position = position.masked_fill(visuals.geometry.abs().sum((1, 2)) == 0, 0)
    horizontal = body.new_zeros(len(body))
    geometric = body.new_zeros(len(body), len(EDGE_TYPES), EDGE_DIM)
    counts = [0] * len(EDGE_TYPES)
    used_horizontal = 0
    for edge in claim["edges"]:
        dx, pair = geometry_between(visuals.geometry, edge["actor"], edge["other"])
        kind = edge["kind"]
        if kind == "horizontal":
            horizontal += (edge["sign"] * dx / 0.035).tanh()
            used_horizontal += 1
        else:
            key = EDGE_TYPES.index(kind)
            assert kind != "horizontal"
            geometric[:, key] += pair
            counts[key] += 1
    horizontal /= max(used_horizontal, 1)
    geometric /= geometric.new_tensor(counts).clamp_min(1)[None, :, None]
    geometric = geometric.masked_fill(
        (visuals.geometry.abs().sum((1, 2)) == 0)[:, None, None], 0
    )
    local = torch.stack(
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
    return torch.cat((local, geometric.flatten(1)), dim=-1)


def fixed_scores(values, arm):
    body, head, delta, margin, horizontal, position = values[:, : len(FEATURES)].unbind(
        -1
    )
    local = 0.85 * body + 0.15 * head
    if arm == "native":
        return local
    if arm == "spatial":
        return horizontal + 0.35 * position
    if arm == "contrast":
        return 0.3 * delta + 0.7 * margin
    if arm == "hybrid":
        return (
            0.65 * local
            + 0.35 * delta
            + 0.5 * margin
            + 1.1 * horizontal
            + 0.3 * position
        )
    raise ValueError(f"Unknown fixed context arm {arm}")


class LearnedReasoner(nn.Module):
    """Learn the importance of bound visual and predicate-specific geometry cues."""

    def __init__(self):
        super().__init__()
        width = len(FEATURES) + len(EDGE_TYPES) * EDGE_DIM
        self.reweight = nn.Linear(width, 1, bias=False)
        self.interaction = nn.Sequential(
            nn.Linear(width, 32, bias=False),
            nn.Tanh(),
            nn.Dropout(0.12),
            nn.Linear(32, 1, bias=False),
        )
        nn.init.zeros_(self.reweight.weight)
        nn.init.zeros_(self.interaction[-1].weight)

    def forward(self, values):
        residual = self.reweight(values) + self.interaction(values)
        return fixed_scores(values, "hybrid") + residual.squeeze(-1)
