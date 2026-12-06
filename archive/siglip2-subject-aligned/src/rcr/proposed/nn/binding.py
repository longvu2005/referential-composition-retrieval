"""Description- and condition-guided reads of SigLIP regions and scene patches."""

from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn

from rcr.proposed.cache.scene import SCENE_HW, SceneEvidence


def masked_mean(values, mask, dim):
    count = mask.sum(dim=dim).clamp_min(1)
    return values.masked_fill(~mask[..., None], 0).sum(dim=dim) / count[..., None]


def read_attention(attn, queries, keys, mask, *, bias=None):
    """Mask padded keys and return exact zeros for views with no evidence."""
    if not queries.shape[1] or not keys.shape[1]:
        return torch.zeros_like(queries)
    mask = mask.bool()
    present = mask.any(-1)
    # Preserve a finite row for SDPA, including on CUDA AMP.
    safe = mask | ~present[:, None]
    keys = keys.masked_fill(~mask[..., None], 0)
    if bias is None:
        output, _ = attn(
            queries, keys, keys, key_padding_mask=~safe, need_weights=False
        )
    else:
        bias = bias.to(queries.dtype).masked_fill(~safe[:, None], -torch.inf)
        output, _ = attn(
            queries,
            keys,
            keys,
            attn_mask=bias.repeat_interleave(attn.num_heads, dim=0),
            need_weights=False,
        )
    return output.masked_fill(~present[:, None, None], 0)


def box_center_size(boxes):
    low, high = boxes.split(2, dim=-1)
    return torch.cat(((low + high) * 0.5, high - low), -1)


@dataclass
class ProjectedEvidence:
    scene: Tensor
    scene_mask: Tensor
    roi: Tensor
    roi_mask: Tensor
    geometry: Tensor
    boxes: Tensor

    def index_select(self, rows):
        return ProjectedEvidence(*(getattr(self, f.name)[rows] for f in fields(self)))


class EvidenceBinding(nn.Module):
    """Read person regions first, then scene context through the same person slot."""

    def __init__(self, input_dim, dim, num_heads, dropout=0.0):
        super().__init__()
        self.scene_proj = nn.Linear(input_dim, dim)
        self.roi_proj = nn.Linear(input_dim, dim)
        self.geometry_proj = nn.Linear(9, dim)
        self.region_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.scene_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.local_norm = nn.LayerNorm(dim)
        self.output_norm = nn.LayerNorm(dim)
        self.scene_gate = nn.Linear(dim, dim)
        height, width = SCENE_HW
        ys, xs = torch.meshgrid(
            (torch.arange(height, dtype=torch.float32) + 0.5) / height,
            (torch.arange(width, dtype=torch.float32) + 0.5) / width,
            indexing="ij",
        )
        self.register_buffer(
            "patch_centers", torch.stack((xs, ys), -1).flatten(0, 1), persistent=False
        )

    def project(self, evidence: SceneEvidence) -> ProjectedEvidence:
        valid = evidence.roi_mask.any(-1)
        head_valid = valid & evidence.head_valid
        body = box_center_size(evidence.boxes.float().masked_fill(~valid[..., None], 0))
        head = box_center_size(
            evidence.heads.float().masked_fill(~head_valid[..., None], 0)
        )
        geometry = torch.cat((body, head, head_valid[..., None].float()), -1)
        return ProjectedEvidence(
            self.scene_proj(
                evidence.scene.float().masked_fill(~evidence.scene_mask[..., None], 0)
            ),
            evidence.scene_mask,
            self.roi_proj(
                evidence.roi.float().masked_fill(~evidence.roi_mask[..., None], 0)
            ),
            evidence.roi_mask,
            self.geometry_proj(geometry),
            body,
        )

    def forward(self, queries, evidence: ProjectedEvidence):
        """Bind [B,K,S,D] queries to the K person slots of one image."""
        batch, people, roles, dim = queries.shape
        if not people:
            return queries
        queries = queries + evidence.geometry[:, :, None]
        region = read_attention(
            self.region_attn,
            queries.flatten(0, 1),
            evidence.roi.flatten(0, 1),
            evidence.roi_mask.flatten(0, 1),
        ).reshape(batch, people, roles, dim)
        local = self.local_norm(queries + region)
        # Soft spatial bias retains all valid scene patches, including outside
        # the body. No unbound scene token reaches the score head.
        centers, sizes = evidence.boxes.split(2, dim=-1)
        offsets = self.patch_centers - centers[..., None, :]
        distance = (offsets / (sizes[..., None, :] + 0.25)).square().sum(-1)
        bias = -distance[:, :, None].expand(-1, -1, roles, -1).flatten(1, 2)
        scene = read_attention(
            self.scene_attn,
            local.flatten(1, 2),
            evidence.scene,
            evidence.scene_mask,
            bias=bias,
        ).reshape_as(local)
        bound = self.output_norm(local + self.scene_gate(region).sigmoid() * scene)
        return bound.masked_fill(~evidence.roi_mask.any(-1)[..., None, None], 0)
