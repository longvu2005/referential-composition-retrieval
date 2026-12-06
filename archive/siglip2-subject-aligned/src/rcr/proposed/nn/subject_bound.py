"""Verify the condition on the ordered Subject pointers and matched detections."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from rcr.proposed.nn.binding import EvidenceBinding, box_center_size, read_attention
from rcr.proposed.nn.reasoning import _directed_geometry


@dataclass
class SubjectBoundQuery:
    mentions: Tensor
    slots: Tensor
    valid: Tensor
    membership: Tensor


class SubjectBoundReasoner(nn.Module):
    """Use target appearance and scene through explicit person and relation reads."""

    def __init__(self, input_dim, text_dim, dim=256, num_heads=4, dropout=0.0):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, dim)
        self.binding = EvidenceBinding(input_dim, dim, num_heads, dropout)
        self.action = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1)
        )
        self.relation = nn.Sequential(
            nn.Linear(5 * dim + 5, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def prepare_reference(self, text, reference, membership, rows):
        tokens = self.text_proj(
            text["change"].float().masked_fill(~text["change_mask"][..., None], 0)
        )
        offsets = text["pointer_token_mask"] & text["change_mask"][:, None, :]
        slots = text["pointer_slots"]
        valid = (
            (slots >= 0)
            & offsets.any(-1)
            & text["subject_mask"].gather(1, slots.clamp_min(0))
        )
        weights = offsets.float() / offsets.sum(-1, keepdim=True).clamp_min(1)
        mentions = (weights.to(tokens.dtype) @ tokens).masked_fill(~valid[..., None], 0)
        return SubjectBoundQuery(mentions, slots, valid, membership > 0)

    def _read(self, queries, target, visible):
        """Read each mention only from the person keys allowed by its pointer."""
        batch, mentions, people = visible.shape
        dim = queries.shape[-1]
        positioned = queries[:, :, None] + target.geometry[:, None, :]
        # Use one attention row per mention/person edge. The person key mask is
        # empty on unbound edges, which therefore contribute exactly zero.
        allowed = target.roi_mask[:, None, :, :] & visible[..., None]
        regions = target.roi[:, None].expand(-1, mentions, -1, -1, -1)
        region = read_attention(
            self.binding.region_attn,
            positioned.reshape(-1, 1, dim),
            regions.flatten(0, 2),
            allowed.flatten(0, 2),
        ).reshape(batch, mentions, people, dim)
        local = self.binding.local_norm(region)
        center, size = target.boxes.split(2, -1)
        distance = (
            (self.binding.patch_centers - center[..., None, :])
            / (size[..., None, :] + 0.25)
        ).square().sum(-1)
        bias = -distance[:, None].expand(-1, mentions, -1, -1).flatten(1, 2)
        scene = read_attention(
            self.binding.scene_attn,
            (positioned + local).flatten(1, 2),
            target.scene,
            target.scene_mask,
            bias=bias,
        ).reshape_as(local)
        evidence = self.binding.output_norm(
            local + self.binding.scene_gate(local).sigmoid() * scene
        )
        return evidence.masked_fill(~visible[..., None], 0)

    def forward(self, query, target, query_rows, target_rows, matched):
        target = target.index_select(target_rows)
        if not matched.shape[1]:
            return query.mentions[query_rows].float().sum((1, 2)) * 0
        slots, active = query.slots[query_rows], query.valid[query_rows]
        mentions = query.mentions[query_rows]
        member = query.membership[query_rows]
        expected = member.gather(
            1, slots.clamp_min(0)[..., None].expand(-1, -1, member.shape[-1])
        ) & active[..., None]
        visible = expected & matched[:, None] & target.roi_mask.any(-1)[:, None]
        projected = self.binding.project(target)
        evidence = self._read(mentions, projected, visible)
        text_visual = mentions[:, :, None] * evidence
        action = self.action(torch.cat((evidence, text_visual), -1)).squeeze(-1).float()
        required = expected.sum(-1).clamp_min(1)
        action = action.masked_fill(~visible, 0).sum(-1) / required
        action = action.sum(-1) / active.sum(-1).clamp_min(1)

        boxes = (
            projected.boxes
            if target.original_boxes is None
            else box_center_size(target.original_boxes.float())
        )
        relation, has_pairs = self._relation_scores(
            mentions, evidence, boxes, slots, active, visible, required
        )
        return (action + relation) / (1 + has_pairs)

    def _relation_scores(self, mentions, evidence, boxes, slots, active, visible, required):
        left, right = torch.triu_indices(
            slots.shape[1], slots.shape[1], offset=1, device=slots.device
        )
        pairs = active[:, left] & active[:, right] & (slots[:, left] != slots[:, right])
        counts = visible.sum(-1)
        coverage = counts.float() / required
        valid = pairs & (counts[:, left] > 0) & (counts[:, right] > 0)
        # Target geometry is normalized in original image coordinates. The
        # scene read uses the separate letterbox coordinates used by its grid.
        centers = (
            boxes[:, None].masked_fill(~visible[..., None], 0).sum(2)
            / counts.clamp_min(1)[..., None]
        )
        visual = (
            evidence.float().sum(2) / counts.clamp_min(1)[..., None]
        ).to(evidence.dtype)
        a, b = visual[:, left], visual[:, right]
        directed = _directed_geometry(centers[:, left], centers[:, right])
        features = torch.cat(
            (a, b, a * b, mentions[:, left] * a, mentions[:, right] * b, directed),
            -1,
        )
        scores = self.relation(features).squeeze(-1).float()
        scores = scores.masked_fill(~valid, 0) * coverage[:, left] * coverage[:, right]
        return scores.sum(-1) / pairs.sum(-1).clamp_min(1), pairs.any(-1).int()
