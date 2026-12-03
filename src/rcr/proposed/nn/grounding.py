"""Ground selection text to query person candidates."""

import torch
from torch import Tensor, nn

from rcr.proposed.nn.binding import EvidenceBinding


class SubjectGrounding(nn.Module):
    """Predict one logit for every subject-person pair."""

    def __init__(self, binding: EvidenceBinding, dim: int) -> None:
        super().__init__()
        self.binding = binding
        self.box_proj = nn.Linear(4, dim, bias=False)
        self.score = nn.Linear(dim, 1)

    def forward(
        self,
        scene: Tensor,
        persons: Tensor,
        boxes: Tensor,
        selections: Tensor,
        patch_hw: tuple[int, int],
        selection_mask: Tensor | None = None,
    ) -> Tensor:
        """Return logits [B,S,K] from selections [B,S,L,D]."""

        b, s, length, d = selections.shape
        p = scene.shape[1]
        k = persons.shape[1]
        if k == 0:
            return self.score(persons).squeeze(-1)[:, None].expand(-1, s, -1)

        low, high = boxes[..., :2], boxes[..., 2:]
        geometry = torch.cat(((low + high) * 0.5, high - low), dim=-1)
        persons = persons + self.box_proj(geometry)
        bias = self.binding.local_patch_bias(boxes, patch_hw)
        bias = bias[:, None].expand(-1, s, -1, -1, -1).reshape(-1, k, p)
        scene = scene[:, None].expand(-1, s, -1, -1).reshape(b * s, p, d)
        persons = persons[:, None].expand(-1, s, -1, -1).reshape(b * s, k, d)
        selections = selections.reshape(b * s, length, d)
        if selection_mask is not None:
            selection_mask = selection_mask.reshape(b * s, length)
            selections = selections.masked_fill(~selection_mask[..., None], 0)
            empty = ~selection_mask.any(-1)
            selection_mask = selection_mask.clone()
            selection_mask[:, 0] |= empty

        update, _ = self.binding.ref_attn(
            persons,
            selections,
            selections,
            key_padding_mask=None if selection_mask is None else ~selection_mask,
            need_weights=False,
        )
        described = self.binding.norm_f(persons + self.binding.dropout(update))
        bound = self.binding.read_scene(described, scene, bias).reshape(b, s, k, d)
        return self.score(bound).squeeze(-1)
