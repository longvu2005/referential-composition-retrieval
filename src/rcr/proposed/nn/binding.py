"""Reference-conditioned evidence binding for grounding and reasoning."""

import torch
from torch import Tensor, nn


class EvidenceBinding(nn.Module):
    """Bind reference-conditioned scene evidence to person candidates."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        geo_dim: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads

        self.ref_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.person_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

        self.norm_f = nn.LayerNorm(dim)
        self.norm_p = nn.LayerNorm(dim)
        self.geo = nn.Sequential(
            nn.Linear(4, geo_dim),
            nn.ReLU(),
            nn.Linear(geo_dim, num_heads),
        )

    def forward(
        self,
        scene: Tensor,
        persons: Tensor,
        boxes: Tensor,
        reference: Tensor,
        patch_hw: tuple[int, int],
        reference_mask: Tensor | None = None,
        reference_key_bias: Tensor | None = None,
    ) -> Tensor:
        """scene [B,P,D], persons [B,K,D], boxes [B,K,4], reference [B,L,D]."""

        # Apply membership priors to reference keys; CLS keeps empty queries valid.
        attn_mask = None
        if reference_key_bias is not None or reference_mask is not None:
            prior = (
                torch.zeros(
                    reference.shape[:2], device=reference.device, dtype=reference.dtype
                )
                if reference_key_bias is None
                else reference_key_bias
            )
            if reference_mask is not None:
                prior = prior.masked_fill(~reference_mask.bool(), -torch.inf)
            attn_mask = prior[:, None, :].expand(-1, scene.shape[1], -1)
            attn_mask = attn_mask.repeat_interleave(self.num_heads, dim=0)

        update, _ = self.ref_attn(
            scene,
            reference,
            reference,
            attn_mask=attn_mask,
            need_weights=False,
        )
        scene = self.norm_f(scene + self.dropout(update))

        if persons.shape[1] == 0:
            return persons

        return self.read_scene(persons, scene, self._geo_bias(boxes, patch_hw))

    def read_scene(self, persons: Tensor, scene: Tensor, bias: Tensor) -> Tensor:
        # Geometry offsets can overflow FP16 attention; compute this region in FP32.
        with torch.autocast(persons.device.type, enabled=False):
            update, _ = self.person_attn(
                persons.float(),
                scene.float(),
                scene.float(),
                attn_mask=bias,
                need_weights=False,
            )
        return self.norm_p(persons + self.dropout(update))

    def local_patch_bias(self, boxes: Tensor, patch_hw: tuple[int, int]) -> Tensor:
        """Geometric bias within the footprint of each box and its one-patch ring."""
        height, width = patch_hw
        cells = torch.arange(height * width, device=boxes.device)
        cols, rows = cells % width, cells // width
        low, high = boxes.float().clamp(0, 1).split(2, dim=-1)
        high = torch.maximum(low, high)  # Empty/padded boxes still have finite support.
        xmin, ymin = low.unbind(-1)
        xmax, ymax = high.unbind(-1)
        local = (
            (cols >= (xmin * width).floor()[..., None] - 1)
            & (cols <= (xmax * width).ceil()[..., None])
            & (rows >= (ymin * height).floor()[..., None] - 1)
            & (rows <= (ymax * height).ceil()[..., None])
        )
        bias = self._geo_bias(boxes, patch_hw).unflatten(
            0, (len(boxes), self.num_heads)
        )
        return bias.masked_fill(~local[:, None], -torch.inf)

    def _geo_bias(self, boxes: Tensor, patch_hw: tuple[int, int]) -> Tensor:
        """Return additive geometry bias [B*H, K, P] for normalized xyxy boxes."""

        # Degenerate boxes receive neutral geometry; valid small boxes retain
        # their offsets under FP32 attention.
        with torch.autocast(boxes.device.type, enabled=False):
            boxes = boxes.float()
            hp, wp = patch_hw
            assert hp * wp > 0

            y = (torch.arange(hp, device=boxes.device, dtype=boxes.dtype) + 0.5) / hp
            x = (torch.arange(wp, device=boxes.device, dtype=boxes.dtype) + 0.5) / wp
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            patches = torch.stack((xx, yy), dim=-1).reshape(-1, 2)

            valid = (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1])
            neutral = boxes.new_tensor([0.0, 0.0, 1.0, 1.0])
            boxes = torch.where(valid[..., None], boxes, neutral)
            x1, y1, x2, y2 = boxes.unbind(-1)
            w = (x2 - x1).clamp_min(1e-6)
            h = (y2 - y1).clamp_min(1e-6)
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            dx = (patches[:, 0] - cx[..., None]) / w[..., None]
            dy = (patches[:, 1] - cy[..., None]) / h[..., None]
            dw = torch.log(w)[..., None].expand_as(dx)
            dh = torch.log(h)[..., None].expand_as(dy)

            bias = self.geo(torch.stack((dx, dy, dw, dh), dim=-1))
            bias = bias.masked_fill(~valid[..., None, None], 0)
            bias = bias.permute(0, 3, 1, 2)
            b, h, k, p = bias.shape
            return bias.reshape(b * h, k, p)
