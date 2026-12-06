"""Candidate-relative Subject selector and joint two-slot decoding."""

import torch
import torch.nn.functional as F
from torch import nn


def relative_positions(boxes, heads, head_valid):
    """Geometry from BPJDet boxes normalized to the whole image.

    Columns: body center (2), body size (2), head size (2), anchor x,
    relative left-right rank and head validity. The horizontal anchor is the
    head center when the head is valid. Equal anchors share their rank.
    """
    center = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    sizes = boxes[:, 2:] - boxes[:, :2]
    head_center = (heads[:, :2] + heads[:, 2:]) * 0.5
    head_size = heads[:, 2:] - heads[:, :2]
    x = torch.where(head_valid, head_center[:, 0], center[:, 0])
    from_left = 1 + (x[:, None] > x[None, :]).sum(1)
    from_right = 1 + (x[:, None] < x[None, :]).sum(1)
    relative = (from_left - from_right) / max(len(x) - 1, 1)
    geometry = torch.cat(
        (
            center,
            sizes,
            head_size,
            x[:, None],
            relative[:, None],
            head_valid[:, None].float(),
        ),
        dim=1,
    )
    return geometry, torch.stack((from_left, from_right), 1)


def image_positions(geometry):
    """Normalize one image's BPJDet pixel geometry for selector/context cues."""
    wh = torch.tensor(geometry["image_size"]).repeat(2)
    return relative_positions(
        geometry["boxes_pixel"].float() / wh,
        geometry["head_boxes_pixel"].float() / wh,
        geometry["head_valid"],
    )


def cue_features(cues, geometry, ranks):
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


def baseline_scores(cosine, cue):
    body, head = cosine.unbind(-1)
    return 18 * (0.8 * body.mean(-1) + 0.2 * head.mean(-1)) + 1.6 * cue[..., 0]


class SelectorScorer(nn.Module):
    """Rank crops within an image with shared parameters for all Subject slots."""

    def __init__(self, residual=True):
        super().__init__()
        self.calibration = nn.Sequential(
            nn.Linear(16, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 1)
        )
        self.null = nn.Parameter(torch.tensor(1.5))
        if residual:
            self.language = nn.Linear(768, 48, bias=False)
            self.vision = nn.Linear(1536, 48, bias=False)
            self.dropout = nn.Dropout(0.15)

    def forward(self, text, visual, geometry, ranks, cues):
        """text [B,R,T,768], visual [B,P,2,768], geometry [B,P,9], cues [B,R,2]."""
        cosine = torch.einsum("brtd,bpvd->brptv", text, visual)
        # Body-only comparisons stay on the same scale when no head is available.
        body, head = cosine.unbind(-1)
        head = torch.where(geometry[:, None, :, 8, None].bool(), head, body)
        cosine = torch.stack((body, head), -1)
        cue = cue_features(cues, geometry, ranks)
        base = baseline_scores(cosine, cue)
        absolute = geometry[:, None].expand(-1, text.shape[1], -1, -1)
        inputs = torch.cat((cosine.flatten(-2) * 10, absolute, cue), -1)
        logits = base + self.calibration(inputs).squeeze(-1)
        if hasattr(self, "language"):
            language = F.normalize(self.language(self.dropout(text.mean(-2))), dim=-1)
            vision = F.normalize(self.vision(self.dropout(visual.flatten(-2))), dim=-1)
            logits = logits + 4 * torch.einsum("brd,bpd->brp", language, vision)
        return logits, self.null


def joint_decode(logits, null, valid, active):
    """MAP for two singleton slots, each with its own NULL.

    Both slots may choose NULL; a real detection is used at most once. Returns
    choices (-1 for NULL), the MAP posterior over valid joint options and a tie
    flag for the best joint score.
    """
    width = logits.shape[-1]
    nulls = null.expand(*logits.shape[:2], 1).float()
    allowed = valid[:, None] & active[..., None]
    options = torch.cat((logits.float().masked_fill(~allowed, -torch.inf), nulls), -1)
    score = options[:, 0, :, None] + options[:, 1, None, :]
    indices = torch.arange(width + 1, device=logits.device)
    same = indices[:, None].eq(indices[None]) & indices[:, None].lt(width)
    score = score.masked_fill(same, -torch.inf)
    flat = score.flatten(1)
    largest = flat.topk(min(2, flat.shape[-1]), dim=-1)
    best = largest.indices[:, 0]
    choices = torch.stack((best // (width + 1), best % (width + 1)), dim=-1)
    tie = (flat == largest.values[:, :1]).sum(-1) > 1
    log_total = flat.logsumexp(-1)
    confidence = (largest.values[:, 0] - log_total).exp()
    return choices.masked_fill(choices.eq(width), -1), confidence, tie


def selector_views(body, head):
    """Normalized body/head crop vectors in the selector's FP16 storage."""
    return torch.stack(
        [F.normalize(view.float(), dim=-1).half() for view in (body, head)], 1
    )
