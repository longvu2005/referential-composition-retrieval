"""Public selector cues, candidate-relative scoring and two-person decoding."""

import re

import torch
import torch.nn.functional as F
from torch import nn

from rcr.common.data import sample_selection_texts

_PLURAL = re.compile(
    r"^(?:(?:a|an|the) )?(?:two|three|four|five|six|seven|eight|several|"
    r"both|pair|couple|group|family|crowd|men|women|boys|girls|children|people)\b"
)
_POSITION = re.compile(
    r"\b(?:(?P<extreme>leftmost|rightmost|far left|far right)|"
    r"(?P<ordinal>first|second|third|fourth|fifth|sixth|last)\s+from\s+(?:the\s+)?"
    r"(?P<direction>left|right)|"
    r"(?:on|at|in)\s+(?:the\s+)?(?P<region>left|right|center|centre|middle)(?!\s+of\b)"
    r"(?!\s+(?:arm|leg|hand|foot|shoulder|knee|eye|ear)\b)|"
    r"(?:in|near)\s+(?:the\s+)?(?P<center>cent(?:er|re)|middle)\s+"
    r"of\s+(?:the\s+)?(?:image|photo|picture|frame))\b"
)
_OTHER_PERSON = re.compile(
    r"\b(?:and|by|with|of|behind|beside|near|holding|hugging|carrying|touching|"
    r"next to|looking at)\s+(?:a|an|the|another|two|three)\s+"
    r"(?:\w+\s+){0,4}(?:man|woman|boy|girl|baby|person|child|people|men|women)\b"
)
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}


def selector_description(text):
    text = " ".join(text.casefold().split()).rstrip(" ,;.")
    third_party = _OTHER_PERSON.search(text)
    head = text[: third_party.start()] if third_party else text
    match = _POSITION.search(head)
    if not match:
        return (text, text), (0, 0)
    compact = " ".join((text[: match.start()] + " " + text[match.end() :]).split())
    if match["ordinal"]:
        sign = -1 if match["direction"] == "left" else 1
        num = _ORDINALS.get(match["ordinal"], -1)
        cue = (sign if num > 0 else -sign, abs(num))
    elif match["extreme"]:
        cue = (-1 if "left" in match["extreme"] else 1, 1)
    elif match["region"] in ("left", "right"):
        cue = (-1 if match["region"] == "left" else 1, 0)
    else:
        cue = (2, 0)
    return (text, compact or text), cue


def selectors(sample):
    descriptions = sample_selection_texts(sample)
    if not 1 <= len(descriptions) <= 2:
        return None
    if any(not s.strip() or _PLURAL.match(s.strip().casefold()) for s in descriptions):
        return None
    return [selector_description(s) for s in descriptions]


def relative_positions(boxes, heads, head_valid):
    """Geometry uses BPJDet boxes normalized to the whole image."""
    center = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    sizes = boxes[:, 2:] - boxes[:, :2]
    head_center = (heads[:, :2] + heads[:, 2:]) * 0.5
    head_size = heads[:, 2:] - heads[:, :2]
    x = torch.where(head_valid, head_center[:, 0], center[:, 0])
    # Equal centers share rank, independent of the detector's storage order.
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

    def __init__(self, residual=False):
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


def native_logits(text, visual, geometry, ranks, cues):
    cosine = torch.einsum("brtd,bpvd->brptv", text, visual)
    body, head = cosine.unbind(-1)
    head = torch.where(geometry[:, None, :, 8, None].bool(), head, body)
    return baseline_scores(
        torch.stack((body, head), -1), cue_features(cues, geometry, ranks)
    )


def joint_decode(logits, null, valid, active):
    """MAP for two singleton slots with a separate NULL available to each slot."""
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
