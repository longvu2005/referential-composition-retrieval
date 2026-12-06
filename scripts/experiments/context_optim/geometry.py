"""Pair geometry of the two assigned target people (normalized BPJDet boxes)."""

import re

import torch

from rcr.proposed.conditions import condition

CONTACT_KINDS = {"embrace", "hold", "receive_hold", "contact", "lap", "shoulder", "interact"}
CONTACT_TEXT = re.compile(
    r"\b(?:hug\w*|embrac\w*|arms? (?:wrapped )?around|kiss\w*|cuddl\w*|"
    r"holding hands|hand in hand|shaking hands|holding (?:subject|him|her)|"
    r"(?:carr|lift)\w* (?:subject|him|her)|piggyback|on (?:subject \d's|his|her) "
    r"(?:lap|back|shoulders?)|lap of|leaning (?:on|against) subject|"
    r"from behind|hand on subject \d's|resting (?:his|her) head)\b"
)


def is_contact(public):
    parsed = condition(public)
    if parsed and any(edge.kind in CONTACT_KINDS for edge in parsed.edges):
        return True
    text = public["final_change"].casefold().replace("’", "'")
    return bool(CONTACT_TEXT.search(text))


def pair_geometry(det, images, slots):
    """[N, F] geometry features for assigned slot pairs ([N,2]) in N images."""
    starts = det.offsets[images]
    sizes = det.image_sizes[images].float()  # [N,2] (w,h)
    wh = sizes.repeat(1, 2)[:, None]
    body = det.boxes[starts[:, None] + slots].float() / wh
    head = det.head_boxes[starts[:, None] + slots].float() / wh
    valid = det.head_valid[starts[:, None] + slots]
    a, b = body[:, 0], body[:, 1]
    inter_w = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp_min(0)
    inter_h = (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp_min(0)
    inter = inter_w * inter_h
    area = (body[..., 2] - body[..., 0]) * (body[..., 3] - body[..., 1])
    iou = inter / (area.sum(-1) - inter).clamp_min(1e-6)
    overlap_min = inter / area.min(-1).values.clamp_min(1e-6)
    width = (body[..., 2] - body[..., 0]).mean(-1).clamp_min(1e-3)
    hc = (head[..., :2] + head[..., 2:]) / 2
    bc = (body[..., :2] + body[..., 2:]) / 2
    centers = torch.where(valid[..., None], hc, bc)
    hsize = torch.where(valid, (head[..., 2] - head[..., 0]), 0.25 * (body[..., 2] - body[..., 0])).mean(-1).clamp_min(1e-3)
    head_dist = (centers[:, 0] - centers[:, 1]).norm(dim=-1) / hsize
    dx = (bc[:, 0, 0] - bc[:, 1, 0]).abs() / width
    height_ratio = (body[:, 0, 3] - body[:, 0, 1]) / (body[:, 1, 3] - body[:, 1, 1]).clamp_min(1e-3)
    return {
        "iou": iou,
        "overlap_min": overlap_min,
        "neg_head_dist": -head_dist,
        "neg_dx": -dx,
        "log_height_ratio": height_ratio.clamp_min(1e-3).log(),
        "head_dy": (centers[:, 0, 1] - centers[:, 1, 1]) / hsize,
    }
