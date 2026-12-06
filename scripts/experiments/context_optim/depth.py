"""Front/behind cues for parsed depth edges from BPJDet geometry."""

import re

import torch

from rcr.proposed.conditions import condition

DEPTH_TEXT = re.compile(r"subject (\d+)[^,;.]{0,60}?\b(behind|in front of)\b[^,;.]{0,12}?subject (\d+)")


def depth_edges(public):
    """(actor, other, sign) with sign +1 when actor is behind other."""
    parsed = condition(public)
    ids = {str(s["subject_id"]): i for i, s in enumerate(public["subjects"])}
    edges = []
    if parsed:
        for e in parsed.edges:
            if e.kind in ("behind", "front"):
                edges.append((e.actor, e.other, 1 if e.kind == "behind" else -1))
    if not edges:
        text = public["final_change"].casefold()
        for m in DEPTH_TEXT.finditer(text):
            a, b = ids.get(m[1]), ids.get(m[3])
            if a is not None and b is not None and a != b:
                edges.append((a, b, 1 if m[2] == "behind" else -1))
    return edges


def depth_cues(det, images, slots, edges):
    """[n, 4] cues that grow when the stated depth order holds, plus swapped order."""
    starts = det.offsets[images]
    wh = det.image_sizes[images].float().repeat(1, 2)[:, None]
    body = det.boxes[starts[:, None] + slots].float() / wh
    head = det.head_boxes[starts[:, None] + slots].float() / wh
    valid = det.head_valid[starts[:, None] + slots]
    height = (body[..., 3] - body[..., 1]).clamp_min(1e-3)
    head_y = torch.where(valid, (head[..., 1] + head[..., 3]) / 2, body[..., 1] + 0.1 * height)
    head_h = torch.where(valid, head[..., 3] - head[..., 1], 0.15 * height).clamp_min(1e-3)
    out = []
    for order in (0, 1):
        cols = torch.zeros(len(images), 4)
        for a, b, sign in edges:
            if order:
                a, b = b, a
            scale = (head_h[:, a] + head_h[:, b]) / 2
            higher = (head_y[:, b] - head_y[:, a]) / scale  # actor head higher
            feet = (body[:, b, 3] - body[:, a, 3]) / height.mean(-1)  # actor feet higher
            smaller = (head_h[:, b] / head_h[:, a]).log()  # actor head smaller
            inter_w = (torch.minimum(body[:, a, 2], body[:, b, 2]) - torch.maximum(body[:, a, 0], body[:, b, 0])).clamp_min(0)
            overlap = inter_w / (body[:, a, 2] - body[:, a, 0]).clamp_min(1e-3)
            cols += sign * torch.stack((higher, feet, smaller, overlap * 0), -1)
            cols[:, 3] += overlap
        out.append(cols / max(len(edges), 1))
    return torch.stack(out, 1)
