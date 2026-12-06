"""Gaze direction toward the other Subject from SigLIP 2 head crops (public 'look' claims)."""

import re

import torch

from scripts.experiments.context_optim.features import encode_texts

LOOK = re.compile(r"subject (\d+)[^,;.]{0,40}?\b(?:looking|gazing|staring|glancing)(?: down| up| over)? (?:at|towards?) (?:subject (\d+)|him|her)")
FACE = re.compile(r"subject (\d+)[^,;.]{0,30}?\b(?:facing|turned towards?|watching) (?:subject (\d+)|him|her)")
PROMPTS = ("a photo of a person looking to the right", "a photo of a person looking to the left")


def look_edges(public):
    ids = {str(s["subject_id"]): i for i, s in enumerate(public["subjects"])}
    if len(ids) != 2:
        return []
    text = public["final_change"].casefold()
    edges = []
    for rule in (LOOK, FACE):
        for m in rule.finditer(text):
            a = ids.get(m[1])
            b = ids.get(m[2]) if m[2] else (1 - a if a is not None else None)
            if a is not None and b is not None and a != b and (a, b) not in edges:
                edges.append((a, b))
    return edges


def gaze_cues(det, head, valid, images, slots, edges):
    vectors = encode_texts(set(PROMPTS))
    direction = vectors[PROMPTS[0]] - vectors[PROMPTS[1]]
    starts = det.offsets[images]
    flat = starts[:, None] + slots
    wh = det.image_sizes[images].float().repeat(1, 2)[:, None]
    boxes = det.boxes[flat].float() / wh
    x = (boxes[..., 0] + boxes[..., 2]) / 2
    read = head[flat] @ direction  # >0 looking right (image coords)
    read = torch.where(valid[flat], read, torch.zeros_like(read))
    out = []
    for order in (0, 1):
        col = torch.zeros(len(images))
        for a, b in edges:
            if order:
                a, b = b, a
            side = torch.sign(x[:, b] - x[:, a])
            col += side * read[:, a] * 10
        out.append(col / max(len(edges), 1))
    return torch.stack(out, 1)
