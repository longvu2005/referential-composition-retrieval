"""Left/right facing read from mirror-antisymmetric SigLIP 2 views.

For a view v and its horizontal mirror m, d = e(v) - e(m) changes sign under
mirroring, so any linear read w.d is a left/right facing score with no
mirror-symmetric content. The direction w is the leading principal axis of d
over all planned heads (or bodies); its sign is fixed once on reviewed TRAIN
look positives, whose actor faces the other Subject.
"""

import json
import re

import torch
import torch.nn.functional as F

from scripts.experiments.context_optim.common import OUT, load_torch
from scripts.experiments.context_optim.gaze import look_edges


class MirrorBank:
    def __init__(self, name="mirror-views.pt"):
        saved = load_torch(OUT / "regions" / name)
        plan = json.loads((OUT / "regions/plan-mirror.json").read_text())
        v = F.normalize(saved["vectors"].float(), dim=-1)
        self.head = v[:, 0] - v[:, 1]
        self.body = v[:, 2] - v[:, 3]
        self.valid = torch.tensor([r["head_valid"] for r in plan["rows"]])
        self.index = {tuple(r["key"]): k for k, r in enumerate(plan["rows"])}

    def rows(self, kind, image, slots):
        return [self.index[(kind, image, int(s))] for s in slots]


def principal_axis(d, valid):
    x = d[valid]
    x = x - x.mean(0, keepdim=True)
    _, _, v = torch.linalg.svd(x, full_matrices=False)
    return v[0]


FACING_TEXT = re.compile(r"\bfacing each other\b|\bface each other\b")


def facing_edges(public):
    """Directed (actor, other) facing claims: look/face edges plus mutual facing."""
    edges = list(look_edges(public))
    if FACING_TEXT.search(public["final_change"].casefold()):
        for e in ((0, 1), (1, 0)):
            if e not in edges:
                edges.append(e)
    return edges


def facing_columns(cohort, bank, axis, sign, view="head"):
    """[Q, M, 2] facing agreement for parsed look/facing claims, both crop orders."""
    out = cohort.output
    x = torch.zeros(out["base_scores"].shape + (2,))
    det = cohort.det
    d_all = bank.head if view == "head" else bank.body
    read = (d_all @ axis) * sign
    if view == "head":
        read = torch.where(bank.valid, read, torch.zeros_like(read))
    for i, public in enumerate(cohort.public):
        edges = facing_edges(public)
        if not edges:
            continue
        ids = cohort.context[i].nonzero().flatten()
        if not len(ids):
            continue
        images = cohort.images(i, ids)
        slots = out["target_slots"][i][ids].long()
        starts = det.offsets[images]
        boxes = det.boxes[starts[:, None] + slots].float()
        centre = (
            (boxes[..., 0] + boxes[..., 2])
            / 2
            / det.image_sizes[images, 0].float()[:, None]
        )
        rows = torch.tensor(
            [
                [bank.index[("eval-person", int(im), int(s))] for s in pair]
                for im, pair in zip(images, slots, strict=True)
            ]
        )
        r = read[
            rows
        ]  # [n, 2] facing read of each assigned person (positive = image right)
        for order in (0, 1):
            col = torch.zeros(len(ids))
            for a, b in edges:
                if order:
                    a, b = 1 - a, 1 - b
                col += torch.sign(centre[:, b] - centre[:, a]) * r[:, a]
            x[i, ids, order] = col / len(edges)
    return x


ROLE_LOOK = re.compile(
    r"\b(?:looking|looks|gazing|gazes|staring|stares|glancing|glances|facing|faces|"
    r"watching|watches|turned|turning)\b(?:\s+\w+){0,2}?\s+(?:at|towards?|to)?\s*"
    r"(?:another person|him|her|them)\b"
    r"(?!\s+(?:left|right)\b)"
)


def role_facing_edges(public):
    """Facing claims read from role clauses, so the grammatical subject is the actor."""
    from scripts.experiments.context_optim.clauses import role_clauses

    roles = role_clauses(public)
    if roles is None:
        return []
    edges = []
    for slot, text in enumerate(roles.raw):
        if ROLE_LOOK.search(text):
            edges.append((slot, 1 - slot))
    if FACING_TEXT.search(public["final_change"].casefold()):
        for e in ((0, 1), (1, 0)):
            if e not in edges:
                edges.append(e)
    return edges
