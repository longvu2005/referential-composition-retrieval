"""Per-Subject clause reads on wider person views of the assigned targets."""

import json

import torch
import torch.nn.functional as F

from rcr.proposed.conditions import condition
from scripts.experiments.context_optim.common import OUT, crops, detections, load_torch
from scripts.experiments.context_optim.features import encode_texts
from scripts.experiments.context_optim.model import standardize

NAMES = ("wide_clause", "upper_clause", "wide_minus_body", "upper_minus_body", "wide_role_margin")


class PersonBank:
    def __init__(self):
        saved = load_torch(OUT / "regions/person-views.pt")
        rows = json.loads((OUT / "regions/plan-person-thumb.json").read_text())["rows"]
        self.views = F.normalize(saved["vectors"].float(), dim=-1)
        self.index = {(r["image"], r["slots"][0]): k for k, r in enumerate(rows)}
        self.det = detections()
        self.body = F.normalize(crops().body.float(), dim=-1)


def production_prompts(public):
    parsed = condition(public)
    return parsed.prompts if parsed is not None and any(parsed.prompts) else None


def person_columns(cohort, bank, prompt_fn=production_prompts):
    out = cohort.output
    x = torch.zeros((*out["base_scores"].shape, 2, len(NAMES)))
    prompts = {}
    for i, public in enumerate(cohort.public):
        pair = prompt_fn(public)
        if pair is not None and any(pair):
            prompts[i] = pair
    vectors = encode_texts({p for pair in prompts.values() for p in pair if p})
    for i, pair in prompts.items():
        ids = cohort.context[i].nonzero().flatten()
        if not len(ids):
            continue
        images = cohort.images(i, ids)
        slots = out["target_slots"][i][ids].long()
        rows = torch.tensor(
            [[bank.index[(int(im), int(s))] for s in sl] for im, sl in zip(images, slots, strict=True)]
        )
        views = bank.views[rows]  # [n, 2 people, 2 views, D]
        body = bank.body[bank.det.offsets[images, None] + slots]  # [n, 2, D]
        text = torch.stack([vectors[p] for p in pair])  # [2, D]
        active = text.norm(dim=-1).gt(0)
        count = active.sum().clamp_min(1)
        for order in (0, 1):
            v = views if order == 0 else views.flip(1)
            b = body if order == 0 else body.flip(1)
            wide = torch.einsum("npd,pd->np", v[:, :, 0], text).sum(-1) / count
            upper = torch.einsum("npd,pd->np", v[:, :, 1], text).sum(-1) / count
            tight = torch.einsum("npd,pd->np", b, text).sum(-1) / count
            cross = torch.einsum("npd,pd->np", v.flip(1)[:, :, 0], text).sum(-1) / count
            cols = (wide, upper, wide - tight, upper - tight, wide - cross)
            x[i, ids, order] = torch.stack(cols, -1) * 10
    return x


def person_z(cohort, bank, prompt_fn=production_prompts):
    """Standardize within each query's support with bound-order statistics."""
    return standardize(person_columns(cohort, bank, prompt_fn), cohort.context)
