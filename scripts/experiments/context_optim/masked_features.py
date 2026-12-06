"""Features from MAP-head pooling restricted to region patches of the full thumbnail."""

import json

import torch
import torch.nn.functional as F

from rcr.proposed.conditions import condition
from scripts.experiments.context_optim.common import OUT, crops, detections, load_torch
from scripts.experiments.context_optim.features import encode_texts
from scripts.experiments.context_optim.model import standardize
from scripts.experiments.context_optim.region_text import region_prompts

NAMES = ("m_union_caption", "m_union_minus_full", "m_person_clause", "m_person_minus_crop", "m_person_margin")


class MaskedBank:
    def __init__(self):
        saved = load_torch(OUT / "regions/masked.pt")
        plan = json.loads((OUT / "regions/plan-masked.json").read_text())["images"]
        self.full = F.normalize(saved["full"].float(), dim=-1)
        regions = F.normalize(saved["regions"].float(), dim=-1)
        self.pair, self.person, self.image_row = {}, {}, {}
        k = 0
        for row, item in enumerate(plan):
            self.image_row[item["image"]] = row
            for key in item["keys"]:
                if key[0] == "pair":
                    self.pair[(key[1], key[2], key[3])] = regions[k]
                else:
                    self.person[(key[1], key[2])] = regions[k]
                k += 1
        self.det = detections()
        self.body = F.normalize(crops().body.float(), dim=-1)


def masked_columns(cohort, bank):
    out = cohort.output
    x = torch.zeros((*out["base_scores"].shape, 2, len(NAMES)))
    caps = [region_prompts(p)["caption"] for p in cohort.public]
    parsed = [condition(p) for p in cohort.public]
    texts = set(caps) | {t for c in parsed if c for t in c.prompts if t}
    vectors = encode_texts(texts)
    for i in range(len(cohort.samples)):
        ids = cohort.context[i].nonzero().flatten()
        if not len(ids):
            continue
        images = cohort.images(i, ids)
        slots = out["target_slots"][i][ids].long()
        cap = vectors[caps[i]]
        union = torch.stack(
            [bank.pair[(int(im), min(a, b), max(a, b))] for im, (a, b) in zip(images, slots.tolist(), strict=True)]
        )
        full = bank.full[torch.tensor([bank.image_row[int(im)] for im in images])]
        x[i, ids, :, 0] = (union @ cap)[:, None]
        x[i, ids, :, 1] = (union @ cap - full @ cap)[:, None]
        c = parsed[i]
        if c is None or not any(c.prompts):
            continue
        people = torch.stack(
            [torch.stack([bank.person[(int(im), int(s))] for s in pair]) for im, pair in zip(images, slots, strict=True)]
        )  # [n,2,D]
        crop = bank.body[bank.det.offsets[images, None] + slots]
        text = torch.stack([vectors[p] for p in c.prompts])
        count = text.norm(dim=-1).gt(0).sum().clamp_min(1)
        for order in (0, 1):
            v = people if order == 0 else people.flip(1)
            b = crop if order == 0 else crop.flip(1)
            diag = torch.einsum("npd,pd->n", v, text) / count
            tight = torch.einsum("npd,pd->n", b, text) / count
            cross = torch.einsum("npd,pd->n", v.flip(1), text) / count
            x[i, ids, order, 2] = 10 * diag
            x[i, ids, order, 3] = 10 * (diag - tight)
            x[i, ids, order, 4] = 10 * (diag - cross)
    return x


def masked_z(cohort, bank):
    return standardize(masked_columns(cohort, bank), cohort.context)
