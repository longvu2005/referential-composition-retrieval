"""Cosines of pair pixel views (union, upper, wide) with public region prompts."""

import json

import torch
import torch.nn.functional as F

from scripts.experiments.context_optim.common import OUT, SCENE, load_torch
from scripts.experiments.context_optim.features import encode_texts
from scripts.experiments.context_optim.region_text import region_prompts

NAMES = (
    "union_caption",
    "upper_caption",
    "wide_caption",
    "union_relation",
    "upper_relation",
    "wide_relation",
    "union_neutral",
    "scene_caption",
    "union_minus_scene",
    "upper_minus_scene",
    "wide_minus_scene",
    "union_caption_contrast",
)


class RegionBank:
    def __init__(self, name="thumb-views.pt", plan="plan-thumb.json"):
        saved = load_torch(OUT / "regions" / name)
        rows = json.loads((OUT / "regions" / plan).read_text())["rows"]
        self.views = F.normalize(saved["vectors"].float(), dim=-1)
        self.index = {(r["image"], *r["slots"]): k for k, r in enumerate(rows)}
        self.scene = F.normalize(load_torch(SCENE)["scene"].float(), dim=-1)

    def rows(self, images, slots):
        return torch.tensor(
            [
                self.index[(int(i), min(a, b), max(a, b))]
                for i, (a, b) in zip(images.tolist(), slots.tolist(), strict=True)
            ]
        )


def region_columns(cohort, bank):
    out = cohort.output
    q, m = out["base_scores"].shape
    x = torch.zeros(q, m, len(NAMES))
    texts = set()
    prompts = [region_prompts(p) for p in cohort.public]
    for p in prompts:
        texts.update(v for v in p.values() if v)
    vectors = encode_texts(texts)
    for i, prompt in enumerate(prompts):
        ids = cohort.context[i].nonzero().flatten()
        if not len(ids):
            continue
        images = cohort.images(i, ids)
        slots = out["target_slots"][i][ids].long()
        try:
            rows = bank.rows(images, slots)
        except KeyError:
            continue
        v = bank.views[rows]  # [n, 3, 768]
        cap, rel, neu = (vectors[prompt[k]] for k in ("caption", "relation", "neutral"))
        scene = bank.scene[images] @ cap
        c = v @ cap
        r = v @ rel
        n = v @ neu
        cols = (
            c[:, 0], c[:, 1], c[:, 2],
            r[:, 0], r[:, 1], r[:, 2],
            n[:, 0], scene,
            c[:, 0] - scene, c[:, 1] - scene, c[:, 2] - scene,
            c[:, 0] - n[:, 0],
        )
        x[i, ids] = torch.stack(cols, -1)
    return x
