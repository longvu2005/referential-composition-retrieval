"""Per-candidate context evidence on the integrated D+A4 Top-500.

Every feature reads only public query text, the frozen SigLIP 2 caches, the
BPJDet geometry and the frozen assignment of the baseline run. Features are
returned for both slot orders: channel 0 is the bound order (Subject 1 on the
first assigned target) and channel 1 exchanges the two assigned targets.
"""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.proposed.conditions import condition
from rcr.proposed.nn.reasoning import context_features, pair_visual
from rcr.proposed.nn.selector import image_positions
from scripts.experiments.context_optim.common import (
    OUT,
    SCENE,
    crops,
    detections,
    load_torch,
)
from scripts.experiments.context_optim.geometry import is_contact, pair_geometry
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_repair.region_readout import anonymized_caption
from scripts.experiments.context_repair.witnesses import Gallery, attributes, witnesses

TEXT_CACHE = OUT / "text-cpu.pt"
A4_NAMES = ("a4_body", "a4_head", "a4_delta", "a4_margin", "a4_horizontal", "a4_position")
GEOMETRY_NAMES = ("iou", "overlap_min", "neg_head_dist", "neg_dx", "log_height_ratio", "head_dy")
TYPE_NAMES = ("parsed", "contact", "witness", "horizontal", "directed", "clauses", "look")


def text_requests(public):
    texts = set()
    if parsed := condition(public):
        texts.update(p for p in parsed.prompts if p)
    for claim in relations(public):
        texts.update(p for p in (claim.actor_prompt, claim.other_prompt, claim.scene_prompt) if p)
    for witness in witnesses(public):
        texts.update((witness.prompt, witness.neutral))
        texts.update(p for _, a, b in attributes(witness) for p in (a, b))
    texts.add(anonymized_caption(public["final_change"]))
    return texts


def encode_texts(texts):
    """CPU SigLIP 2 native pooled vectors, cached and appended on demand."""
    store = load_torch(TEXT_CACHE) if TEXT_CACHE.is_file() else {"texts": [], "vectors": torch.zeros(0, 768)}
    known = dict(zip(store["texts"], store["vectors"], strict=True))
    missing = sorted(t for t in set(texts) - set(known) if t)
    if missing:
        os.environ.setdefault("HF_HUB_CACHE", str(Path(__file__).resolve().parents[3] / "cache/hf-hub"))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from rcr.proposed.nn.encoders import encode_native_text

        vectors = encode_native_text(missing, torch.device("cpu"))
        known.update(zip(missing, vectors.float(), strict=True))
        torch.save({"texts": list(known), "vectors": torch.stack(list(known.values()))}, TEXT_CACHE)
    known[""] = torch.zeros(768)
    return known


class Bank:
    """Frozen per-detection and per-image SigLIP 2 views."""

    def __init__(self):
        self.det = detections()
        self.crop = crops()
        self.body = F.normalize(self.crop.body.float(), dim=-1)
        self.head = F.normalize(self.crop.head.float(), dim=-1)
        self.scene_raw = load_torch(SCENE)["scene"]
        self.scene = F.normalize(self.scene_raw.float(), dim=-1)
        self.gallery = Gallery(self.det, self.crop)
        self._positions = {}

    def positions(self, image):
        if image not in self._positions:
            self._positions[image] = image_positions(self.det.load_geometry(image))
        return self._positions[image]


def a4_parts(bank, parsed, vectors, images, slots):
    """Six A4 inputs for bound and swapped orders: [n, 2, 6]."""
    flat = bank.det.offsets[images, None] + slots
    geometry, rank = zip(
        *(
            tuple(v[s] for v in bank.positions(int(image)))
            for image, pair in zip(images.tolist(), slots, strict=True)
            for s in pair.tolist()
        ),
        strict=True,
    )
    visuals = pair_visual(
        bank.crop.body[flat],
        bank.crop.head[flat],
        bank.scene_raw[images],
        torch.stack(geometry).view(-1, 2, 9),
        torch.stack(rank).view(-1, 2, 2),
    )
    prompts = torch.stack([vectors[p] for p in parsed.prompts])
    edges = [(e.actor, e.other, e.kind, e.sign) for e in parsed.edges]
    bound = context_features(prompts, parsed.cues, edges, visuals)
    swapped = context_features(prompts, parsed.cues, edges, visuals.flipped())
    return torch.stack((bound, swapped), 1)


def build(cohort, bank, vectors):
    out = cohort.output
    q, m = out["base_scores"].shape
    names = (
        *A4_NAMES,
        *GEOMETRY_NAMES,
        "ref_scene",
        "ref_body",
        "witness_joint",
        "witness_location",
        "witness_semantic",
        "role_margin",
        "z_caption",
        "z_identity",
        "z_matched",
        "coverage",
    )
    index = {n: k for k, n in enumerate(names)}
    x = torch.zeros(q, m, 2, len(names))
    types = torch.zeros(q, len(TYPE_NAMES), dtype=torch.bool)
    det = bank.det
    for i, public in enumerate(cohort.public):
        ids = cohort.context[i].nonzero().flatten()
        parsed = condition(public)
        claims = relations(public)
        extra = witnesses(public)
        types[i] = torch.tensor(
            [
                parsed is not None,
                is_contact(public),
                bool(extra),
                bool(parsed and any(e.kind == "horizontal" for e in parsed.edges)),
                any(c.directed for c in claims),
                bool(parsed and any(parsed.prompts)),
                any(c.kind == "look" for c in claims),
            ]
        )
        if not len(ids) or parsed is None:
            continue
        images = cohort.images(i, ids)
        slots = out["target_slots"][i][ids].long()
        parts = a4_parts(bank, parsed, vectors, images, slots)
        for k, name in enumerate(A4_NAMES):
            x[i, ids, :, index[name]] = parts[..., k]
        geometry = pair_geometry(det, images, slots)
        swapped = pair_geometry(det, images, slots.flip(1))
        for name in GEOMETRY_NAMES:
            x[i, ids, 0, index[name]] = geometry[name]
            x[i, ids, 1, index[name]] = swapped[name]
        reference = det.by_id[cohort.samples[i]["query_image_id"]]
        ref_scene = bank.scene[images] @ bank.scene[reference]
        x[i, ids, :, index["ref_scene"]] = ref_scene[:, None]
        membership = out["membership"][i]
        ref_offsets = det.offsets[reference]
        count = int(det.offsets[reference + 1] - ref_offsets)
        weights = membership[:, :count].float()
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
        ref_body = F.normalize(weights @ bank.body[ref_offsets : ref_offsets + count], dim=-1)
        cand = bank.body[det.offsets[images, None] + slots]  # [n,2,768]
        both = torch.einsum("npd,sd->nps", cand, ref_body[:2])
        x[i, ids, 0, index["ref_body"]] = both.diagonal(dim1=1, dim2=2).mean(-1)
        x[i, ids, 1, index["ref_body"]] = (both[:, 0, 1] + both[:, 1, 0]) / 2
        if extra:
            for order, pair in enumerate((slots, slots.flip(1))):
                score = bank.gallery.score(images, pair, extra, vectors, contrast=True)
                score = score.reshape(len(ids), -1, 3).mean(1)
                for k, name in enumerate(("witness_joint", "witness_location", "witness_semantic")):
                    x[i, ids, order, index[name]] = score[:, k]
        if any(c.directed for c in claims):
            body = bank.body[det.offsets[images, None] + slots]
            margins = []
            for claim in claims:
                if not claim.directed:
                    continue
                pair_text = torch.stack([vectors[claim.actor_prompt], vectors[claim.other_prompt]])
                dot = torch.einsum("sd,nsd->n", pair_text, body)
                cross = torch.einsum("sd,nsd->n", pair_text, body.flip(1))
                active = pair_text.norm(dim=-1).gt(0).sum().clamp_min(1)
                margins.append(10 * (dot - cross) / active)
            margin = torch.stack(margins).mean(0)
            x[i, ids, 0, index["role_margin"]] = margin
            x[i, ids, 1, index["role_margin"]] = -margin
        for k, name in enumerate(("z_identity", "z_caption", "coverage", "z_matched")):
            x[i, ids, :, index[name]] = out["components"][i, ids, k, None]
    return {"x": x, "names": names, "types": types, "type_names": TYPE_NAMES}


def cohort_features(cohort, bank=None, cache=True):
    path = OUT / f"features/{cohort.key}.pt"
    if cache and path.is_file():
        return load_torch(path)
    bank = bank or Bank()
    texts = set().union(*(text_requests(p) for p in cohort.public))
    vectors = encode_texts(texts)
    result = build(cohort, bank, vectors)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    return result
