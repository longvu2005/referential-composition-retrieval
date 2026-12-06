"""A4 and native semantic alternatives on identical, assigned evidence."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from rcr.proposed.conditions import caption_prompt, condition
from rcr.proposed.nn.reasoning import (
    PairVisual,
    context_features,
    hybrid_scores,
    pair_visual,
)
from rcr.proposed.nn.selector import image_positions
from scripts.experiments.context_reasoner.clauses import atoms
from scripts.experiments.context_reasoner.predicates import relations

FEATURES = (
    "a4",
    "native_global",
    "native_unary",
    "unary_margin",
    "geometry",
    "role_native",
    "role_native_margin",
    "role_patch",
    "role_patch_margin",
    "role_parts",
    "role_parts_margin",
    "relation_global",
    "relation_union",
    "unary_patch",
    "unary_parts",
    "atomic_mean_delta",
    "atomic_min_delta",
    "atomic_parts_delta",
)
INDEX = {name: i for i, name in enumerate(FEATURES)}

# Each arm supplies one H on the same candidate, with its swapped counterpart
# used exclusively for the existing median readout. Weights are fixed upfront.
ARMS = {
    "A4": {"a4": 1},
    "native_global": {"native_global": 1},
    "native_local": {"native_unary": 1, "role_native": 0.6},
    "geometry_only": {"geometry": 1},
    "native_roles": {"a4": 1, "role_native": 0.6, "role_native_margin": 0.4},
    "native_roles_scene": {
        "a4": 1,
        "role_native": 0.6,
        "role_native_margin": 0.4,
        "relation_global": 0.4,
    },
    "native_roles_union": {
        "a4": 1,
        "role_native": 0.6,
        "role_native_margin": 0.4,
        "relation_union": 0.4,
    },
    "patch_pool_roles": {
        "a4": 1,
        "role_patch": 0.6,
        "role_patch_margin": 0.4,
    },
    "patch_part_roles": {
        "a4": 1,
        "role_parts": 0.6,
        "role_parts_margin": 0.4,
    },
    "patch_unary": {"a4": 1, "native_unary": -0.5, "unary_parts": 0.5},
    "A4_global_anchor": {"a4": 1, "native_global": 0.5},
    "role_global_anchor": {
        "a4": 1,
        "role_native": 0.6,
        "role_native_margin": 0.4,
        "native_global": 0.5,
    },
    "atomic_mean": {
        "a4": 1,
        "role_native": 0.6,
        "role_native_margin": 0.4,
        "atomic_mean_delta": 0.75,
    },
    "atomic_min": {
        "a4": 1,
        "role_native": 0.6,
        "role_native_margin": 0.4,
        "atomic_min_delta": 0.75,
    },
    "atomic_parts": {
        "a4": 1,
        "role_native": 0.6,
        "role_native_margin": 0.4,
        "atomic_parts_delta": 0.75,
    },
}


@dataclass
class Evidence:
    visual: PairVisual
    patches: torch.Tensor
    union: torch.Tensor
    union_valid: torch.Tensor

    def flipped(self):
        return Evidence(
            self.visual.flipped(), self.patches.flip(1), self.union, self.union_valid
        )


class FeatureBank:
    def __init__(self, detection, crops, scene, request, features, atomic=None):
        self.detector = detection
        self.crops = crops
        self.scene = scene
        self.text = dict(
            zip(features["text"]["texts"], features["text"]["vectors"], strict=True)
        )
        self.atomic = atomic is not None
        if atomic:
            for text, vector in zip(atomic["texts"], atomic["vectors"], strict=True):
                self.text.setdefault(text, vector)
        self.patch_slots = {slot: i for i, slot in enumerate(request["slots"])}
        self.patches = features["body_patch"]
        self.pair_slots = {tuple(pair): i for i, pair in enumerate(request["pairs"])}
        self.unions = features["union"]
        self.union_valid = features["union_valid"]
        self.mean_body = F.normalize(crops.body.float().mean(0), dim=0)
        self.mean_scene = F.normalize(scene.float().mean(0), dim=0)
        self._positions = {}

    def vectors(self, prompts):
        return torch.stack(
            [self.text[p] if p else torch.zeros(768) for p in prompts]
        ).float()

    def positions(self, image):
        if image not in self._positions:
            self._positions[image] = image_positions(self.detector.load_geometry(image))
        return self._positions[image]

    def gather(self, images, slots, *, patch=True, union=True):
        indices = self.detector.offsets[images, None] + slots
        geometry, ranks = zip(
            *[
                tuple(x[pair] for x in self.positions(image))
                for image, pair in zip(images.tolist(), slots, strict=True)
            ],
            strict=True,
        )
        visual = pair_visual(
            self.crops.body[indices],
            self.crops.head[indices],
            self.scene[images],
            torch.stack(geometry),
            torch.stack(ranks),
        )
        if patch:
            patch_indices = [self.patch_slots[i] for i in indices.flatten().tolist()]
            patches = self.patches[patch_indices].view(len(images), 2, 4, 768).float()
        else:
            patches = visual.body[:, :, None, :].expand(-1, -1, 4, -1)
        pairs = [
            (i, *sorted(pair))
            for i, pair in zip(images.tolist(), slots.tolist(), strict=True)
        ]
        selected = [self.pair_slots.get(pair, -1) if union else -1 for pair in pairs]
        # Unsupported pair regions fall back to the exact same global source.
        loc = torch.tensor(selected, dtype=torch.long)
        available = loc.ge(0)
        union_evidence = torch.zeros_like(visual.scene)
        union_evidence[available] = self.unions[loc[available]].float()
        available[available.clone()] = self.union_valid[loc[available]]
        return Evidence(visual, patches, union_evidence, available)

    def controls(self, evidence, control):
        visual = evidence.visual
        if control == "visual_null":
            body = torch.zeros_like(visual.body)
            scene = torch.zeros_like(visual.scene)
        elif control == "text_only":
            body = self.mean_body.expand_as(visual.body)
            scene = self.mean_scene.expand_as(visual.scene)
        else:
            raise ValueError(f"unknown visual control {control}")
        return Evidence(
            pair_visual(
                body,
                body,
                scene,
                torch.zeros_like(visual.geometry),
                torch.zeros_like(visual.rank),
            ),
            body[:, :, None, :].expand_as(evidence.patches),
            scene,
            evidence.union_valid,
        )


def role_cosines(vectors, visual, patches):
    """Read each text role from one assigned crop, in native cosine units ×10."""
    active = vectors.norm(dim=-1).gt(0)
    count = active.sum().clamp_min(1)
    local = torch.einsum("sd,bsd->bs", vectors, visual).sum(-1) * (10 / count)
    cross = torch.einsum("sd,bsd->bs", vectors, visual.flip(1)).sum(-1) * (10 / count)
    similarities = torch.einsum("sd,bsrd->bsr", vectors, patches)
    pooled = similarities[:, :, 0].sum(-1) * (10 / count)
    focused = (similarities * (similarities / 0.05).softmax(-1)).sum((1, 2)) * (
        10 / count
    )
    other = torch.einsum("sd,bsrd->bsr", vectors, patches.flip(1))
    other_focused = (other * (other / 0.05).softmax(-1)).sum((1, 2)) * (10 / count)
    other_pooled = other[:, :, 0].sum(-1) * (10 / count)
    return (
        local,
        local - cross,
        pooled,
        pooled - other_pooled,
        focused,
        focused - other_focused,
    )


def atom_features(groups, visual, patches, text):
    rows = []
    for role, prompts in enumerate(groups):
        if not prompts:
            continue
        vectors = text(prompts)
        body = visual.body[:, role] @ vectors.T
        head = visual.head[:, role] @ vectors.T
        head = torch.where(visual.geometry[:, role, 8, None].bool(), head, body)
        native = 10 * (0.85 * body + 0.15 * head)
        patch = torch.einsum("brd,sd->bsr", patches[:, role], vectors)
        focus = 10 * (patch * (patch / 0.05).softmax(-1)).sum(-1)
        soft_min = -0.33 * (
            (-native / 0.33).logsumexp(-1) - native.new_tensor(native.shape[-1]).log()
        )
        rows.append(torch.stack((native.mean(-1), soft_min, focus.mean(-1)), -1))
    return torch.stack(rows).mean(0)


def read(sample, evidence, text, atomic=False):
    visual = evidence.visual
    values = visual.body.new_zeros((len(visual.body), len(FEATURES)))

    def put(name, value):
        values[:, INDEX[name]] = value

    put(
        "native_global",
        10 * (visual.scene @ text([caption_prompt(sample["final_change"])])[0]),
    )
    parsed = condition(sample)
    if parsed is not None:
        v = text(parsed.prompts)
        native = context_features(
            v,
            parsed.cues,
            [(e.actor, e.other, e.kind, e.sign) for e in parsed.edges],
            visual,
        )
        put("a4", hybrid_scores(native))
        put("native_unary", 0.85 * native[:, 0] + 0.15 * native[:, 1])
        put("unary_margin", native[:, 3])
        put("geometry", 1.1 * native[:, 4] + 0.3 * native[:, 5])
        _, _, pooled, _, parts, _ = role_cosines(v, visual.body, evidence.patches)
        put("unary_patch", pooled)
        put("unary_parts", parts)
        groups = atoms(sample) if atomic else ()
        if any(groups):
            values[:, INDEX["atomic_mean_delta"] :] = (
                atom_features(groups, visual, evidence.patches, text)
                - values[:, INDEX["native_unary"], None]
            )
    directed = relations(sample)
    if directed:
        items = []
        for edge in directed:
            vectors = text([edge.actor_prompt, edge.other_prompt, edge.scene_prompt])
            if not edge.directed:
                vectors[:2] = vectors[:2].mean(0)
            source = [edge.actor, edge.other]
            body = visual.body[:, source]
            patches = evidence.patches[:, source]
            items.append(
                torch.stack(
                    (
                        *role_cosines(vectors[:2], body, patches),
                        10 * (visual.scene @ vectors[2]),
                        10
                        * (
                            torch.where(
                                evidence.union_valid[:, None],
                                evidence.union,
                                visual.scene,
                            )
                            @ vectors[2]
                        ),
                    ),
                    -1,
                )
            )
        mean = torch.stack(items).mean(0)
        values[:, INDEX["role_native"] : INDEX["relation_union"] + 1] = mean
    return values


def ordered_reads(sample, evidence, text, atomic=False):
    return torch.stack(
        (
            read(sample, evidence, text, atomic),
            read(sample, evidence.flipped(), text, atomic),
        ),
        1,
    )


def weights(arm):
    return torch.tensor(
        [ARMS[arm].get(name, 0.0) for name in FEATURES], dtype=torch.float32
    )


def raw_scores(features, arm, learned=None):
    if learned is not None and arm in learned:
        return features @ learned[arm].float()
    return features @ weights(arm)
