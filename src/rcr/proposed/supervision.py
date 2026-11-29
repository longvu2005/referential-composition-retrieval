"""GT alignment for training or diagnostics, separate from visual caches."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor
from tqdm import tqdm

from rcr.common.data import load_rcr_data, split_image_ids, split_samples
from rcr.common.detection import DetectionCache
from rcr.common.io import atomic_write_text


def _head_membership(heads, persons):
    centers = (heads[:, :2] + heads[:, 2:]) / 2
    inside = (
        (centers[:, None] >= persons[None, :, :2])
        & (centers[:, None] <= persons[None, :, 2:])
    ).all(-1)
    return centers, inside


def _head_boxes(persons, heads):
    return persons.new_tensor(
        [[r["x"], r["y"], r["x"] + r["width"], r["y"] + r["height"]] for r in heads]
    )


def match_heads_to_persons(heads: Tensor, persons: Tensor) -> Tensor:
    """Match clean single-head crops before assigning any ambiguous crop."""
    num_heads = heads.shape[0]
    num_persons = persons.shape[0]
    match = torch.full((num_persons,), -1, device=persons.device, dtype=torch.long)
    if num_heads == 0 or num_persons == 0:
        return match

    centers, inside = _head_membership(heads, persons)
    hx, hy = centers.unbind(-1)
    x1, y1, x2, y2 = persons.unbind(-1)
    w = (x2 - x1).clamp_min(1e-6)
    h = (y2 - y1).clamp_min(1e-6)
    cx = (x1 + x2) / 2
    dx = (hx[:, None] - cx) / w
    dy = (hy[:, None] - y1) / h
    cost = (dx.square() + dy.square()).masked_fill(~inside, torch.inf)
    used_heads = torch.zeros(num_heads, device=heads.device, dtype=torch.bool)
    # A single-head crop has only one feasible identity. Reserve those matches
    # before ambiguous crops can claim their heads, then use geometry for ties.
    ambiguous = inside.sum(0) != 1
    for eligible in (~ambiguous, ambiguous):
        group_cost = cost.masked_fill(~eligible[None], torch.inf)
        for flat in group_cost.flatten().argsort(stable=True).tolist():
            head, person = divmod(flat, num_persons)
            if not torch.isfinite(group_cost[head, person]):
                break
            if match[person] < 0 and not used_heads[head]:
                match[person] = head
                used_heads[head] = True
    return match


def align_identities(item, heads):
    """Label existing detections; never create, remove or move a person box."""
    persons = item["boxes_pixel"]
    labels = [None] * len(persons)
    if not len(persons) or not heads:
        return labels
    assignments = match_heads_to_persons(_head_boxes(persons, heads), persons)
    for person, head in enumerate(assignments.tolist()):
        if head >= 0 and heads[head]["identity_id"] not in (None, ""):
            labels[person] = str(heads[head]["identity_id"])
    return labels


def supplemental_identities(item, heads, labels):
    """Keep canonical crop IDs only where exactly one annotated head is present."""
    persons = item["boxes_pixel"]
    if not len(persons) or not heads:
        return [None] * len(persons)
    _, inside = _head_membership(_head_boxes(persons, heads), persons)
    # Canonical alignment also records ambiguous crops for diagnostics.
    single = inside.sum(0) == 1
    return [
        identity if valid else None
        for identity, valid in zip(labels, single, strict=True)
    ]


_HORIZONTAL_RELATION = re.compile(
    r"\bSubject (\d+) (?:is (?:now )?"
    r"(?:(?:standing|sitting|seated|crouching|lying down|walking|leaning down) )?)?"
    r"(?:(?:directly|immediately|two spots|two positions) )?"
    r"(?:to|on) the (left|right) of Subject (\d+)\b",
    re.IGNORECASE,
)


def verified_direction_swaps(samples, heads):
    """Reverse explicit left/right only on Full Positives with verified head order."""
    swaps = {}
    for sample in samples:
        subjects = sample["subjects"]
        if len(subjects) != 2 or any(len(s["identity_ids"]) != 1 for s in subjects):
            continue
        roles = {str(s["subject_id"]): str(s["identity_ids"][0]) for s in subjects}
        if len(set(roles.values())) != 2:
            continue
        change = sample["final_change"]
        matches = list(_HORIZONTAL_RELATION.finditer(change))
        if len(matches) != 1:
            continue
        match = matches[0]
        first, side, second = match.groups()
        if first == second or first not in roles or second not in roles:
            continue
        left, right = (roles[first], roles[second])
        if side.lower() == "right":
            left, right = right, left
        verified = set()
        for image_id in sample["positive_image_ids"]:
            centers = defaultdict(list)
            for head in heads[image_id]:
                centers[str(head["identity_id"])].append(head["x"] + head["width"] / 2)
            a, b = centers[left], centers[right]
            if len(a) == len(b) == 1 and a[0] < b[0]:
                verified.add(image_id)
        if verified:
            opposite = "right" if side.lower() == "left" else "left"
            start, end = match.span(2)
            swaps[sample["sample_id"]] = (
                change[:start] + opposite + change[end:],
                verified,
            )
    return swaps


class TrainSupervision:
    """Train-only alignment, optionally reused across runs with identical inputs."""

    def __init__(self, data, cache, *, cache_file=None):
        self.cache = cache
        allowed = split_image_ids(data, "train")
        self.heads = {i: data.gt_head_boxes_by_image.get(i, []) for i in allowed}
        self.direction_swaps = {}
        self._ids = {}
        self._supplemental_ids = {}
        self._saved_count = (0, 0)
        self._prepared = False
        self.cache_file = Path(cache_file) if cache_file is not None else None
        if self.cache_file is None:
            return
        detection_id = (
            cache.cache_id
            if isinstance(cache, DetectionCache)
            else cache.detection_cache_id
        )
        if not detection_id:
            raise ValueError("persistent supervision requires a detection cache ID")
        signature = {
            "version": "train-head-alignment-v3",
            "detection_cache_id": detection_id,
            "images": [
                [i, data.images_by_id[i]["path"], self.heads[i]] for i in allowed
            ],
        }
        self.key = hashlib.sha256(
            json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if self.cache_file.is_file():
            stored = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if stored.get("key") == self.key:
                self._ids = stored["identities"]
                self._supplemental_ids = stored.get("supplemental_identities", {})
                if (
                    not (self._ids.keys() | self._supplemental_ids.keys())
                    <= self.heads.keys()
                ):
                    raise ValueError("supervision cache contains non-train images")
                self._saved_count = (len(self._ids), len(self._supplemental_ids))

    def save(self):
        """Publish completed train alignments atomically."""
        counts = (len(self._ids), len(self._supplemental_ids))
        if self.cache_file is None or counts == self._saved_count:
            return
        atomic_write_text(
            self.cache_file,
            json.dumps(
                {
                    "key": self.key,
                    "identities": self._ids,
                    "supplemental_identities": self._supplemental_ids,
                },
                separators=(",", ":"),
            )
            + "\n",
        )
        self._saved_count = counts

    def _load_image_ids(self, image_id, *, supplemental=False):
        if image_id not in self.heads:
            raise ValueError(
                f"train supervision cannot read non-train image {image_id}"
            )
        if image_id not in self._ids or image_id not in self._supplemental_ids:
            if self._prepared:
                raise RuntimeError(f"train labels were not prepared for {image_id}")
            item = self.cache.load_geometry(self.cache.by_id[image_id])
            heads = self.heads[image_id]
            labels = align_identities(item, heads)
            clean = supplemental_identities(item, heads, labels)
            self._ids[image_id] = labels
            self._supplemental_ids[image_id] = clean
        return (self._supplemental_ids if supplemental else self._ids)[image_id]

    def prepare(
        self,
        samples,
        *,
        all_train=False,
        include_direction_swaps=False,
    ):
        """Prepare canonical IDs and conservative labels for requested images."""
        required = set()
        for sample in samples:
            image_id = sample["query_image_id"]
            required.add(image_id)
            required.update(sample["positive_image_ids"])
        if not required <= self.heads.keys():
            raise ValueError("train supervision cannot prepare non-train images")
        self.direction_swaps = (
            verified_direction_swaps(samples, self.heads)
            if include_direction_swaps
            else {}
        )
        if all_train:
            required = set(self.heads)
        missing = [
            i
            for i in self.heads
            if i in required and (i not in self._ids or i not in self._supplemental_ids)
        ]
        self._prepared = False
        print(
            f"Train supervision: {len(required) - len(missing)}/{len(required)} "
            f"images cached; preparing {len(missing)} before epoch 1",
            flush=True,
        )
        try:
            for image_id in tqdm(missing, desc="prepare train supervision"):
                self._load_image_ids(image_id)
        finally:
            self.save()
        self._prepared = True

    def identity_crops(self):
        if not self._prepared or not self.heads.keys() <= self._supplemental_ids.keys():
            raise RuntimeError(
                "prepare the full train gallery before identity sampling"
            )
        crops = defaultdict(list)
        for image_id in self.heads:
            for person, identity in enumerate(self._supplemental_ids[image_id]):
                if identity is not None:
                    crops[str(identity)].append((image_id, person))
        return dict(crops)

    def load_ids(self, image_ids, max_people=None, *, supplemental=False):
        """Read prepared train IDs, optionally padding to a visual batch width."""
        result = []
        for image_id in image_ids:
            ids = self._load_image_ids(image_id, supplemental=supplemental)
            if max_people is not None and len(ids) > max_people:
                raise ValueError(
                    "supervision crop order/count differs from visual batch"
                )
            padding = 0 if max_people is None else max_people - len(ids)
            result.append([*ids, *([None] * padding)])
        return result


def prepare_train_supervision(cfg):
    """Prepare reusable train labels without loading encoders or query features."""
    from rcr.proposed.cache.build import cache_paths
    from rcr.proposed.identity import identity_sampling_settings

    cache_paths(cfg)
    data_cfg = cfg["data"]
    cache_file = cfg.get("cache", {}).get("supervision_file")
    if cache_file is None:
        raise ValueError("prepare-supervision requires cache.supervision_file")
    data = load_rcr_data(data_cfg["final_dir"], data_cfg["image_root"])
    cache = DetectionCache(data_cfg["detection_cache"])
    cache.check_config(cfg["detector"])
    cache.validate_gallery(data.gallery_ids)
    supervision = TrainSupervision(
        data,
        cache,
        cache_file=cache_file,
    )
    settings = identity_sampling_settings(cfg["train"].get("identity_sampling", {}))
    use_extra = (
        settings["max_crops"] > 0 and cfg["loss"].get("identity_weight", 0.1) != 0
    )
    context = bool(cfg["loss"].get("context_weight", 1.0))
    partial = bool(cfg["loss"].get("partial_matching_weight", 0.0))
    supervision.prepare(
        split_samples(data, "train"),
        all_train=use_extra or context or partial,
        include_direction_swaps=context
        and bool(cfg["loss"].get("context_swap_weight")),
    )
    return supervision.cache_file
