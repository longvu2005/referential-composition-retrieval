"""GT alignment for training or diagnostics, separate from visual caches."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor
from tqdm import tqdm

from rcr.common.config import supervision_settings
from rcr.common.data import load_rcr_data, split_image_ids, split_samples
from rcr.common.detection import DetectionCache
from rcr.common.io import atomic_write_text

ALIGNMENT_VERSION = "train-head-alignment-v6"


def _head_boxes(heads):
    return torch.tensor(
        [[r["x"], r["y"], r["x"] + r["width"], r["y"] + r["height"]] for r in heads],
        dtype=torch.float64,
    ).reshape(-1, 4)


def _head_centers_inside(heads, persons):
    centers = (heads[:, :2] + heads[:, 2:]) / 2
    return (
        (centers[:, None] >= persons[None, :, :2])
        & (centers[:, None] <= persons[None, :, 2:])
    ).all(-1)


@torch.no_grad()
def match_heads_to_persons(heads: Tensor, persons: Tensor) -> Tensor:
    """Maximize single-head matches, then total matches, then minimize geometry.

    A single-head crop has just one eligible head, so locking the best such crop
    for every head cannot reduce total coverage. Remaining heads use a global
    one-to-one assignment with private nulls. Purity always counts ALL annotated
    head centers, including heads already assigned to a different crop.
    """
    device = persons.device
    for name, boxes in (("heads", heads), ("persons", persons)):
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(f"{name} must have shape [N,4]")
    # Annotation alignment is discrete; solve once on CPU in double precision.
    heads = heads.detach().to(device="cpu", dtype=torch.float64)
    persons = persons.detach().to(device="cpu", dtype=torch.float64)
    for name, boxes in (("heads", heads), ("persons", persons)):
        if not torch.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
            raise ValueError(f"{name} must have finite coordinates and positive sizes")
    num_heads = heads.shape[0]
    num_persons = persons.shape[0]
    match = torch.full((num_persons,), -1, dtype=torch.long)
    if num_heads == 0 or num_persons == 0:
        return match.to(device)

    hx = (heads[:, 0] + heads[:, 2]) / 2
    hy = (heads[:, 1] + heads[:, 3]) / 2
    x1, y1, x2, y2 = persons.unbind(-1)
    w = (x2 - x1).clamp_min(1e-6)
    h = (y2 - y1).clamp_min(1e-6)
    cx = (x1 + x2) / 2
    inside = _head_centers_inside(heads, persons)
    dx = (hx[:, None] - cx) / w
    dy = (hy[:, None] - y1) / h
    cost = (dx.square() + dy.square()).masked_fill(~inside, torch.inf)

    # Single-head columns for different heads cannot compete with each other.
    # torch.min resolves equal costs by the original detector order.
    single = inside.sum(0) == 1
    clean_cost, clean_person = cost.masked_fill(~single[None], torch.inf).min(1)
    clean_heads = torch.isfinite(clean_cost)
    match[clean_person[clean_heads]] = torch.arange(num_heads)[clean_heads]

    remaining_heads = (~clean_heads & inside.any(1)).nonzero().flatten()
    if not len(remaining_heads):
        return match.to(device)
    remaining_persons = (
        ((match < 0) & inside[remaining_heads].any(0)).nonzero().flatten()
    )
    real_cost = cost[remaining_heads][:, remaining_persons]

    from scipy.optimize import linear_sum_assignment

    # Every valid edge has |dx| <= 0.5 and 0 <= dy <= 1, hence cost <= 1.25.
    # One null costs more than ALL real edges combined: cardinality takes
    # precedence over geometry without a tuned penalty or invalid forced edge.
    count = len(remaining_heads)
    nulls = cost.new_full((count, count), torch.inf)
    nulls.diagonal().fill_(1.25 * (count + 1))
    rows, columns = linear_sum_assignment(torch.cat((real_cost, nulls), 1).numpy())
    rows, columns = torch.from_numpy(rows), torch.from_numpy(columns)
    real = columns < len(remaining_persons)
    match[remaining_persons[columns[real]]] = remaining_heads[rows[real]]
    return match.to(device)


def head_identity(head):
    value = head.get("identity_id")
    return str(value) if value is not None and str(value).strip() else None


def head_box_iou(predicted: Tensor, truth: Tensor) -> Tensor:
    """Return the predicted-head by GT-head IoU matrix in double precision."""
    predicted, truth = predicted.double(), truth.double()
    intersection = (
        (
            torch.minimum(predicted[:, None, 2:], truth[:, 2:])
            - torch.maximum(predicted[:, None, :2], truth[:, :2])
        )
        .clamp_min(0)
        .prod(-1)
    )
    area = (predicted[:, 2:] - predicted[:, :2]).prod(-1)
    gt_area = (truth[:, 2:] - truth[:, :2]).prod(-1)
    union = area[:, None] + gt_area - intersection
    return intersection / union.clamp_min(torch.finfo(union.dtype).tiny)


def _match_observed_heads(item, truth, *, head_iou, match_offset):
    persons = item["boxes_pixel"].to(device="cpu", dtype=torch.float64)
    predicted = item["head_boxes_pixel"].cpu()
    observed = item["head_valid"].cpu()
    matches = torch.full((len(persons),), -1, dtype=torch.long)
    inside = _head_centers_inside(truth, persons).T
    iou = head_box_iou(predicted, truth)
    claims = (iou >= head_iou) & observed[:, None]
    weights = iou - match_offset
    eligible = claims & inside & (weights > 0)
    slots = eligible.any(1).nonzero().flatten()
    if len(slots):
        from scipy.optimize import linear_sum_assignment

        real = weights[slots].masked_fill(~eligible[slots], -torch.inf)
        # Each linked slot may stay unmatched with utility zero.
        nulls = real.new_full((len(slots), len(slots)), -torch.inf)
        nulls.diagonal().zero_()
        row, column = linear_sum_assignment(
            torch.cat((real, nulls), dim=1).numpy(), maximize=True
        )
        row, column = torch.from_numpy(row), torch.from_numpy(column)
        assigned = column < len(truth)
        matches[slots[row[assigned]]] = column[assigned]

    # An observed IoU claim reserves the annotation, including when geometry
    # or competition prevents that claim from becoming a match.
    available = ~claims.any(0)
    available[matches[matches >= 0]] = False
    remaining = available.nonzero().flatten()
    fallback = ((~observed) & (inside[:, remaining].sum(1) == 1)).nonzero().flatten()
    if len(fallback):
        choice = match_heads_to_persons(truth[remaining], persons[fallback])
        assigned = choice >= 0
        matches[fallback[assigned]] = remaining[choice[assigned]]
    return matches


@torch.no_grad()
def head_alignment(item, heads, *, settings=None):
    """Return the GT index and canonical identity for each detector slot."""
    settings = supervision_settings({} if settings is None else settings)
    persons = item["boxes_pixel"]
    if not len(persons) or not heads:
        return [-1] * len(persons), [None] * len(persons)
    truth = _head_boxes(heads)
    if "head_valid" in item:
        matches = _match_observed_heads(item, truth, **settings).tolist()
    else:
        matches = match_heads_to_persons(truth, persons).tolist()
    labels = [head_identity(heads[i]) if i >= 0 else None for i in matches]
    return matches, labels


def align_identities(item, heads, *, settings=None):
    """Label existing detections; never create, remove or move a person box."""
    _, labels = head_alignment(item, heads, settings=settings)
    return labels


def supplemental_identities(item, heads, labels):
    """Keep canonical crop IDs only where exactly one annotated head is present."""
    persons = item["boxes_pixel"]
    if not len(persons) or not heads:
        return [None] * len(persons)
    persons = persons.detach().to(device="cpu", dtype=torch.float64)
    inside = _head_centers_inside(_head_boxes(heads), persons)
    # Count every annotated head, including those assigned to another slot.
    single = inside.sum(0) == 1
    return [
        identity if valid else None
        for identity, valid in zip(labels, single, strict=True)
    ]


class TrainSupervision:
    """Train-only alignment, optionally reused across runs with identical inputs."""

    def __init__(self, data, cache, *, cache_file=None, settings=None):
        self.cache = cache
        self.settings = supervision_settings({} if settings is None else settings)
        allowed = split_image_ids(data, "train")
        self.heads = {i: data.gt_head_boxes_by_image.get(i, []) for i in allowed}
        self._ids = {}
        self._supplemental_ids = {}
        self._disjoint_heads = {}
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
            "version": ALIGNMENT_VERSION,
            "settings": self.settings,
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
        missing = image_id not in self._ids
        if missing or (supplemental and image_id not in self._supplemental_ids):
            if self._prepared:
                raise RuntimeError(f"train labels were not prepared for {image_id}")
            item = self.cache.load_geometry(self.cache.by_id[image_id])
            if missing:
                self._ids[image_id] = align_identities(
                    item, self.heads[image_id], settings=self.settings
                )
            if supplemental:
                self._supplemental_ids[image_id] = supplemental_identities(
                    item, self.heads[image_id], self._ids[image_id]
                )
        return (self._supplemental_ids if supplemental else self._ids)[image_id]

    def prepare(
        self,
        samples,
        *,
        all_train=False,
        supplemental=False,
    ):
        """Prepare canonical IDs and conservative labels for requested images."""
        required, supplemental_images = set(), set()
        for sample in samples:
            image_id = sample["query_image_id"]
            required.add(image_id)
            required.update(sample["positive_image_ids"])
        if not required <= self.heads.keys():
            raise ValueError("train supervision cannot prepare non-train images")
        if all_train:
            required = set(self.heads)
        if supplemental:
            supplemental_images = required
        missing = [
            i
            for i in self.heads
            if i in required
            and (
                i not in self._ids
                or (i in supplemental_images and i not in self._supplemental_ids)
            )
        ]
        self._prepared = False
        print(
            f"Train supervision: {len(required) - len(missing)}/{len(required)} "
            f"images cached; preparing {len(missing)} before epoch 1",
            flush=True,
        )
        try:
            for image_id in tqdm(missing, desc="prepare train supervision"):
                self._load_image_ids(
                    image_id, supplemental=image_id in supplemental_images
                )
        finally:
            self.save()
        self._prepared = True

    def identity_crops(self):
        if not self._prepared or not self.heads.keys() <= self._ids.keys():
            raise RuntimeError(
                "prepare the full train gallery before identity sampling"
            )
        crops = defaultdict(list)
        for image_id in self.heads:
            for person, identity in enumerate(self._ids[image_id]):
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

    def disjoint_head_mask(self, samples, targets):
        """Observed reference heads disjoint from every annotated head of a Subject."""
        mask = torch.zeros_like(targets, dtype=torch.bool)
        for n, sample in enumerate(samples):
            image_id = sample["query_image_id"]
            if image_id not in self._disjoint_heads:
                heads = self.heads[image_id]
                item = self.cache.load_geometry(self.cache.by_id[image_id])
                disjoint = (
                    head_box_iou(item["head_boxes_pixel"], _head_boxes(heads)) == 0
                )
                by_id = {}
                for j, head in enumerate(heads):
                    identity = head_identity(head)
                    if identity is not None:
                        by_id[identity] = (
                            by_id.get(identity, item["head_valid"]) & disjoint[:, j]
                        )
                self._disjoint_heads[image_id] = by_id
            by_id = self._disjoint_heads[image_id]
            for s, subject in enumerate(sample["subjects"]):
                required = set(map(str, subject["identity_ids"]))
                if required and required <= by_id.keys():
                    row = torch.stack([by_id[i] for i in sorted(required)]).all(0)
                    mask[n, s, : len(row)] = row
        return mask


def prepare_train_supervision(cfg):
    """Prepare reusable train labels without loading encoders or query features."""
    from rcr.proposed.cache.build import cache_paths

    cache_paths(cfg)
    data_cfg = cfg["data"]
    cache_file = cfg.get("cache", {}).get("supervision_cache")
    if cache_file is None:
        raise ValueError("prepare-supervision requires cache.supervision_cache")
    data = load_rcr_data(data_cfg["final_dir"], data_cfg["image_root"])
    cache = DetectionCache(data_cfg["detection_cache"])
    cache.check_config(cfg["detector"], current=True)
    cache.validate_gallery(data.gallery_ids)
    supervision = TrainSupervision(
        data,
        cache,
        cache_file=cache_file,
        settings=cfg.get("supervision", {}),
    )
    supervision.prepare(
        split_samples(data, "train"),
        all_train=True,
        supplemental=True,
    )
    return supervision.cache_file


def verified_text_negatives(data, train_samples):
    """Read only verified TRAIN rewrites bound to the current reference/seed pair."""
    from rcr.common.data import inference_sample, split_image_ids
    from rcr.common.io import index_unique, iter_jsonl
    from rcr.dataset.context_pairs import (
        PAIR_FILE,
        normalize_negative_change,
        pair_inputs,
    )

    path = data.final_dir / PAIR_FILE
    if not path.is_file():
        return {}
    by_id = {row["sample_id"]: row for row in train_samples}
    verified = index_unique(
        (
            row
            for row in iter_jsonl(path)
            if row["split"] == "train"
            and row["status"] == "verified"
            and row["sample_id"] in by_id
        ),
        "sample_id",
        str(path),
    )
    gallery = split_image_ids(data, "train")
    expected = {
        row["sample_id"]: row["pair_id"]
        for row in pair_inputs(
            train_samples,
            [data.images_by_id[i] for i in gallery],
            [head for i in gallery for head in data.gt_head_boxes_by_image.get(i, ())],
            {"train": list(by_id)},
        )
    }
    result = {}
    for key, row in verified.items():
        sample = by_id[key]
        if (
            row["pair_id"] != expected.get(key)
            or row["query_image_id"] != sample["query_image_id"]
            or row["target_image_id"] != sample["target_image_id"]
            or row["target_image_id"] not in sample["positive_image_ids"]
        ):
            raise ValueError(
                f"{key}: verified condition no longer matches its TRAIN pair"
            )
        negative = normalize_negative_change(
            row["negative_change"], sample["final_change"]
        )
        result[key] = {**inference_sample(sample), "final_change": negative}
    return result
