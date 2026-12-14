"""TRAIN head-ID alignment to BPJDet slots, separate from visual caches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from rcr.common.config import supervision_settings
from rcr.common.data import load_rcr_data, split_image_ids
from rcr.common.detection import DetectionCache
from rcr.common.io import atomic_write_text

if TYPE_CHECKING:
    from rcr.common.data import RCRData

ALIGNMENT_VERSION = "train-head-alignment-v7"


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


def head_identity(head: Tensor) -> str | None:
    """Normalize an annotated head identity, returning None for an unknown ID."""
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


def _match_observed_heads(item, truth, *, head_iou_threshold, unmatched_score_offset):
    persons = item["boxes_pixel"].to(device="cpu", dtype=torch.float64)
    predicted = item["head_boxes_pixel"].cpu()
    observed = item["head_valid"].cpu()
    matches = torch.full((len(persons),), -1, dtype=torch.long)
    inside = _head_centers_inside(truth, persons).T
    iou = head_box_iou(predicted, truth)
    claims = (iou >= head_iou_threshold) & observed[:, None]
    weights = iou - unmatched_score_offset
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
def head_alignment(
    item: dict, heads: Tensor, *, settings: dict | None = None
) -> tuple[list[int], list[str | None]]:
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


def align_identities(
    item: dict, heads: Tensor, *, settings: dict | None = None
) -> list:
    """Label existing detections; never create, remove or move a person box."""
    _, labels = head_alignment(item, heads, settings=settings)
    return labels


class TrainIdentityLabels:
    """Canonical TRAIN head identities per detection slot, cached by input digest."""

    def __init__(self, data, detections, *, settings, cache_file=None, read_only=False):
        self.read_only = read_only
        self.detections = detections
        self.settings = supervision_settings(settings)
        self.allowed = set(split_image_ids(data, "train"))
        self.heads = {
            image: data.gt_head_boxes_by_image.get(image, []) for image in self.allowed
        }
        self.cache_file = None if cache_file is None else Path(cache_file)
        signature = {
            "version": ALIGNMENT_VERSION,
            "settings": {
                "head_iou": self.settings["head_iou_threshold"],
                "match_offset": self.settings["unmatched_score_offset"],
            },
            "detection_cache_id": detections.cache_id,
            "images": sorted(
                [image, data.images_by_id[image]["path"], self.heads[image]]
                for image in self.allowed
            ),
        }
        self.key = hashlib.sha256(
            json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self._labels = {}
        if self.cache_file is not None and self.cache_file.is_file():
            stored = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if stored.get("key") == self.key:
                self._labels = stored["identities"]
        self._saved = len(self._labels)

    def __call__(self, image_index):
        """Identity strings (or None) for every slot of one TRAIN image."""
        image = self.detections.image_ids[image_index]
        if image not in self.allowed:
            raise ValueError("identity supervision is restricted to TRAIN images")
        if image not in self._labels:
            if self.read_only:
                raise ValueError("read-only TRAIN supervision cache is incomplete")
            self._labels[image] = align_identities(
                self.detections.load_geometry(image_index),
                self.heads[image],
                settings=self.settings,
            )
        return self._labels[image]

    def save(self) -> None:
        """Atomically serialize a frozen artifact."""
        if (
            self.read_only
            or self.cache_file is None
            or len(self._labels) == self._saved
        ):
            return
        atomic_write_text(
            self.cache_file,
            json.dumps(
                {"key": self.key, "identities": self._labels}, separators=(",", ":")
            )
            + "\n",
        )
        self._saved = len(self._labels)


def identity_codes(data: RCRData) -> dict[str, int]:
    """Positive integer codes for every annotated identity; 0 means unknown."""
    identities = sorted(
        {
            str(box["identity_id"])
            for image in split_image_ids(data, "train")
            for boxes in [data.gt_head_boxes_by_image.get(image, [])]
            for box in boxes
            if box.get("identity_id") is not None
        }
    )
    return {identity: i + 1 for i, identity in enumerate(identities)}


def prepare_train_supervision(cfg: dict) -> Path:
    """Align TRAIN head IDs to detection slots without loading encoders."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    data_cfg = cfg["data"]
    cache_file = cfg["supervision"]["cache_path"]
    if cache_file is None:
        raise ValueError("build-identity-supervision requires supervision.cache_path")
    data = load_rcr_data(
        data_cfg["final_dir"], data_cfg["image_root"], splits=("train",)
    )
    detections = DetectionCache(data_cfg["detection_cache"])
    detections.check_config(cfg["detector"])
    detections.validate_gallery(data.gallery_ids)
    labels = TrainIdentityLabels(
        data,
        detections,
        settings=cfg["supervision"],
        cache_file=cache_file,
        read_only=cfg["runtime"]["shared_features_read_only"],
    )
    for image in split_image_ids(data, "train"):
        labels(detections.by_id[image])
    labels.save()
    from rcr.common.provenance import artifact_provenance, record_artifact

    if not cfg["runtime"]["shared_features_read_only"]:
        record_artifact(cache_file, artifact_provenance(cfg, "cpu", seeds={}))
    print(f"Saved TRAIN identity alignment: {cache_file}", flush=True)
    return Path(cache_file)
