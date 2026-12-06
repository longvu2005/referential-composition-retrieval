"""Frozen BPJDet-S Body–Head detector and deterministic person-slot construction."""

import errno
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from rcr.common.io import sha256_file

SOURCE = "https://github.com/hnuzhy/BPJDet.git"
REVISION = "06821caaeb3daa7fc28867abd32685135ad2cbaf"
WEIGHTS_REVISION = "dabf926169cb6f97bce59b50a0fcf936daf215c9"
WEIGHTS = "ch_head_s_1536_e150_best_mMR.pt"
SHA256 = "07fc13937ae8c530ebe45ec78e1646f7edd298796c7b84f33a87f8c3c83affa0"
MODEL = "BPJDet-S-CrowdHuman-head"


def validate_config(spec):
    if spec.get("model") != MODEL:
        raise ValueError("new detections require BPJDet-S Body–Head")
    size = spec.get("image_size")
    if type(size) is not int or size <= 0 or size % 64:
        raise ValueError("BPJDet-S image_size must be a positive multiple of 64")
    for key in (
        "body_threshold",
        "head_threshold",
        "body_iou",
        "head_iou",
        "head_inside",
    ):
        value = spec.get(key)
        if type(value) not in (float, int) or not 0 < value < 1:
            raise ValueError(f"detector.{key} must be between zero and one")


def prepare():
    """Fetch the exact upstream implementation and verify its serialized weights."""
    from huggingface_hub import hf_hub_download

    source = Path("third_party/BPJDet").resolve()
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=source.parent) as tmp:
            checkout = Path(tmp) / "source"
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            subprocess.run(
                ["git", "-C", str(checkout), "fetch", "--depth=1", SOURCE, REVISION],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "checkout",
                    "-q",
                    "--detach",
                    "FETCH_HEAD",
                ],
                check=True,
            )
            try:
                checkout.rename(source)
            except OSError as error:
                # Another process may finish preparing the same pinned checkout.
                if (
                    error.errno not in (errno.EEXIST, errno.ENOTEMPTY)
                    or not source.is_dir()
                ):
                    raise
    git = ["git", "-C", str(source)]
    if (
        subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        != REVISION
    ):
        raise ValueError(f"BPJDet checkout must be at {REVISION}: {source}")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--"], check=True)
    checkpoint = Path(
        hf_hub_download("HoyerChou/BPJDet", WEIGHTS, revision=WEIGHTS_REVISION)
    )
    if sha256_file(checkpoint) != SHA256:
        raise ValueError("BPJDet checkpoint checksum mismatch")
    return source, checkpoint


def load_model(device):
    source, checkpoint = prepare()
    # The authors serialize their network classes. Only load the pinned bytes.
    sys.path.insert(0, str(source))
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = state.get("ema") or state["model"]
    finally:
        sys.path.remove(str(source))
    model = model.float().to(device).eval().requires_grad_(False)
    # Upstream stores grids in a plain list. Rebuild them on the input device,
    # including when the first image matches the grid shape saved in the file.
    detector = model.model[-1]
    detector.grid = [torch.empty(0) for _ in detector.grid]
    return model


def _iou_one(box, others):
    intersection = (
        (torch.minimum(box[2:], others[:, 2:]) - torch.maximum(box[:2], others[:, :2]))
        .clamp_min(0)
        .prod(1)
    )
    union = (
        (box[2:] - box[:2]).prod()
        + (others[:, 2:] - others[:, :2]).prod(1)
        - intersection
    )
    return intersection / union.clamp_min(1e-8)


def _contains(boxes, points):
    return ((points >= boxes[..., :2]) & (points <= boxes[..., 2:])).all(-1)


def _link_heads(body, predicted, heads, centers, spec):
    """Link each observation to the nearest eligible BPJDet head prediction."""
    size = heads[:, 2:] - heads[:, :2]
    delta = centers[:, None] - predicted[None]
    overlap = (
        torch.minimum(heads[:, None, 2:], body[None, :, 2:])
        - torch.maximum(heads[:, None, :2], body[None, :, :2])
    ).clamp_min(0)
    eligible = (overlap.prod(-1) > spec["head_inside"] * size.prod(-1)[:, None]) & (
        delta.abs() <= size[:, None]
    ).all(-1)
    distance, nearest = delta.square().sum(-1).masked_fill(~eligible, torch.inf).min(1)
    linked_points = predicted[nearest]
    inside = _contains(heads, linked_points)
    owners = body.new_full((len(body),), -1, dtype=torch.long)
    kept = []
    head_iou = spec.get("head_iou", 1.0)
    for head in distance.isfinite().nonzero().flatten().tolist():
        slot = nearest[head]
        if owners[slot] >= 0:
            continue
        # Only accepted links can suppress a head. Retain overlapping heads
        # when both regressed centers point to exclusive parts of their boxes.
        if kept:
            kept_boxes = heads[kept]
            distinct = (
                inside[head]
                & inside[kept]
                & ~_contains(kept_boxes, linked_points[head])
                & ~_contains(heads[head], linked_points[kept])
            )
            if ((_iou_one(heads[head], kept_boxes) > head_iou) & ~distinct).any():
                continue
        owners[slot] = head
        kept.append(head)
    return owners


def person_slots(body, scores, offsets, heads, spec, *, head_centers=None):
    """Pair confidence-ordered heads, then suppress duplicate body slots.

    ``offsets`` are decoded head centers. The optional ``head_centers`` keeps
    the centers of raw head detections when their crop boxes have been clipped.
    """
    order = scores.argsort(descending=True, stable=True)
    owners = body.new_full((len(body),), -1, dtype=torch.long)
    if len(body) and len(heads):
        centers = (
            (heads[:, :2] + heads[:, 2:]) / 2 if head_centers is None else head_centers
        )
        owners[order] = _link_heads(body[order], offsets[order], heads, centers, spec)
    # Prefer a linked proposal when overlap has no evidence of two people.
    order = order[(owners[order] >= 0).long().argsort(descending=True, stable=True)]
    keep = []
    while len(order):
        first, rest = order[0], order[1:]
        keep.append(first)
        distinct = (owners[first] >= 0) & (owners[rest] >= 0)
        duplicate = _iou_one(body[first], body[rest]) > spec["body_iou"]
        order = rest[~(duplicate & ~distinct)]
    indices = torch.stack(keep) if keep else owners[:0]
    owners = owners[indices]
    valid = owners >= 0
    paired = torch.zeros_like(body[indices])
    paired[valid] = heads[owners[valid]]
    return body[indices], paired, valid


@torch.inference_mode()
def detect_persons(model, image, device, spec):
    # Upstream model imports its pinned letterbox implementation on load.
    from utils.augmentations import letterbox

    pixels, gain, pad = letterbox(
        np.asarray(image), spec["image_size"], stride=int(model.stride.max())
    )
    tensor = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1))).to(
        device
    )
    prediction = model(tensor.float().div_(255).unsqueeze(0), augment=False)[0][0]
    if prediction.ndim != 2 or prediction.shape[-1] != 9:
        raise ValueError(
            "BPJDet Body–Head must output boxes, two classes and a head center"
        )
    rows = (
        prediction[
            prediction[:, 4] > min(spec["body_threshold"], spec["head_threshold"])
        ]
        .float()
        .cpu()
    )
    confidence, labels = rows[:, 5:7].max(1)
    confidence *= rows[:, 4]
    half_size = rows[:, 2:4] / 2
    boxes = torch.cat((rows[:, :2] - half_size, rows[:, :2] + half_size), 1)
    shift, scale = rows.new_tensor(pad), rows.new_tensor(gain)
    boxes = (boxes - shift.repeat(2)) / scale.repeat(2)
    finite = torch.isfinite(boxes).all(1) & torch.isfinite(confidence)
    boxes[:, ::2].clamp_(0, image.width)
    boxes[:, 1::2].clamp_(0, image.height)
    # PIL rounds coordinates when extracting crops.
    visible = finite & (boxes[:, 2:].round() > boxes[:, :2].round()).all(1)
    body = visible & (labels == 0) & (confidence > spec["body_threshold"])
    head = visible & (labels == 1) & (confidence > spec["head_threshold"])
    head_order = head.nonzero().flatten()
    head_order = head_order[
        confidence[head_order].argsort(descending=True, stable=True)
    ]
    # The pinned model already decoded the offsets to absolute letterbox pixels.
    offsets = (rows[body, 7:9] - shift) / scale
    return person_slots(
        boxes[body],
        confidence[body],
        offsets,
        boxes[head_order],
        spec,
        head_centers=(rows[head_order, :2] - shift) / scale,
    )
