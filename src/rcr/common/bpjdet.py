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
    return model.float().to(device).eval().requires_grad_(False)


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


def person_slots(body, scores, offsets, heads, spec):
    """Resolve BPJDet's predicted head centers against observed heads before body NMS.

    Head proposals already went through head NMS. Near-identical bodies may be
    different people when they point to distinct, non-overlapping head detections.
    """
    owners = torch.full((len(body),), -1, dtype=torch.long)
    if len(body) and len(heads):
        size = heads[:, 2:] - heads[:, :2]
        center = (heads[:, :2] + heads[:, 2:]) / 2
        # Each observed head proposes the body with the nearest regressed head
        # center, as in BPJDet. Ties use body confidence and then detector order.
        order = scores.argsort(descending=True, stable=True)
        distance = torch.cdist(
            center, offsets[order], compute_mode="donot_use_mm_for_euclid_dist"
        )
        nearest = order[distance.argmin(1)]
        candidates = body[nearest]
        overlap = (
            torch.minimum(candidates[:, 2:], heads[:, 2:])
            - torch.maximum(candidates[:, :2], heads[:, :2])
        ).clamp_min(0)
        eligible = (overlap.prod(1) > spec["head_inside"] * size.prod(1)) & (
            (offsets[nearest] - center).abs() <= size
        ).all(1)
        observed = eligible.nonzero().flatten()
        claimed = nearest[observed]
        # Multiple credible heads for one proposal cannot identify its owner.
        unique = torch.bincount(claimed, minlength=len(body))[claimed] == 1
        owners[claimed[unique]] = observed[unique]
    # Prefer a verified head-bearing proposal to an otherwise duplicate body.
    order = scores.argsort(descending=True, stable=True)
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
    from torchvision.ops import nms

    # Upstream model imports its pinned letterbox implementation on load.
    from utils.augmentations import letterbox

    pixels, gain, pad = letterbox(
        np.asarray(image), spec["image_size"], stride=int(model.stride.max())
    )
    tensor = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1))).to(
        device
    )
    prediction = model(tensor.float().div_(255).unsqueeze(0), augment=False)[0][0]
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
    boxes[:, ::2].clamp_(0, image.width)
    boxes[:, 1::2].clamp_(0, image.height)
    # PIL rounds coordinates when extracting crops.
    visible = (boxes[:, 2:].round() > boxes[:, :2].round()).all(1)
    body = visible & (labels == 0) & (confidence > spec["body_threshold"])
    head = visible & (labels == 1) & (confidence > spec["head_threshold"])
    heads = boxes[head]
    heads = heads[nms(heads, confidence[head], spec["head_iou"])]
    offsets = (rows[body, 7:9] - shift) / scale
    return person_slots(boxes[body], confidence[body], offsets, heads, spec)
