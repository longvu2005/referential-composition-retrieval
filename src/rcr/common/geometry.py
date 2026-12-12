"""Transform pixel boxes into letterbox coordinates and detection geometry."""

import torch


def letterbox_geometry(image_size, scene_size):
    """Return the integer resize and paste offset used by PIL ImageOps.pad."""
    width, height = image_size
    scene_width, scene_height = scene_size
    if width * scene_height > height * scene_width:
        resized = scene_width, max(1, round(height / width * scene_width))
    else:
        resized = max(1, round(width / height * scene_height)), scene_height
    offset = tuple(
        round((outer - inner) * 0.5)
        for outer, inner in zip(scene_size, resized, strict=True)
    )
    return resized, offset


def boxes_to_letterbox(
    boxes: torch.Tensor, image_size: tuple[int, int], scene_size: tuple[int, int]
) -> torch.Tensor:
    """Map pixel xyxy boxes to normalized ImageOps.pad letterbox coordinates."""
    width, height = image_size
    scene_width, scene_height = scene_size
    (resized_width, resized_height), (left, top) = letterbox_geometry(
        image_size, scene_size
    )
    factors = boxes.new_tensor([resized_width / width, resized_height / height] * 2)
    offset = boxes.new_tensor([left, top, left, top])
    size = boxes.new_tensor([scene_width, scene_height] * 2)
    clipped = torch.minimum(boxes.clamp_min(0), boxes.new_tensor([width, height] * 2))
    return (clipped * factors + offset) / size


def relative_detection_geometry(boxes, heads, head_valid):
    """Geometry from BPJDet boxes normalized to the whole image.

    Columns: body center (2), body size (2), head size (2), anchor x,
    relative left-right rank and head validity. The horizontal anchor is the
    head center when the head is valid. Equal anchors share their rank.
    """
    center = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    sizes = boxes[:, 2:] - boxes[:, :2]
    head_center = (heads[:, :2] + heads[:, 2:]) * 0.5
    head_size = heads[:, 2:] - heads[:, :2]
    x = torch.where(head_valid, head_center[:, 0], center[:, 0])
    from_left = 1 + (x[:, None] > x[None, :]).sum(1)
    from_right = 1 + (x[:, None] < x[None, :]).sum(1)
    relative = (from_left - from_right) / max(len(x) - 1, 1)
    geometry = torch.cat(
        (
            center,
            sizes,
            head_size,
            x[:, None],
            relative[:, None],
            head_valid[:, None].float(),
        ),
        dim=1,
    )
    return geometry, torch.stack((from_left, from_right), 1)


def normalized_detection_geometry(geometry):
    """Normalize one image's BPJDet pixel geometry for membership/context cues."""
    wh = torch.tensor(geometry["image_size"]).repeat(2)
    return relative_detection_geometry(
        geometry["boxes_pixel"].float() / wh,
        geometry["head_boxes_pixel"].float() / wh,
        geometry["head_valid"],
    )
