"""Coordinate transforms for full-image letterboxing; independent of encoders."""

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


def boxes_to_scene(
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
