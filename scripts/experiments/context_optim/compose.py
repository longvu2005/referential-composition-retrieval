"""Compose H_ctx from A4 parts with a capped geometry reward and added evidence."""

import torch

from rcr.proposed.contracts import HYBRID_WEIGHTS, LOCAL_BODY_WEIGHT, LOCAL_HEAD_WEIGHT


def a4_terms(features):
    ix = {k: j for j, k in enumerate(features["names"])}
    x = features["x"]
    local = LOCAL_BODY_WEIGHT * x[..., ix["a4_body"]] + LOCAL_HEAD_WEIGHT * x[..., ix["a4_head"]]
    appearance = (
        HYBRID_WEIGHTS["local"] * local
        + HYBRID_WEIGHTS["local_scene_delta"] * x[..., ix["a4_delta"]]
        + HYBRID_WEIGHTS["role_margin"] * x[..., ix["a4_margin"]]
    )
    horizontal = HYBRID_WEIGHTS["horizontal"] * x[..., ix["a4_horizontal"]]
    position = HYBRID_WEIGHTS["position"] * x[..., ix["a4_position"]]
    return appearance, horizontal, position


def compose(features, *, cap=None, appearance_scale=1.0, position_cap=None):
    """A4 with the spatial reward capped at `cap` (violations kept)."""
    appearance, horizontal, position = a4_terms(features)
    if cap is not None:
        horizontal = horizontal.clamp_max(cap)
    if position_cap is not None:
        position = position.clamp_max(position_cap)
    return appearance_scale * appearance + horizontal + position
