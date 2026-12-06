"""One H_ctx function for both crop orders, with order mixing.

Every term is computed for the bound order (channel 0) and the swapped order
(channel 1) by the same function. Order mixing keeps a single function:

    H'(x, y) = (1 + g) / 2 * H(x, y) + (1 - g) / 2 * H(y, x)

so H_unbound = mean of the two orders is unchanged, and only the share of the
antisymmetric (role-order) part changes. ``g`` < 1 shrinks the role-order offset
that otherwise pushes the locked tanh readout into saturation; the sign of
H(correct roles) - H(swapped roles) is preserved for g > 0.
"""

import torch

from scripts.experiments.context_optim.features import TYPE_NAMES
from scripts.experiments.context_optim.signals import h_from


def mix(x, g):
    if not torch.is_tensor(g):
        return (1 + g) / 2 * x + (1 - g) / 2 * x.flip(-1)
    g = g.view(-1, *([1] * (x.dim() - 1)))
    return (1 + g) / 2 * x + (1 - g) / 2 * x.flip(-1)


def mix_signed(x, positive, negative):
    """H'(order) = S + phi(A(order)), phi(a) = positive*a if a > 0 else negative*a.

    S is the order mean and A(order) = (x(order) - x(other order)) / 2, so the
    swapped channel is S + phi(-A): one function of the ordered pair.
    """
    s = x.mean(-1)
    a = (x[..., 0] - x[..., 1]) / 2

    def phi(v):
        return torch.where(v > 0, positive * v, negative * v)

    return torch.stack((s + phi(a), s + phi(-a)), -1)


def per_query(pool, default, by_type=None):
    """Query-level mixing share from public query types (first matching type wins)."""
    types = pool["types"]
    g = torch.full((len(types),), float(default))
    for name, value in reversed(list((by_type or {}).items())):
        g = torch.where(types[:, TYPE_NAMES.index(name)], torch.tensor(float(value)), g)
    return g


def compose(pool, recipe, sigma):
    """Recipe keys: weights (sigma units, as h_from), cap, g_app, g_geo, g_pos,
    g_other, app_by_type, geo_by_type, g_app_neg, g_geo_neg, symmetric (signal names
    read as the mean of both orders), scale_by_type, query_spread and scale.

    Without ``g_pos`` the A4 position cue mixes with the horizontal term (share g_geo).
    """
    weights = recipe.get("weights", {})
    appearance = recipe.get("appearance", 1.0) * pool["appearance"]
    horizontal = pool["horizontal"]
    if recipe.get("cap", 0.0) is not None:
        horizontal = horizontal.clamp_max(recipe.get("cap", 0.0))
    position = pool["position"]
    geometry = horizontal if "g_pos" in recipe else horizontal + position
    rest = dict(pool)
    for name in recipe.get("symmetric", ()):
        # Order-free reading of a signal: the mean of both crop orders.
        rest[name] = pool[name].mean(-1, keepdim=True).expand_as(pool[name])
    rest["appearance"] = torch.zeros_like(appearance)
    rest["horizontal"] = torch.zeros_like(geometry)
    rest["position"] = torch.zeros_like(geometry)
    other = h_from(rest, {"weights": weights, "cap": None}, sigma)
    g_geo = per_query(pool, recipe.get("g_geo", 1.0), recipe.get("geo_by_type"))
    if "g_app_neg" in recipe:
        app = mix_signed(appearance, recipe.get("g_app", 1.0), recipe["g_app_neg"])
    else:
        app = mix(
            appearance,
            per_query(pool, recipe.get("g_app", 1.0), recipe.get("app_by_type")),
        )
    if "g_geo_neg" in recipe:
        geo = mix_signed(geometry, recipe.get("g_geo", 1.0), recipe["g_geo_neg"])
    else:
        geo = mix(geometry, g_geo)
    h = app + geo + mix(other, recipe.get("g_other", 1.0))
    if "g_pos" in recipe:
        h = h + mix(position, recipe["g_pos"])
    if recipe.get("query_spread"):
        # Per-query scale so the bound-order spread over the support is
        # query_spread * sigma (same factor for both orders).
        support = pool["support_mask"]
        hb = h[..., 0].masked_fill(~support, float("nan"))
        spread = torch.from_numpy(
            __import__("numpy").nanstd(hb.numpy(), axis=1)
        ).nan_to_num(0.0)
        factor = (recipe["query_spread"] * sigma / spread.clamp_min(1e-6)).clamp_max(
            recipe.get("max_factor", 4.0)
        )
        factor = torch.where(spread > 0, factor, torch.ones_like(factor))
        h = h * factor[:, None, None]
    if recipe.get("scale_by_type"):
        h = h * per_query(pool, 1.0, recipe["scale_by_type"])[:, None, None]
    return recipe.get("scale", 1.0) * h
