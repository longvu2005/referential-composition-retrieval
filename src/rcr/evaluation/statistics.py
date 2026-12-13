"""Paired connected-album inference, conditional on the fitted seeds supplied."""

import numpy as np

from rcr.dataset.cases import CASE_TYPES


def album_bootstrap(delta, cases, albums, *, draws=8000, seed=94):
    """Resample whole clusters; recompute each case mean and Macro on every draw.

    ``delta`` is already the mean paired per-query AP difference over fit seeds.
    Returned estimates/intervals are percentage points without display rounding.
    Case and Macro intervals omit only draws without their required cases.
    """
    delta = np.asarray(delta, dtype=np.float64)
    cases, albums = np.asarray(cases), np.asarray(albums)
    if (
        delta.ndim != 1
        or cases.shape != delta.shape
        or albums.shape != delta.shape
        or not np.isfinite(delta).all()
        or not set(cases) <= set(CASE_TYPES)
        or type(draws) is not int
        or draws < 1
    ):
        raise ValueError(
            "bootstrap requires aligned finite vectors/cases and draws > 0"
        )
    _, inverse = np.unique(albums, return_inverse=True)
    clusters = len(np.unique(inverse))
    result = {"n": len(delta), "albums": clusters, "draws": draws, "seed": seed}
    if not len(delta):
        picks = np.empty((draws, 0), dtype=int)
    else:
        picks = np.random.default_rng(seed).integers(clusters, size=(draws, clusters))

    def means(use):
        counts = np.bincount(inverse[use], minlength=clusters)
        sums = np.bincount(inverse[use], weights=delta[use], minlength=clusters)
        denominator = counts[picks].sum(1)
        values = np.full(draws, np.nan)
        valid = denominator > 0
        values[valid] = sums[picks].sum(1)[valid] / denominator[valid]
        return values

    def entry(point, values):
        valid = np.isfinite(values)
        return {
            "delta_points": None if point is None else 100 * float(point),
            "ci95": (100 * np.quantile(values[valid], [0.025, 0.975])).tolist()
            if valid.any()
            else None,
            "valid_draws": int(valid.sum()),
            "invalid_draws": int((~valid).sum()),
            "excluded_fraction": float((~valid).mean()),
        }

    result.update(
        entry(delta.mean() if len(delta) else None, means(np.ones(len(delta), bool)))
    )
    parts, points = [], []
    result["by_case"] = {}
    for case in CASE_TYPES:
        use = cases == case
        values = means(use)
        point = delta[use].mean() if use.any() else None
        result["by_case"][case] = {"n": int(use.sum()), **entry(point, values)}
        parts.append(values)
        points.append(point)
    # NaN propagates missing cases; never average case CI endpoints.
    result["macro"] = entry(
        np.mean(points) if all(p is not None for p in points) else None,
        np.mean(parts, axis=0),
    )
    result["limitation"] = (
        "conditional on fitted seeds; cluster CI is not training-seed variability; "
        "few clusters or many invalid draws limit inference"
    )
    return result
