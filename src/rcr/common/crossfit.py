"""The architecture's identity-, album- and image-disjoint five-fold rule."""

from collections import Counter

from rcr.common.albums import album
from rcr.common.torch_io import tensor_digest


def crossfit_folds(samples, num_folds=5):
    """Join Subject identities and reference/all-positive albums, then balance."""
    if num_folds != 5:
        raise ValueError("architecture cross-fitting requires five folds")
    parent, units, images = {}, {}, {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    for row in samples:
        sid = row["sample_id"]
        ids = {str(i) for s in row["subjects"] for i in s["identity_ids"]}
        pictures = {
            row["query_image_id"],
            row["target_image_id"],
            *row["positive_image_ids"],
        }
        linked = sorted(
            {*("identity:" + i for i in ids), *("album:" + album(i) for i in pictures)}
        )
        if not ids or sid in units:
            raise ValueError(
                "cross-fit requires distinct TRAIN queries with identities"
            )
        units[sid], images[sid] = linked, pictures
        for unit in linked:
            a, b = find(linked[0]), find(unit)
            parent[max(a, b)] = min(a, b)
    components = {sid: find(linked[0]) for sid, linked in units.items()}
    counts = Counter(components.values())
    if len(counts) < num_folds:
        raise ValueError("cross-fit requires at least five disjoint components")
    loads, assignment = [0] * 5, {}
    for component, count in sorted(
        counts.items(), key=lambda item: (-item[1], item[0])
    ):
        fold = min(range(5), key=lambda k: (loads[k], k))
        assignment[component] = fold
        loads[fold] += count
    result = {sid: assignment[c] for sid, c in components.items()}
    seen = {}
    for sid, linked in units.items():
        for unit in [*linked, *("image:" + i for i in images[sid])]:
            if unit in seen and seen[unit] != result[sid]:
                raise AssertionError("cross-fit identities, albums or images overlap")
            seen[unit] = result[sid]
    return result, tensor_digest({"folds": result, "components": components})
