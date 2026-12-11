"""Album names and connected components shared by split and bootstrap protocols."""

import hashlib

import numpy as np


def album(image_id):
    return image_id.split("_", 1)[0]


def album_bucket(component, modulus):
    """Deterministic TRAIN calibration bucket of an album component."""
    return int(hashlib.sha256(component.encode()).hexdigest(), 16) % modulus == 0


def album_components(samples, image_ids=None):
    """Link reference, target and positive albums; retain deterministic representatives.

    Return one representative per query, or per supplied image. Unlinked gallery
    albums are singleton components. Union order preserves the original protocol.
    """
    samples = list(samples)
    images = (
        [s["query_image_id"] for s in samples] if image_ids is None else list(image_ids)
    )
    parents = {album(i): album(i) for i in images}

    def root(a):
        while parents[a] != a:
            parents[a] = parents[parents[a]]
            a = parents[a]
        return a

    for sample in samples:
        linked = sorted(
            {
                album(i)
                for i in (
                    sample["query_image_id"],
                    sample["target_image_id"],
                    *sample["positive_image_ids"],
                )
            }
        )
        for a in linked:
            parents.setdefault(a, a)
        for a in linked[1:]:
            parents[root(a)] = root(linked[0])
    return np.array([root(album(i)) for i in images])
