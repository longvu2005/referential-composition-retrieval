"""Plan head and body views with their horizontal mirrors on the 768-px images.

For every eval and TRAIN-large person of the 768-px plan: a square head view
(1.4 x the BPJDet head box, centred), its mirror, the body box and its mirror.
The flip flag is the fifth box element read by remote/encode_regions.py.
A mirror-antisymmetric read e(view) - e(mirror(view)) carries left/right facing.
"""

import gzip
import json

from rcr.common.detection import DetectionCache
from scripts.experiments.context_optim.common import OUT, ROOT, detections
from scripts.experiments.context_optim.plan768 import resized, scale_box

VIEWS = ["head", "head_mirror", "body", "body_mirror"]


def head_square(head, factor=1.4):
    x0, y0, x1, y1 = head
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = factor * max(x1 - x0, y1 - y0, 4.0)
    return [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]


def main():
    pilot = detections()
    canonical = DetectionCache(ROOT / "cache/detections")
    rows = json.loads((OUT / "regions/plan-768.json").read_text())["rows"]
    original = {r["path"]: None for r in rows}
    sizes = {}
    for r in json.loads((OUT / "regions/plan.json").read_text())["rows"]:
        sizes[r["path"]] = r["size"]
    for r in json.loads((OUT / "regions/plan-train-large.json").read_text())["rows"]:
        sizes[r["path"]] = r["size"]
    out = []
    for r in rows:
        kind = r["key"][0]
        if not kind.endswith("person"):
            continue
        _, image, slot = r["key"]
        if kind == "eval-person":
            cache, index = pilot, image
        else:
            cache, index = canonical, canonical.by_id[image]
        flat = int(cache.offsets[index]) + slot
        body = cache.boxes[flat].float().tolist()
        head = (
            cache.head_boxes[flat].float().tolist()
            if bool(cache.head_valid[flat])
            else None
        )
        size, s = resized(sizes[r["path"]])
        if list(size) != list(r["size"]):
            raise ValueError(f"size mismatch for {r['path']}")
        head_box = scale_box(head_square(head) if head else body, s, size)
        body_box = scale_box(body, s, size)
        out.append(
            {
                "key": r["key"],
                "path": r["path"],
                "size": r["size"],
                "head_valid": head is not None,
                "views": [head_box, [*head_box, 1], body_box, [*body_box, 1]],
            }
        )
    plan = {
        "detection_cache_id": pilot.cache_id,
        "canonical_cache_id": canonical.cache_id,
        "views": VIEWS,
        "rows": out,
    }
    (OUT / "regions/plan-mirror.json").write_text(json.dumps(plan))
    with gzip.open(OUT / "regions/plan-mirror.json.gz", "wt") as handle:
        json.dump(
            {
                "detection_cache_id": pilot.cache_id,
                "views": VIEWS,
                "rows": [
                    {"path": r["path"], "size": r["size"], "views": r["views"]}
                    for r in out
                ],
            },
            handle,
        )
    print(
        len(out),
        "people;",
        sum(r["head_valid"] for r in out),
        "with heads;",
        len(original),
        "plan paths",
    )


if __name__ == "__main__":
    main()
