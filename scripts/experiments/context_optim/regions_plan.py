"""Plan pixel views of every supported candidate pair (union, upper, wide)."""

import json
from pathlib import Path

import torch

from rcr.proposed.conditions import condition
from scripts.experiments.context_optim.common import OUT, PILOT, Cohort, detections

VIEWS = ("union", "upper", "wide")


def view_boxes(a, b, size):
    w_img, h_img = size
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[2], b[2]), max(a[3], b[3])
    w, h = x1 - x0, y1 - y0

    def clip(box):
        bx0, by0, bx1, by1 = box
        bx0, by0 = max(0.0, bx0), max(0.0, by0)
        bx1, by1 = min(float(w_img), bx1), min(float(h_img), by1)
        if bx1 - bx0 < 4:
            bx1 = min(float(w_img), bx0 + 4)
        if by1 - by0 < 4:
            by1 = min(float(h_img), by0 + 4)
        return [round(bx0, 1), round(by0, 1), round(bx1, 1), round(by1, 1)]

    union = clip((x0 - 0.08 * w, y0 - 0.08 * h, x1 + 0.08 * w, y1 + 0.08 * h))
    upper = clip((x0 - 0.08 * w, y0 - 0.08 * h, x1 + 0.08 * w, y0 + 0.62 * h))
    wide = clip((x0 - 0.5 * w, y0 - 0.15 * h, x1 + 0.5 * w, y1 + 0.15 * h))
    return [union, upper, wide]


def main():
    det = detections()
    pairs = set()
    for name in ("train", "dev", "confirm", "extra"):
        for seed in (0, 21):
            cohort = Cohort(name, seed)
            for i, public in enumerate(cohort.public):
                if condition(public) is None:
                    continue
                ids = cohort.context[i].nonzero().flatten()
                if not len(ids):
                    continue
                images = cohort.images(i, ids).tolist()
                slots = cohort.output["target_slots"][i][ids].tolist()
                for image, (a, b) in zip(images, slots, strict=True):
                    pairs.add((image, min(a, b), max(a, b)))
    pairs = sorted(pairs)
    local = PILOT / "images"
    split = {}
    for sub in ("train", "val"):
        for path in (local / sub).iterdir():
            if path.suffix == ".jpg" and not path.name.startswith("._"):
                split[path.stem] = sub
    rows = []
    for image, a, b in pairs:
        image_id = det.image_ids[image]
        start = int(det.offsets[image])
        boxes = det.boxes[[start + a, start + b]].float().tolist()
        size = tuple(det.image_sizes[image].tolist())
        rows.append(
            {
                "image": image,
                "slots": [a, b],
                "path": f"{split[image_id]}/{image_id}.jpg",
                "size": list(size),
                "views": view_boxes(boxes[0], boxes[1], size),
            }
        )
    plan = {"detection_cache_id": det.cache_id, "views": VIEWS, "rows": rows}
    target = OUT / "regions/plan.json"
    target.write_text(json.dumps(plan))
    print(len(rows), "pairs", len({r["image"] for r in rows}), "images", target)


if __name__ == "__main__":
    main()
