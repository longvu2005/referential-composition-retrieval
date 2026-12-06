"""Plan per-person thumbnail views (wide body, upper body) of assigned targets."""

import gzip
import json

from rcr.common.geometry import letterbox_geometry
from rcr.proposed.conditions import condition
from scripts.experiments.context_optim.common import OUT, Cohort, detections

VIEWS = ("person_wide", "person_upper")


def main():
    det = detections()
    people = set()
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
                for image, pair in zip(images, slots, strict=True):
                    people.update((image, s) for s in pair)
    paths = {
        r["image"]: r["path"]
        for r in json.loads((OUT / "regions/plan-thumb.json").read_text())["rows"]
    }
    rows = []
    for image, slot in sorted(people):
        size = tuple(det.image_sizes[image].tolist())
        (rw, rh), (left, top) = letterbox_geometry(size, (256, 256))
        fx, fy = rw / size[0], rh / size[1]
        x0, y0, x1, y1 = det.boxes[int(det.offsets[image]) + slot].float().tolist()
        w, h = x1 - x0, y1 - y0
        boxes = [
            (x0 - 0.25 * w, y0 - 0.08 * h, x1 + 0.25 * w, y1 + 0.08 * h),
            (x0 - 0.15 * w, y0 - 0.05 * h, x1 + 0.15 * w, y0 + 0.58 * h),
        ]
        views = []
        for bx0, by0, bx1, by1 in boxes:
            bx0, by0 = max(0.0, bx0), max(0.0, by0)
            bx1, by1 = min(float(size[0]), bx1), min(float(size[1]), by1)
            v = [bx0 * fx + left, by0 * fy + top, bx1 * fx + left, by1 * fy + top]
            v[2], v[3] = max(v[2], v[0] + 2), max(v[3], v[1] + 2)
            views.append([round(t, 2) for t in v])
        rows.append({"image": image, "slots": [slot, slot], "path": paths[image], "size": [256, 256], "views": views})
    plan = {"detection_cache_id": det.cache_id, "views": VIEWS, "rows": rows}
    with gzip.open(OUT / "regions/plan-person-thumb.json.gz", "wt") as handle:
        json.dump(plan, handle)
    (OUT / "regions/plan-person-thumb.json").write_text(json.dumps(plan))
    print(len(rows), "assigned people")


if __name__ == "__main__":
    main()
