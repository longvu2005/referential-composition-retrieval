"""Plan pair and person views on the uploaded 768-px images for eval cohorts and TRAIN-large."""

import gzip
import json

from scripts.experiments.context_optim.common import OUT, detections

LONG_SIDE = 768


def resized(size):
    w, h = size
    s = min(1.0, LONG_SIDE / max(w, h))
    return (round(w * s), round(h * s)) if s < 1 else (w, h), s


def scale_box(box, s, size):
    w, h = size
    x0, y0, x1, y1 = (v * s for v in box)
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)
    return [round(x0, 1), round(y0, 1), round(max(x1, x0 + 2), 1), round(max(y1, y0 + 2), 1)]


def person_boxes(body):
    x0, y0, x1, y1 = body
    w, h = x1 - x0, y1 - y0
    return [
        [x0, y0, x1, y1],
        [x0 - 0.25 * w, y0 - 0.08 * h, x1 + 0.25 * w, y1 + 0.08 * h],
        [x0 - 0.15 * w, y0 - 0.05 * h, x1 + 0.15 * w, y0 + 0.58 * h],
    ]


def main():
    det = detections()
    rows, people = [], {}
    evaluation = json.loads((OUT / "regions/plan.json").read_text())["rows"]
    for r in evaluation:
        size, s = resized(r["size"])
        rows.append({"key": ["eval-pair", r["image"], *r["slots"]], "path": r["path"], "size": list(size),
                     "views": [scale_box(b, s, size) for b in r["views"]]})
        start = int(det.offsets[r["image"]])
        for slot in r["slots"]:
            key = ("eval-person", r["image"], slot)
            if key not in people:
                body = det.boxes[start + slot].float().tolist()
                people[key] = {"key": list(key), "path": r["path"], "size": list(size),
                               "views": [scale_box(b, s, size) for b in person_boxes(body)]}
    train = json.loads((OUT / "regions/plan-train-large.json").read_text())["rows"]
    for r in train:
        size, s = resized(r["size"])
        rows.append({"key": ["train-pair", r["image_id"], *r["slots"]], "path": r["path"], "size": list(size),
                     "views": [scale_box(b, s, size) for b in r["views"]]})
        for slot, body in zip(r["slots"], r["bodies"], strict=True):
            key = ("train-person", r["image_id"], slot)
            if key not in people:
                people[key] = {"key": list(key), "path": r["path"], "size": list(size),
                               "views": [scale_box(b, s, size) for b in person_boxes(body)]}
    rows.extend(people.values())
    images = {}
    for r in rows:
        images.setdefault(r["path"], r["size"])
    for path, size in sorted(images.items()):
        whole = [0.0, 0.0, float(size[0]), float(size[1])]
        rows.append({"key": ["image", path], "path": path, "size": size, "views": [whole, whole, whole]})
    plan = {"detection_cache_id": det.cache_id, "views": ["v0", "v1", "v2"], "rows": rows}
    (OUT / "regions/plan-768.json").write_text(json.dumps(plan))
    with gzip.open(OUT / "regions/plan-768.json.gz", "wt") as handle:
        json.dump({"detection_cache_id": det.cache_id, "views": plan["views"],
                   "rows": [{"path": r["path"], "size": r["size"], "views": r["views"]} for r in rows]}, handle)
    print(len(rows), "rows;", sum(r["key"][0].endswith("pair") for r in rows), "pairs;", len(people), "people;",
          len({r["path"] for r in rows}), "images")


if __name__ == "__main__":
    main()
