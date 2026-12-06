"""Plan region views of reviewed candidates for canonical TRAIN RELATIONAL/DUAL queries.

Slots of the two Subjects come from GT head alignment to the canonical BPJDet
cache (TRAIN supervision only). Labels are reviewed Full Positives versus the
other reviewed same-identity candidates of the same query.
"""

import json

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_optim.common import OUT, ROOT
from scripts.experiments.context_optim.regions_plan import view_boxes

CAP = 200


def main():
    data = load_rcr_data(ROOT / "dataset/data/final")
    det = DetectionCache(ROOT / "cache/detections")
    reviewed = {}
    with open(ROOT / "dataset/data/work/positives/positive_set_input.jsonl") as handle:
        for line in handle:
            item = json.loads(line)
            if item["sample_id"].startswith("train__") and item["case_type"] in ("RELATIONAL", "DUAL"):
                reviewed[item["sample_id"]] = [c["image_id"] for c in item["candidates"]][:CAP]
    samples = {s["sample_id"]: s for s in data.samples}
    labels_cache = {}

    def labels(image_id):
        if image_id not in labels_cache:
            k = det.by_id[image_id]
            labels_cache[image_id] = align_identities(
                det.load_geometry(k), data.gt_head_boxes_by_image.get(image_id, []), settings={"head_iou": 0.5}
            )
        return labels_cache[image_id]

    rows, queries = [], []
    for sid, candidates in sorted(reviewed.items()):
        sample = samples[sid]
        ids = [s["identity_ids"] for s in sample["subjects"]]
        if len(ids) != 2 or any(len(i) != 1 for i in ids):
            continue
        positives = set(sample["positive_image_ids"])
        entries = []
        for image_id in candidates:
            if image_id == sample["query_image_id"]:
                continue
            slot_labels = labels(image_id)
            slots = []
            for (identity,) in ids:
                match = [k for k, lab in enumerate(slot_labels) if lab == identity]
                slots.append(match[0] if len(match) == 1 else None)
            if None in slots or slots[0] == slots[1]:
                continue
            k = det.by_id[image_id]
            start = int(det.offsets[k])
            boxes = det.boxes[[start + slots[0], start + slots[1]]].float().tolist()
            size = tuple(det.image_sizes[k].tolist())
            rows.append(
                {
                    "image_id": image_id,
                    "slots": slots,
                    "path": f"train/{image_id}.jpg",
                    "size": list(size),
                    "views": view_boxes(boxes[0], boxes[1], size),
                    "bodies": boxes,
                }
            )
            entries.append({"row": len(rows) - 1, "positive": image_id in positives})
        if any(e["positive"] for e in entries) and not all(e["positive"] for e in entries):
            queries.append({"sample_id": sid, "case": sample["case_type"], "entries": entries})
    plan = {"detection_cache_id": det.cache_id, "views": ["union", "upper", "wide"], "rows": rows, "queries": queries}
    (OUT / "regions/plan-train-large.json").write_text(json.dumps(plan))
    pos = sum(e["positive"] for q in queries for e in q["entries"])
    print(len(queries), "queries with both labels;", len(rows), "aligned candidate rows;", pos, "positive entries;",
          len({r["path"] for r in rows}), "images")


if __name__ == "__main__":
    main()
