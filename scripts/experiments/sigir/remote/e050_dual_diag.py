"""E050 follow-up: what does the learned membership pick when it misses a single-person Subject of a
two-Subject query, and where v3 is right? (TRAIN labels: diagnosis only)

For every DUAL/RELATIONAL Subject with one annotated person, the wrongly picked detection of each
system is classified: another annotated identity of the other Subject (role swap), another annotated
identity in neither Subject (third person), or a detection aligned to no annotated head (unknown),
with its IoU to the gold box and its area relative to the gold box. Also: how often both systems err,
and E050's accuracy by the number of people in the reference image.
Usage: python e050_dual_diag.py <run> <mine> <e050 variant .pt> <out.json>
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / max(1e-9, area(a) + area(b) - inter)


def main():
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data, split_inputs, split_samples
    from rcr.proposed.cache.build import cache_paths
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.supervision import align_identities

    run, mine, table_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    cfg = load_config("configs/proposed.yaml")
    cfg["split"] = "train"
    for key, value in (("final_dir", run / "inputs/dataset/data/final"), ("detection_cache", run / "inputs/cache/detections"),
                       ("crop_cache", mine / "crops-train-val"), ("scene_cache", run / "inputs/scene-rois"),
                       ("native_text_cache", mine / "native-train")):  # fmt: skip
        cfg["data"][key] = str(value)
    cache_paths(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"])
    public = {r["sample_id"]: r for r in split_inputs(data, "train")}
    labels = {r["sample_id"]: r for r in split_samples(data, "train")}
    cache = GalleryCache(**gallery_cache_options(cfg))
    common = torch.load("/dev/shm/rcr-sigir-e022/common.pt", map_location="cpu")
    offsets = common["offsets"].long()
    index_of = {n: k for k, n in enumerate(common["image_ids"])}
    raw = torch.load("/dev/shm/rcr-sigir-e022/bank-0.pt", map_location="cpu", weights_only=False)["train"]
    table = torch.load(table_path, map_location="cpu")
    kinds = {"E050": Counter(), "v3": Counter()}
    geometry_stats = defaultdict(list)
    joint = Counter()
    by_people = defaultdict(lambda: [0, 0, 0])
    for b, sid in enumerate(raw["sample_ids"]):
        label = labels[sid]
        if label["case_type"] not in ("DUAL", "RELATIONAL") or len(label["subjects"]) != 2:
            continue
        image = cache.by_id[public[sid]["query_image_id"]]
        geo = cache.detections.load_geometry(image)
        heads = data.gt_head_boxes_by_image.get(public[sid]["query_image_id"], [])
        ident = align_identities(geo, heads, settings={"head_iou": 0.5})
        boxes = geo["boxes_pixel"].tolist() if "boxes_pixel" in geo else geo["boxes"].tolist()
        wanted = [set(s["identity_ids"]) for s in label["subjects"]]
        gold = [{j for j, x in enumerate(ident) if x in w} for w in wanted]
        if any(len(g) != 1 for g in gold):
            continue
        first = int(offsets[index_of[public[sid]["query_image_id"]]])
        refs, subj = raw["refs"][b].long(), raw["ref_subject"][b].long()
        preds = {"v3": [set((refs[(subj == k) & (refs >= 0)] - first).tolist()) for k in range(2)],
                 "E050": [set(m) for m in table[sid]["members"]]}  # fmt: skip
        people = len(ident)
        bucket = "2" if people <= 2 else "3-4" if people <= 4 else "5-8" if people <= 8 else "9+"
        for k in range(2):
            g = next(iter(gold[k]))
            ok = {name: p[k] == gold[k] for name, p in preds.items()}
            joint[(ok["E050"], ok["v3"])] += 1
            by_people[bucket][0] += ok["E050"]
            by_people[bucket][1] += ok["v3"]
            by_people[bucket][2] += 1
            for name, p in preds.items():
                if ok[name]:
                    kinds[name]["correct"] += 1
                    continue
                if len(p[k]) != 1:
                    kinds[name]["not one person" if p[k] else "empty"] += 1
                    continue
                j = next(iter(p[k]))
                if j in gold[1 - k]:
                    kind = "the other Subject's person"
                elif ident[j] is not None:
                    kind = "third annotated person"
                else:
                    kind = "unannotated detection"
                overlap = iou(boxes[j], boxes[g])
                if overlap > 0.5:
                    kind += " (IoU>0.5 with gold)"
                kinds[name][kind] += 1
                if name == "E050" and ok["v3"]:
                    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
                    geometry_stats["iou_with_gold"].append(overlap)
                    geometry_stats["log_area_ratio"].append(float(np.log(max(1e-6, area(boxes[j])) / max(1e-6, area(boxes[g])))))
    report = {
        "errors": {n: {k: [v, round(v / sum(c.values()), 4)] for k, v in c.most_common()} for n, c in kinds.items()},
        "joint (E050 ok, v3 ok)": {str(k): v for k, v in joint.items()},
        "E050 wrong where v3 right": {k: {"mean": round(float(np.mean(v)), 3), "median": round(float(np.median(v)), 3)} for k, v in geometry_stats.items()},
        "accuracy by people in the image (E050, v3, n)": {k: [round(a / n, 3), round(b / n, 3), n] for k, (a, b, n) in sorted(by_people.items())},
    }  # fmt: skip
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
