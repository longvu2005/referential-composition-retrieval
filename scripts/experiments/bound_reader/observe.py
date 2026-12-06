"""Explain native support failures with existing labels and original-image crops."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from PIL import Image, ImageDraw

from cohorts import load_cohort
from inputs import load, read
from rcr.common.detection import DetectionCache
from rcr.common.io import write_json
from rcr.proposed.supervision import align_identities

from summarize_unary import Components, correctness, margin
from unary import extract, single_slots


SEEDS = (0, 21)


def box_overlap(box, other):
    area = (box[2] - box[0]) * (box[3] - box[1])
    weight = (np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2])).clip(0.).prod()
    return float(weight / area) if area > 0 else 0.


def crop_diagnostic(geometry, slots, truth, sample):
    width, height = geometry["image_size"]
    boxes = np.clip(geometry["boxes_pixel"][slots].numpy(), 0, [width, height, width, height])
    inside = []
    for i, box in enumerate(boxes):
        hints = []
        subject = set(map(str, sample["subjects"][i]["identity_ids"]))
        for ann in truth:
            if str(ann["identity_id"]) in subject:
                continue
            x, y = ann["x"] + ann["width"]/2, ann["y"] + ann["height"]/2
            if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                hints.append(str(ann["identity_id"]))
        inside.append(len(hints))
    return {"boxes": boxes.tolist(), "other_annotated_head_centers": inside,
            "subject_pair_overlap_fraction_per_crop": [box_overlap(boxes[0], boxes[1]), box_overlap(boxes[1], boxes[0])]}


def matching(detections, ref_label, target_label, fixed, spec, sample, seed):
    img = spec["paired"]["target"]
    qid = sample["sample_id"]
    row = fixed["rows"][qid]
    target_i = detections.image_ids.index(img)
    index, = (row["targets"] == target_i).nonzero().flatten().tolist()
    assignments = row["assignment"][index]
    ownership = row["membership"] > 0
    members = []
    for i, subject in enumerate(sample["subjects"]):
        identity, = map(str, subject["identity_ids"])
        ref_crops = [r for r, label in enumerate(ref_label) if str(label) == identity]
        target_crops = [r for r, label in enumerate(target_label) if str(label) == identity]
        selected = ownership[i].nonzero().flatten().tolist()
        assigned = [int(assignments[r]) for r in selected if int(assignments[r]) >= 0]
        members.append({"ref_slots": len(ref_crops), "target_slots": len(target_crops),
                        "ref_slot_under_own_grounding": bool(set(ref_crops) & set(selected)),
                        "grounded_slots": len(selected), "assigned_slots": len(assigned),
                        "true_assigned": sum(j in target_crops for j in assigned)})
    return {"seed": seed, "coverage": float(row["coverage"][index]), "members": members}


def dual_positive_coverage(rows, fixed):
    pos = {key: i for i, key in enumerate(fixed["gallery_ids"])}
    totals = Counter()
    complete_entries = set()
    for row in rows:
        if row["case_type"] != "DUAL" or extract(row)[0] is None:
            continue
        qid = row["sample_id"]
        series = fixed["rows"][qid]
        slots, can_score = single_slots(series["membership"], series["assignment"])
        allowed = can_score & series["coverage"].gt(0)
        complete = allowed & slots.ge(0).all(-1)
        positive = {pos[p] for p in row["positive_image_ids"]}
        known = torch.tensor([i in positive for i in series["local_indices"].tolist()])
        pg = complete & known
        complete_entries.update((qid, int(index)) for index in series["local_indices"][pg])
        totals.update({"queries": 1, "complete_top500": int(complete[:500].sum()),
                       "complete_positive_queries": int(pg.any()),
                       "queries_with_any_complete_candidate": int(complete[:500].any()),
                       "positive_top500": int(known[:500].sum()),
                       "complete_positives_top500": int(pg[:500].sum())})
    return totals, complete_entries


def collage(entries, images, out):
    width, cell, height = 630, 202, 136
    canvas = Image.new("RGB", (width, len(entries) * height), "#f4f7fb")
    draw = ImageDraw.Draw(canvas)
    for i, (name, qid, path, raw) in enumerate(entries):
        y = i * height
        with Image.open(images / path) as original:
            image = original.convert("RGB")
        regions = [image] + [image.crop(tuple(map(round, p))) for p in raw["boxes"]]
        for j, region in enumerate(regions):
            region.thumbnail((cell - 8, height - 25))
            canvas.paste(region, (5 + j * cell, y + 20))
        draw.text((4, y + 4), f"{name} {qid[-23:]}    Subject 1 crop                                Subject 2 crop",
                  fill="#1b2934")
    canvas.save(out, quality=85, optimize=True)


def run(args):
    torch.set_num_threads(2)
    metadata = read(args.output / "p0-inputs.json")
    detections = DetectionCache(args.pilot / "cache/detections")
    records = {}
    images = []
    overall = {}
    for name, cohort in metadata.items():
        data, rows, _ = load_cohort(args.pilot, args.extra, name)
        scores = {s: {r["sample_id"]: r for r in read(args.output / "gpu" / f"binding-{name}-{s}.json")} for s in SEEDS}
        prior = args.prior / "remote"
        fixed = {s: load(prior / f"D-{s}-{name}" / "frozen_candidates.pt") for s in SEEDS}
        audit_rows = []
        coverage_by_seed, cover_entries = zip(*(dual_positive_coverage(rows, fixed[s]) for s in SEEDS), strict=True)
        for sample in rows:
            key = sample["sample_id"]
            spec = cohort["rows"][key]
            if not spec["primary"]:
                continue
            pair = spec["paired"]
            row = {"sample_id": key, "component": spec["component"], "condition": spec["positive"]["final_change"]}
            ref_id, image_id = sample["query_image_id"], pair["target"]
            geom = detections.load_geometry(detections.image_ids.index(image_id))
            ref_geom = detections.load_geometry(detections.image_ids.index(ref_id))
            reference = align_identities(ref_geom, data.gt_head_boxes_by_image.get(ref_id, []))
            matches = align_identities(geom, data.gt_head_boxes_by_image.get(image_id, []))
            row["matching"] = [matching(detections, reference, matches, fixed[seed], spec, sample, seed) for seed in SEEDS]
            row["oracle_resolved"] = spec["oracle"] is not None
            if spec["oracle"] is not None:
                target = data.images_by_id[image_id]["path"]
                local = crop_diagnostic(geom, spec["oracle"], data.gt_head_boxes_by_image[image_id], sample)
                row.update({"crop": local, "image_id": image_id, "path": target,
                            "oracle_N3_margin": margin(scores[0][key]["oracle"]["arms"]["N3"])})
                images.append((name, key, target, local))
                row["predicted_N3_margins"] = {s: margin(scores[s][key]["predicted"]["arms"]["N3"]) for s in SEEDS}
            audit_rows.append(row)
        records[name] = audit_rows
        oracle = [r for r in audit_rows if r["oracle_resolved"]]
        overlap = [x for r in oracle for x in r["crop"]["subject_pair_overlap_fraction_per_crop"]]
        other = [x for r in oracle for x in r["crop"]["other_annotated_head_centers"]]
        overall[name] = {"oracle_groups": len(oracle), "oracle_crops_with_another_annotated_head": sum(x > 0 for x in other),
                         "crops_with_other_subject_overlap": sum(x > 0 for x in overlap),
                         "mean_overlap_fraction": fmean(overlap) if overlap else None,
                         "dual_case_complete_support_per_seed": dict(zip(SEEDS, coverage_by_seed, strict=True)),
                         "dual_case_complete_positive_both_seed_links": len(set.intersection(*cover_entries)),
                         "grounded_expected_reference_subjects_per_seed": {s: sum(
                             m["ref_slot_under_own_grounding"] for r in audit_rows
                             for x in r["matching"] if x["seed"] == s for m in x["members"])
                             for s in SEEDS}}
        if name != "train":
            with np.load(args.output / "gpu" / f"native-{name}-0.npz") as native:
                original = native["h"]
                overall[name]["N3_N4_h_different_candidates_seed0"] = int(np.count_nonzero(abs(original[2] - original[3]) > 1e-6))

    for subset, collection in (("train", ("train",)), ("opened_val", ("dev", "confirm", "extra"))):
        known = [r for tag in collection for r in records[tag] if r["oracle_resolved"]]
        components = Components([r["component"] for r in known])
        oracle_gain = [[correctness(r["oracle_N3_margin"]) - correctness(r["predicted_N3_margins"][s])
                        for r in known] for s in SEEDS]
        overall[subset + "_same_subset_oracle_gain"] = components.estimate(oracle_gain)
        raw = [correctness(r["oracle_N3_margin"]) - .5 for r in known]
        overall[subset + "_oracle_N3_minus_unbound"] = components.estimate([raw, raw])
    collage(images, args.images, args.output / "oracle-crops.jpg")
    write_json(args.output / "p1-observability.json", {"summary": overall, "groups": records})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "pilot", "extra", "output", "images"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
