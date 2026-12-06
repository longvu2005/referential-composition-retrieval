"""Select pending TRAIN reviews where fixed identity is correct and context can act."""

import argparse
import csv
from functools import cache
from pathlib import Path

import torch

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.diagnose import label_sets, load_artifact
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_reasoner.supervision import slots_for


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("final-dir", "canonical", "detections", "output"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    cli.add_argument("--baseline", type=Path, nargs=2, required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    data = load_rcr_data(args.final_dir)
    canonical = load_rcr_data(args.canonical)
    detector = DetectionCache(args.detections)
    left, _, samples = load_artifact(args.baseline[0], data)
    right, _, _ = load_artifact(args.baseline[1], data)
    if (
        left["sample_ids"] != right["sample_ids"]
        or left["gallery_ids"] != right["gallery_ids"]
        or left["provenance"]["split"] != "train"
        or right["provenance"]["split"] != "train"
    ):
        raise ValueError("queue requires the same two locked TRAIN cohorts")

    @cache
    def known(image):
        return align_identities(
            detector.load_geometry(detector.by_id[image]),
            canonical.gt_head_boxes_by_image[image],
            settings={"head_iou": 0.50, "match_offset": 0.30},
        )

    full, same = label_sets(data, left, samples)
    queue = []
    for i, row in enumerate(samples):
        case = row["case_type"]
        edges = relations(row)
        if case not in ("DUAL", "RELATIONAL") or (case == "RELATIONAL" and not edges):
            continue
        slots = []
        for output in (left, right):
            top = output["coarse_topm"][i]
            use = output["context_support"][i] & output["confidence"][i].gt(0)
            slots.append({int(top[j]): j for j in use.nonzero().flatten()})
        candidates = (slots[0].keys() & slots[1].keys() & same[i]) - full[i]
        anchors = slots[0].keys() & slots[1].keys() & full[i]
        ranks = {int(j): r for r, j in enumerate(left["rankings"][i], start=1)}
        anchors = sorted(anchors, key=ranks.__getitem__)
        for candidate in sorted(candidates, key=ranks.__getitem__):
            if (
                ranks[candidate] > 30
                or not anchors
                or ranks[candidate] >= ranks[anchors[0]]
            ):
                continue
            image = left["gallery_ids"][candidate]
            if image in canonical.samples_by_id[row["sample_id"]]["positive_image_ids"]:
                continue
            gold = slots_for(row, known(image))
            if gold is None or any(
                output["target_slots"][i][where[candidate]].tolist() != gold
                for output, where in zip((left, right), slots, strict=True)
            ):
                continue
            queue.append(
                {
                    "sample_id": row["sample_id"],
                    "case": case,
                    "predicate": ",".join(sorted({e.kind for e in edges})),
                    "reference": canonical.images_by_id[row["query_image_id"]]["path"],
                    "reviewed_positive": canonical.images_by_id[
                        left["gallery_ids"][anchors[0]]
                    ]["path"],
                    "candidate_to_review": canonical.images_by_id[image]["path"],
                    "candidate_A4_rank_seed0": ranks[candidate],
                    "positive_A4_rank_seed0": ranks[anchors[0]],
                    "selector": row["final_desc"],
                    "condition": row["final_change"],
                    "candidate_id": image,
                    "status": "pending",
                    "label": "",
                    "reviewer_note": "",
                }
            )
            break
    selected, used = [], set()
    for case, count in (("RELATIONAL", 10), ("DUAL", 8)):
        group = sorted(
            (q for q in queue if q["case"] == case),
            key=lambda q: q["candidate_A4_rank_seed0"],
        )
        for job in group:
            album = job["candidate_id"].split("_", 1)[0]
            if album in used:
                continue
            selected.append(job)
            used.add(album)
            if sum(row["case"] == case for row in selected) >= count:
                break
    if not selected:
        raise ValueError("no supported missing-label comparisons")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print("pending TRAIN reviews", len(selected), flush=True)


if __name__ == "__main__":
    main()
