"""Build split-scoped ACRR supervision and audit its provenance."""

import argparse
import csv
import hashlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from rcr.common.config import load_config
from rcr.common.data import (
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_samples,
)
from rcr.common.detection import DetectionCache
from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.common.torch_io import save_torch
from rcr.dataset.positive_audit import audit_full_positives
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.diagnose import album_components
from scripts.experiments.context_reasoner.supervision import (
    exact_image_labels,
    pure_swap,
    verified_reviews,
)

CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")


def scoped_rows(path, ids):
    return [row for row in iter_jsonl(path) if row["sample_id"] in ids]


def allocation(sample, identities):
    """One slot per annotated member, with explicit NULL for ambiguous matches."""
    return [
        [identities.index(str(i)) if identities.count(str(i)) == 1 else -1
         for i in subject["identity_ids"]]
        for subject in sample["subjects"]
    ]


def queue_audit(folder, samples, reviews):
    items = {row["item"]: row for row in iter_jsonl(folder / "review.jsonl")}
    sources = {row["item"]: row for row in iter_jsonl(folder / "provenance.jsonl")}
    with (folder / "labels.csv").open(newline="") as stream:
        labels = {row["item"]: row for row in csv.DictReader(stream)}
    if items.keys() != sources.keys() or items.keys() != labels.keys():
        raise ValueError("2x2 review, provenance and label keys differ")
    report = Counter()
    complete = []
    for key, item in items.items():
        source = sources[key]
        qid = source["sample_id"]
        sample, review = samples[qid], reviews[qid]
        target = source["existing_verified_target_index"]
        true = source["existing_verified_true_condition_index"]
        if (
            item["targets"][target] != f"train/{sample['target_image_id']}.jpg"
            or item["conditions"][true] != sample["final_change"]
            or item["conditions"][1 - true] != review["negative_change"]
            or source["source"] != review["pair_id"]
            or source["candidate_sha256"] != review["candidate_sha256"]
        ):
            raise ValueError(f"stale 2x2 unit {key}")
        report[item["case"]] += 1
        report["existing_verified_cells"] += 2
        values = []
        for a in range(2):
            for b in range(2):
                column = f"image_{'AB'[a]}_text_{'AB'[b]}"
                decision = labels[key][column].strip().casefold()
                if a == target:
                    expected = "true" if b == true else "false"
                    if decision in {"true", "false"} and decision != expected:
                        raise ValueError(f"2x2 decision contradicts provenance for {key}")
                    decision = expected
                else:
                    report["reviewed_alternate_cells" if decision in {"true", "false"}
                           else "unresolved_alternate_cells"] += 1
                values.append(decision)
        if values in (["true", "false", "false", "true"],
                      ["false", "true", "true", "false"]):
            complete.append({"item": key, "sample_id": qid, "labels": values,
                             "targets": item["targets"], "texts": item["conditions"]})
    return complete, dict(report, units=len(items), eligible_crossover=len(complete))


def make_plan(data, detections, settings, split, work, queue, output):
    samples = split_samples(data, split)
    by_id = {row["sample_id"]: row for row in samples}
    gallery = split_image_ids(data, split)
    gallery_set = set(gallery)
    sources = {
        "catalog": work / "positives/positive_set_input.jsonl",
        "decisions": work / "positives/positive_sets.jsonl",
        "candidate_text": work / "context_pairs/candidates.jsonl",
        "reviewed_text": work / "context_pairs/reviewed.jsonl",
        "context_pairs": data.final_dir / "context_pairs.jsonl",
    }
    train = split == "train"
    catalog = scoped_rows(sources["catalog"], by_id) if train else None
    decisions = scoped_rows(sources["decisions"], by_id) if train else None
    scoped = replace(data, splits={split: list(by_id)})
    audit = audit_full_positives(scoped, catalog, decisions)["splits"][split]
    reviews, text_counts = verified_reviews(data, split, work / "context_pairs")
    paired, conflicts = exact_image_labels(samples, reviews)
    by_qid = {}
    for items in paired.values():
        negatives = [image for image, item in items.items() if not item["label"]]
        for item in items.values():
            if item["label"]:
                qid = item["source"].removeprefix("full_positive:")
                by_qid.setdefault(qid, set()).update(negatives)

    crossovers, queue_counts = queue_audit(queue, by_id, reviews) if train else ([], {})
    involved = {
        image for row in audit["queries"] for image in row["id_positive_image_ids"]
    }
    # Semantic retrieval diagnostics need labels for every ID-positive image.
    # During fit, alignment is computed only on the canonical TRAIN gallery.
    images = gallery if train else [image for image in gallery if image in involved]
    identity_by_image = {
        image: align_identities(
            detections.load_geometry(detections.by_id[image]),
            data.gt_head_boxes_by_image.get(image, []), settings=settings,
        )
        for image in images
    }
    components = album_components(samples).tolist()
    rows = []
    stats = Counter()
    label_images = set()
    all_texts = set()
    for sample, meta, component in zip(samples, audit["queries"], components, strict=True):
        qid = sample["sample_id"]
        _, case = qid, sample["case_type"]
        if meta["sample_id"] != qid or meta["annotation_issues"]:
            raise ValueError(f"invalid canonical {split} sample {qid}")
        expected = [len(s["identity_ids"]) for s in sample["subjects"]]
        subject_ids = [s["subject_id"] for s in sample["subjects"]]
        positive = meta["full_positive_image_ids"]
        strong = by_qid.get(qid, set()) & set(meta["id_positive_image_ids"]) - set(positive)
        # Submitted selection catalogs provide weak pairwise preferences. Their
        # omitted rows are never used as verified binary targets or 2x2 labels.
        weak = set(meta["catalog_negative_image_ids"]) - strong - set(meta["disputed_image_ids"])
        if meta["scope_status"] not in {"complete_catalog", "partial_catalog"}:
            weak.clear()
        records = []
        for image in meta["id_positive_image_ids"]:
            if not train and image not in positive and image != sample["target_image_id"]:
                continue
            if train and image not in positive and image not in strong and image not in weak:
                continue
            kind = ("positive" if image in positive else
                    "explicit_negative" if image in strong else "catalog_preference")
            assignment = allocation(sample, identity_by_image[image])
            count = sum(slot >= 0 for subject in assignment for slot in subject)
            records.append([image, kind, assignment])
            label_images.add(image)
            stats[f"{case}/{kind}"] += 1
            stats[f"{kind}/{('complete' if count == sum(expected) else 'partial' if count else 'null')}"] += 1
        review = reviews.get(qid)
        text = sample["final_change"]
        all_texts.add(text)
        if review:
            review = {**review, "pure_swap": pure_swap(text, review["negative_change"])}
            all_texts.add(review["negative_change"])
            stats["pure_swap_verified" if review["pure_swap"] else "rewrite_verified"] += 1
            target = next(record[2] for record in records if record[0] == sample["target_image_id"])
            if review["pure_swap"] and len(target) == 2 and list(map(len, target)) == [len(target[0])] * 2 and all(slot >= 0 for part in target for slot in part):
                stats["pure_swap_supported"] += 1
        rows.append({
            "qid": qid, "case": case, "text": text, "subject_ids": subject_ids,
            "expected": expected, "component": component, "reference": sample["query_image_id"],
            "target": sample["target_image_id"], "records": records, "review": review,
            "full": positive, "same_id": meta["id_positive_image_ids"],
        })
    for group in crossovers:
        sample = by_id[group["sample_id"]]
        group["records"] = []
        for path in group["targets"]:
            image = Path(path).stem
            if image not in gallery_set:
                raise ValueError("2x2 candidate outside TRAIN gallery")
            group["records"].append([image, allocation(sample, identity_by_image[image])])
        all_texts.update(group["texts"])
    summary = {
        "split": split, "queries": len(rows), "gallery": len(gallery),
        "query_types": dict(Counter(row["case"] for row in rows)),
        "subject_sizes": dict(Counter("+".join(map(str, row["expected"])) for row in rows)),
        "query_albums": len({row["reference"].split("_")[0] for row in rows}),
        "album_components": len(set(components)),
        "loss_candidate_images": len(label_images), "aligned_images": len(images),
        "candidate_albums": len({image.split("_")[0] for image in label_images}),
        "full_positive_audit": audit["summary"], "records": dict(stats),
        "matching_review_ids": dict(text_counts), "verified_image_contrasts": len(paired),
        "conflicting_explicit_cell_joins": conflicts, "queue_2x2": queue_counts,
        "fingerprints": {
            "split": split_fingerprint(data, split),
            "ordered_gallery": hashlib.sha256("\n".join(gallery).encode()).hexdigest(),
            "detections": detections.cache_id,
            **{key: sha256_file(path) for key, path in sources.items()},
            **({f"2x2_{name}": sha256_file(queue / name)
                for name in ("review.jsonl", "provenance.jsonl", "labels.csv")} if train else {}),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"{split}-audit.json", summary)
    save_torch({"queries": rows, "gallery_ids": gallery, "texts": sorted(all_texts),
                "crossovers": crossovers, "audit": summary}, output / f"{split}.pt")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", type=Path, default=Path("dataset/data/final"))
    parser.add_argument("--work", type=Path, default=Path("dataset/data/work"))
    parser.add_argument("--detections", default="cache/detections")
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", default="configs/proposed.yaml")
    parser.add_argument("--split", nargs="+", choices=("train", "val"), default=("train", "val"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    data, detections = load_rcr_data(args.final), DetectionCache(args.detections)
    detections.validate_gallery(data.gallery_ids)
    settings = load_config(args.config)["supervision"]
    for split in args.split:
        make_plan(data, detections, settings, split, args.work, args.queue, args.output)


if __name__ == "__main__":
    main()
