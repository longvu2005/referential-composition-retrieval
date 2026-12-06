"""Trace canonical accepted text pairs, physical slot support and VAL exposure."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import torch

from rcr.common.data import (
    inference_sample,
    load_rcr_data,
    sample_selection_texts,
    split_fingerprint,
    split_samples,
)
from rcr.common.detection import DetectionCache
from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.dataset.context_pairs import (
    SUBJECT_MARKER,
    normalize_negative_change,
    pair_inputs,
    validate_candidate,
)
from rcr.proposed.conditions import condition
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.diagnose import album_components
from scripts.experiments.context_reasoner.predicates import relations


def clean(text):
    return " ".join(text.casefold().replace("’", "'").split()).rstrip(" .;:!?")


def pure_swap(original, changed):
    text = SUBJECT_MARKER.sub(lambda m: f"subject {3 - int(m[1])}", clean(original))
    return text == clean(changed)


def has_directed_evidence(sample):
    if any(edge.directed for edge in relations(sample)):
        return True
    parsed = condition(sample)
    if parsed is None:
        return False
    if any(
        edge.kind
        in {"horizontal", "above", "below", "front", "behind", "lap", "shoulder"}
        for edge in parsed.edges
    ):
        return True
    return any(parsed.prompts) and parsed.prompts[0] != parsed.prompts[1]


def verified_reviews(data, split, work_dir):
    samples = split_samples(data, split)
    subjects = {sample["sample_id"]: sample for sample in samples}
    official = {
        r["pair_id"]: r
        for r in pair_inputs(
            samples,
            data.images_by_id.values(),
            (box for boxes in data.gt_head_boxes_by_image.values() for box in boxes),
            {split: list(subjects)},
        )
    }
    candidates = {
        row["pair_id"]: row
        for row in iter_jsonl(work_dir / "candidates.jsonl")
        if row["pair_id"] in official
    }
    reviewed = {
        row["pair_id"]: row
        for row in iter_jsonl(work_dir / "reviewed.jsonl")
        if row["pair_id"] in candidates
    }
    counts = Counter()
    verified = {}
    for row in iter_jsonl(data.final_dir / "context_pairs.jsonl"):
        if row["split"] != split:
            continue
        counts[f"catalog_{row['status']}"] += 1
        if row["status"] != "verified":
            continue
        pid, qid = row["pair_id"], row["sample_id"]
        candidate, review = candidates.get(pid), reviewed.get(pid)
        sample, pair = subjects.get(qid), official.get(pid)
        if pair is None or sample is None or pair["sample_id"] != qid:
            counts["stale_export"] += 1
            continue
        if any(
            row[k] != sample[k]
            for k in ("query_image_id", "target_image_id", "case_type")
        ):
            raise ValueError(f"{qid}: mismatched published review")
        if sample["target_image_id"] not in sample["positive_image_ids"]:
            counts["target_no_longer_positive"] += 1
            continue
        if (
            not candidate
            or not review
            or review["decision"] != "accept"
            or candidate["candidate_sha256"] != review["candidate_sha256"]
        ):
            counts["missing_or_stale_review"] += 1
            continue
        changed = validate_candidate(pair, candidate)
        if "negative_change" in review:
            changed = normalize_negative_change(
                review["negative_change"], sample["final_change"]
            )
        if changed != row["negative_change"] or qid in verified:
            raise ValueError(f"{qid}: stale or duplicate published decision")
        verified[qid] = {
            "pair_id": pid,
            "candidate_sha256": candidate["candidate_sha256"],
            "negative_change": changed,
        }
        counts["accepted_and_hashed"] += 1
    return verified, counts


def exact_image_labels(samples, verified):
    """Find image negatives only by joining exact reviewed conditions and bindings."""
    observations = defaultdict(dict)
    conflicts = set()
    for sample in samples:
        qid = sample["sample_id"]
        roles = tuple(tuple(sorted(x["identity_ids"])) for x in sample["subjects"])
        referent = (
            sample["query_image_id"],
            tuple(sample_selection_texts(sample)),
            roles,
        )
        claims = [
            (sample["final_change"], image, True, f"full_positive:{qid}")
            for image in sample["positive_image_ids"]
        ]
        if qid in verified:
            review = verified[qid]
            claims.append(
                (
                    review["negative_change"],
                    sample["target_image_id"],
                    False,
                    f"accepted:{review['pair_id']}:{review['candidate_sha256']}",
                )
            )
        for text, image, label, source in claims:
            key = referent, clean(text)
            old = observations[key].get(image)
            if old is not None and old["label"] != label:
                conflicts.add((key, image))
            observations[key][image] = {"label": label, "source": source}
    for key, image in conflicts:
        del observations[key][image]
    paired = {
        key: items
        for key, items in observations.items()
        if {item["label"] for item in items.values()} == {False, True}
    }
    return paired, len(conflicts)


def slots_for(sample, labels):
    if len(sample["subjects"]) != 2:
        return None
    identities = [s["identity_ids"] for s in sample["subjects"]]
    if any(len(x) != 1 for x in identities):
        return None
    people = [str(x[0]) for x in identities]
    if people[0] == people[1] or any(labels.count(person) != 1 for person in people):
        return None
    return [labels.index(person) for person in people]


def exposure(data, archive):
    old = torch.load(str(archive), map_location="cpu", weights_only=True, mmap=True)
    old_ids = set(old["sample_ids"])
    current = split_samples(data, "val")
    opened = [s for s in current if s["sample_id"] in old_ids]
    opened_clusters = set(album_components(opened)) if opened else set()
    not_opened = [s for s in current if s["sample_id"] not in old_ids]
    clusters = album_components(current)
    connected_opened = {
        component
        for component, sample in zip(clusters, current, strict=True)
        if sample["sample_id"] in old_ids
    }
    remainder = [
        sample
        for component, sample in zip(clusters, current, strict=True)
        if component not in connected_opened
    ]
    return {
        "canonical_val": len(current),
        "previously_ranked_ids": len(opened),
        "previously_ranked_album_components": len(opened_clusters),
        "unseen_val_ids": len(not_opened),
        "val_queries_outside_opened_album_components": dict(
            Counter(s["case_type"] for s in remainder)
        ),
        "archive_sha256": sha256_file(archive),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--canonical", type=Path, default=Path("dataset/data/final"))
    cli.add_argument(
        "--work", type=Path, default=Path("dataset/data/work/context_pairs")
    )
    cli.add_argument("--detections", type=Path, default=Path("cache/detections"))
    cli.add_argument("--pilot-detections", type=Path, required=True)
    cli.add_argument("--archived-val", type=Path, required=True)
    cli.add_argument("--dev-final", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    data = load_rcr_data(args.canonical)
    samples = split_samples(data, "train")
    detector = DetectionCache(args.detections)
    detector.validate_gallery(data.gallery_ids)
    pilot = DetectionCache(args.pilot_detections)

    @cache
    def boxes_labels(image):
        box = detector.load_geometry(detector.by_id[image])
        labels = align_identities(
            box,
            data.gt_head_boxes_by_image.get(image, ()),
            settings={"head_iou": 0.50, "match_offset": 0.30},
        )
        return labels

    accepted, counts = verified_reviews(data, "train", args.work)
    exact, conflicting = exact_image_labels(samples, accepted)
    components = album_components(samples)
    examples = []
    for sample, component in zip(samples, components, strict=True):
        qid, image = sample["sample_id"], sample["target_image_id"]
        if qid not in accepted:
            continue
        review = accepted[qid]
        public = inference_sample(sample)
        negative = {**public, "final_change": review["negative_change"]}
        pure = pure_swap(public["final_change"], negative["final_change"])
        if pure and not has_directed_evidence(public):
            counts["pure_swap_without_supported_asymmetry"] += 1
            continue
        slots = slots_for(sample, boxes_labels(image))
        if slots is None:
            counts["no_unique_aligned_target_slots"] += 1
            continue
        parsed = [condition(public), condition(negative)]
        edge_sets = [relations(public), relations(negative)]
        counts["two_aligned_target_slots"] += 1
        counts["pure_aligned" if pure else "rewrite_aligned"] += 1
        counts["paired_A4_parse"] += all(item is not None for item in parsed)
        counts["any_new_relation"] += any(edge_sets)
        counts["pilot_cached_target"] += image in pilot.by_id
        if any(edge_sets):
            counts[f"new_relation_{'pure' if pure else 'rewrite'}"] += 1
        examples.append(
            {
                "sample_id": qid,
                "case": sample["case_type"],
                "positive": public,
                "negative": negative,
                "target": image,
                "canonical_slots": slots,
                "album_component": str(component),
                "pure_swap": pure,
                "pilot_cached_target": image in pilot.by_id,
                "review": review,
            }
        )
    dev_examples = []
    dev_provenance = None
    if args.dev_final:
        reviews, dev_provenance = verified_reviews(data, "val", args.work)
        dev = load_rcr_data(args.dev_final)
        for key in dev.splits["val"]:
            if key not in reviews:
                continue
            source = data.samples_by_id[key]
            if any(
                source[k] != dev.samples_by_id[key][k]
                for k in (
                    "final_change",
                    "final_desc",
                    "query_image_id",
                    "target_image_id",
                    "subjects",
                )
            ):
                raise ValueError(
                    f"{key}: DEV text or Subject slots differ from the reviewed pair"
                )
            positive = inference_sample(source)
            negative = {**positive, "final_change": reviews[key]["negative_change"]}
            pure = pure_swap(positive["final_change"], negative["final_change"])
            if pure and not has_directed_evidence(positive):
                continue
            dev_examples.append(
                {
                    "sample_id": key,
                    "case": source["case_type"],
                    "target": source["target_image_id"],
                    "positive": positive,
                    "negative": negative,
                    "pure_swap": pure,
                    "review": reviews[key],
                }
            )
    write_json(
        args.output,
        {
            "counts": dict(counts),
            "canonical_train_sha256": split_fingerprint(data, "train"),
            "candidate_sha256": sha256_file(args.work / "candidates.jsonl"),
            "decisions_sha256": sha256_file(args.work / "reviewed.jsonl"),
            "published_catalog_sha256": sha256_file(
                args.canonical / "context_pairs.jsonl"
            ),
            "detection_cache_id": detector.cache_id,
            "exact_verified_image_comparisons": len(exact),
            "conflicting_image_labels_excluded": conflicting,
            "validation_exposure": exposure(data, args.archived_val),
            "dev_examples": dev_examples,
            "dev_catalog_decisions": dict(dev_provenance or {}),
            "examples": examples,
        },
    )


if __name__ == "__main__":
    main()
