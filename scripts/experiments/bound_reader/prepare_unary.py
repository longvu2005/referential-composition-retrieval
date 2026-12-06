"""Audit frozen cohorts and prepare annotation tasks before computing new scores."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

from cohorts import load_cohort, load_pairs, vetted_rows
from diagnose import groups_from_truth, identity_labels
from rcr.common.data import inference_sample, required_identity_ids
from rcr.common.detection import DetectionCache
from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.evaluation.evaluate import evaluate_retrieval_output, selection_metrics
from rcr.proposed.nn.pointers import canonical_subject_ids
from rcr.proposed.ranking import rerank_topm

from unary import PARSER_VERSION, extract, normalized_condition, single_slots

NAMES = ("train", "dev", "confirm", "extra")
SEEDS = (0, 21)
RUN_PREFIX = "rcr-subject-bound-20261205"


def load(path):
    return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)


def album(image):
    return image.split("_", 1)[0]


def album_components(rows):
    parent = {}

    def find(value):
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for row in rows:
        root = find(album(row["query_image_id"]))
        for image in (row["target_image_id"], *row["positive_image_ids"]):
            other = find(album(image))
            if root != other:
                left, right = sorted((root, other))
                parent[right] = left
                root = left
    return {key: find(key) for key in parent}


def frozen_key(row):
    public = canonical_subject_ids(inference_sample(row))
    return (
        row["query_image_id"],
        " ".join(public["final_desc"].casefold().split()),
        tuple(tuple(sorted(map(str, s["identity_ids"]))) for s in row["subjects"]),
    )


def condition(row):
    return normalized_condition(canonical_subject_ids(inference_sample(row))["final_change"])


def canonical_labels(rows, published_pairs):
    """Only propagate an explicit label to the exact same public query definition."""
    labels = defaultdict(dict)
    conflicts = set()

    def add(key, image, outcome, provenance):
        existing = labels[key].get(image)
        if existing is not None and existing["value"] != outcome:
            conflicts.add((key, image))
        labels[key][image] = {"value": outcome, "source": provenance}

    for row in rows:
        key = frozen_key(row)
        for image in row["positive_image_ids"]:
            add((key, condition(row)), image, True, f"reviewed_positive:{row['sample_id']}")
        pair = published_pairs.get(row["sample_id"])
        if pair is not None:
            neg = normalized_condition(canonical_subject_ids(pair["negative"])["final_change"])
            add((key, neg), pair["target"], False, f"verified_context_pair:{pair['pair_id']}")
    for key, image in conflicts:
        labels[key].pop(image)
    return labels, len(conflicts)


def both_verified(rows, pairs, ledger):
    """Find opposite 2x2 matrices using four direct archived labels."""
    groups, seen = [], set()
    for row in rows:
        qid = row["sample_id"]
        pair = pairs.get(qid)
        if pair is None:
            continue
        key = frozen_key(row)
        positive = condition(row)
        negative = normalized_condition(canonical_subject_ids(pair["negative"])["final_change"])
        a = pair["target"]
        known_a, known_b = ledger[(key, positive)], ledger[(key, negative)]
        if a not in known_a or a not in known_b or not known_a[a]["value"] or known_b[a]["value"]:
            continue
        for b in sorted(known_a.keys() & known_b.keys()):
            if b == a or known_a[b]["value"] or not known_b[b]["value"]:
                continue
            signature = tuple(sorted((positive, negative))), tuple(sorted((a, b))), key
            if signature in seen:
                continue
            seen.add(signature)
            groups.append({
                "sample_id": qid, "query_image_id": row["query_image_id"], "images": [a, b],
                "positive": inference_sample(row), "opposite": pair["negative"],
                "labels": [[known_a[a], known_a[b]], [known_b[a], known_b[b]]],
            })
    return groups


def ordering_by_hash(query, values):
    return sorted(values, key=lambda image: hashlib.sha256(f"{query}:{image}".encode()).digest())


def annotation_tasks(cohort, rows, data, pairs, ledger, fixed, label_slots):
    """Choose review candidates from identity/observability metadata only."""
    images_by_id = data.images_by_id
    people_by_image = {
        image: {str(box["identity_id"]) for box in heads}
        for image, heads in data.gt_head_boxes_by_image.items()
    }
    gallery = fixed["gallery_ids"]

    def image_info(image, subjects):
        tags = {str(identity): int(s["subject_id"]) for s in subjects for identity in s["identity_ids"]}
        return {"image_id": image, "path": images_by_id[image]["path"], "boxes": [
            {**{k: box[k] for k in ("x", "y", "width", "height")},
             "subject": tags[str(box["identity_id"])]}
            for box in data.gt_head_boxes_by_image.get(image, [])
            if str(box.get("identity_id")) in tags
        ]}

    pending = []
    for row in rows:
        qid = row["sample_id"]
        parsed, _ = extract(inference_sample(row))
        if parsed is None or row["case_type"] not in {"INDIVIDUAL", "DUAL"}:
            continue
        labels = set(map(str, required_identity_ids(row)))
        anchor = row["target_image_id"]
        query = row["query_image_id"]
        pair = pairs.get(qid)
        key = frozen_key(row)
        positive = condition(row)
        known = ledger[(key, positive)]
        if any(not item["value"] for item in known.values()):
            continue
        candidates = [gallery[i] for i in fixed["rows"][qid]["local_indices"][:500].tolist()]
        candidates = [image for image in candidates if image not in known
                      and labels <= people_by_image.get(image, set())]
        ordered = ordering_by_hash(qid, candidates)
        both_visible = [
            image for image in ordered
            if groups_from_truth(row, list(label_slots.get(query, ())), list(label_slots.get(image, ()))) is not None
        ]
        if not ordered:
            continue
        alternate = (both_visible or ordered)[0]
        task = {
            "cohort": cohort, "sample_id": qid, "case": row["case_type"], "status": "pending",
            "reference": image_info(query, row["subjects"]),
            "targets": [image_info(i, row["subjects"]) for i in (anchor, alternate)],
            "same_id_alternatives": len(ordered), "alternatives_with_unique_detector_slots": len(both_visible),
            "selector": row["final_desc"], "predicates_inferred_from_query": list(parsed.captions),
            "positive_condition": row["final_change"],
            "outcomes": [[known.get(anchor), known.get(alternate)]],
            "questions": [
                "Are the indicated Subjects the same individuals in both images?",
                "For each image and each condition, verify true, false, or uncertain. Check each predicate on the indicated Subject.",
            ],
            "reason": "A verified same-ID alternative is needed for the semantic image loss or an image-level diagnostic.",
            "kind": "verified_image_contrast",
        }
        if pair is not None and pair["kind"] == "pure" and len(parsed.captions) == 2:
            wrong, _ = extract(pair["negative"])
            if wrong is not None and wrong.captions == parsed.captions[::-1] and parsed.captions[0] != parsed.captions[1]:
                exact = normalized_condition(canonical_subject_ids(pair["negative"])["final_change"])
                verified_wrong = ledger[(key, exact)]
                task["opposite_condition"] = pair["negative"]["final_change"]
                task["outcomes"].append([verified_wrong.get(anchor), verified_wrong.get(alternate)])
                task["kind"] = "two_image_two_text"
                task["reason"] = "Verify both missing cross-image cells; retain true/false/uncertain as observed."
        pending.append(task)
    choices = {"two_image_two_text": 24, "verified_image_contrast": 48 if cohort == "train" else 16}
    selected = []
    for kind, limit in choices.items():
        subset = [x for x in pending if x["kind"] == kind]
        subset.sort(key=lambda task: hashlib.sha256(task["sample_id"].encode()).digest())
        selected.extend(subset[:limit])
    return selected, dict(Counter(x["kind"] for x in pending))


def archive_replay(root, name, data, rows, split, seed):
    file = root / f"D-{seed}-{name}/frozen_candidates.pt"
    meta = json.loads(file.with_name("base.json").read_text())
    assert sha256_file(file) == meta["frozen_candidates_sha256"]
    frozen = load(file)
    assert [row["sample_id"] for row in rows] == frozen["sample_ids"]
    ranks = rerank_topm(frozen["coarse_rankings"], frozen["coarse_topm"], frozen["base"])
    assert torch.equal(ranks, frozen["context_off_rankings"])
    scores = None
    if name == "dev":
        metric = evaluate_retrieval_output(data, rows, {**frozen, "rankings": ranks}, split=split)
        assert metric["overall"] == meta["metrics"]["overall"]
        scores = selection_metrics(metric)
    return frozen, {"frozen_sha256": sha256_file(file), "ranking_exact": True, "official_dev": scores,
                    "archive_provenance": frozen["provenance"]}


def published_ledger(canonical):
    """Validate the published catalog over TRAIN and VAL, separately."""
    catalog_path = canonical / "context_pairs.jsonl"
    catalog = list(iter_jsonl(catalog_path))
    data = SimpleNamespace(
        images_by_id={x["image_id"]: x for x in iter_jsonl(canonical / "images.jsonl")},
        gt_head_boxes_by_image=defaultdict(list),
    )
    for box in iter_jsonl(canonical / "head_boxes.jsonl"):
        data.gt_head_boxes_by_image[box["image_id"]].append(box)
    splits = {name: set((canonical / f"splits/{name}.txt").read_text().splitlines())
              for name in ("train", "val")}
    scopes = {name: [] for name in splits}
    for row in iter_jsonl(canonical / "samples.jsonl"):
        for name, ids in splits.items():
            if row["sample_id"] in ids:
                scopes[name].append(row)
    ledger, info = {}, {}
    for name, rows in scopes.items():
        verified = vetted_rows(data, rows, name, catalog)
        ledger[name], conflicts = canonical_labels(rows, verified)
        info[name] = {"queries": len(rows), "verified_catalog_pairs": len(verified),
                      "conflicts_excluded": conflicts}
    return ledger, {"published_sha256": sha256_file(catalog_path), "by_split": info}


def run(args):
    source = args.prior / "remote"
    detection = DetectionCache(args.pilot / "cache/detections")
    cohort_data = {name: load_cohort(args.pilot, args.extra, name) for name in NAMES}
    selected_ids = {row["sample_id"] for _, rows, _ in cohort_data.values() for row in rows}
    canonical_rows = {row["sample_id"]: row for row in iter_jsonl(args.canonical / "samples.jsonl")
                      if row["sample_id"] in selected_ids}
    assert selected_ids == set(canonical_rows)
    components = album_components(canonical_rows.values())
    train_albums = {components[album(row["query_image_id"])] for row in cohort_data["train"][1]}
    val_albums = {components[album(row["query_image_id"])] for name in NAMES[1:] for row in cohort_data[name][1]}
    if train_albums & val_albums:
        raise ValueError("Album component crossed TRAIN and VAL")
    split_ledger, label_audit = published_ledger(args.canonical)
    canonical_split = read_split_counts(args.canonical, cohort_data)
    manifests, metadata, queue = {}, {}, []
    for name, (data, rows, split) in cohort_data.items():
        pairs = load_pairs(source / f"catalog-{name}.json", data, split)
        labels = identity_labels(detection, data)
        ledger = split_ledger[split]
        groups = both_verified(rows, pairs, ledger)
        specs, audit = {}, {}
        parser, kinds, coverage = Counter(), Counter(), Counter()
        safe_samples = []
        for row in rows:
            qid = row["sample_id"]
            public = inference_sample(row)
            parsed, reason = extract(public)
            parser[reason] += 1
            if parsed is not None:
                safe_samples.append(qid)
            pair = pairs.get(qid)
            other, reason2 = extract(pair["negative"]) if pair else (None, "no_pair")
            pure = bool(pair is not None and pair["kind"] == "pure")
            primary = (
                row["case_type"] == "DUAL" and len(row["subjects"]) == 2
                and all(len(s["identity_ids"]) == 1 for s in row["subjects"])
                and pure and parsed is not None and other is not None
                and parsed.captions[::-1] == other.captions and parsed.captions != other.captions
            )
            classification = ("dual_unary" if primary else "directed_relation_or_other"
                              if row["case_type"] == "RELATIONAL" else "other_dual"
                              if row["case_type"] == "DUAL" else "unary"
                              if row["case_type"] == "INDIVIDUAL" else "group")
            if pair:
                kinds[f"{classification}:{pair['kind']}"] += 1
            positive = condition(row)
            known = ledger[(frozen_key(row), positive)]
            pair_oracle = None
            if pair is not None:
                pair_oracle = groups_from_truth(row, list(labels.get(row["query_image_id"], ())),
                                                 list(labels.get(pair["target"], ())))
            specs[qid] = {"positive": public, "paired": pair, "primary": primary,
                          "category": classification, "parser": reason, "parser_rewrite": reason2,
                          "component": components[album(row["query_image_id"])],
                          "known_true": sorted(image for image, x in known.items() if x["value"]),
                          "known_false": {image: x["source"] for image, x in known.items() if not x["value"]},
                          "oracle": pair_oracle[1][0][pair_oracle[0].argmax(-1)].tolist() if pair_oracle is not None else None}
        for seed in SEEDS:
            frozen, info = archive_replay(source, name, data, rows, split, seed)
            audit[str(seed)] = info
            for i, qid in enumerate(frozen["sample_ids"]):
                spec = specs[qid]
                fixed = frozen["rows"][qid]
                slots, eligible = single_slots(fixed["membership"], fixed["assignment"])
                usable = eligible & slots.ge(0).any(1) & fixed["coverage"].gt(0)
                key = str(seed)
                if spec["parser"] != "supported":
                    usable = usable & False
                coverage[(key, "candidates")] += int(usable[:500].sum())
                coverage[(key, "queries")] += bool(usable[:500].any())
                coverage[(key, "complete_candidates")] += int((usable[:500] & slots[:500].ge(0).all(-1)).sum())
                raw = spec["paired"]
                if raw is not None:
                    local = frozen["gallery_ids"].index(raw["target"])
                    position = (fixed["local_indices"] == local).nonzero().flatten()
                    assert len(position) == 1
                    pos = int(position[0])
                    if spec["primary"]:
                        coverage[(key, "primary_any")] += bool(usable[pos])
                        coverage[(key, "primary_complete")] += bool(usable[pos] & slots[pos].ge(0).all())
                ids = [frozen["gallery_ids"][j] for j in fixed["local_indices"][:500].tolist()]
                if spec["known_false"] and any(bool(usable[j]) and target in spec["known_false"] for j, target in enumerate(ids)):
                    if any(bool(usable[j]) and target in spec["known_true"] for j, target in enumerate(ids)):
                        coverage[(key, "verified_image_queries")] += 1
            if seed == 0:
                tasks, total_pending = annotation_tasks(name, rows, data, pairs, ledger, frozen, labels)
                queue.extend(tasks)
        entries = Counter({field: parser[field] for field in parser})
        manifests[name] = {
            "queries": len(rows), "parser": dict(entries), "parser_by_case": dict(Counter(
                row["case_type"] for row in rows if row["sample_id"] in safe_samples)),
            "pair_classes": dict(kinds), "verified_catalog_pairs": len(pairs),
            "primary_groups": sum(item["primary"] for item in specs.values()),
            "primary_components": len({item["component"] for item in specs.values() if item["primary"]}),
            "linked_components": len({item["component"] for item in specs.values()}),
            "2x2": {"groups": len(groups), "status": "AVAILABLE" if groups else "BLOCKED_DATA"},
            "exact_verified_false_image_links": sum(len(x["known_false"]) for x in specs.values()),
            "per_seed_coverage": {seed: {k: value for (s, k), value in coverage.items() if s == seed}
                                  for seed in ("0", "21")},
            "frozen": audit, "annotation_candidates_before_cap": total_pending,
            "partition": "TRAIN" if name == "train" else "opened_VAL",
        }
        metadata[name] = {"rows": specs, "2x2": groups}
    result = {"parser_version": PARSER_VERSION, "cohorts": manifests,
              "verified_label_ledger": label_audit,
              "canonical_split_audit": canonical_split, "joint_train_components": len(train_albums),
              "joint_opened_val_components": len(val_albums), "training_val_component_intersection": 0,
              "annotation_rows": len(queue), "held_out": "BLOCKED_DATA"}
    write_json(args.output / "p0-provenance.json", result)
    write_json(args.output / "p0-inputs.json", metadata)
    (args.output / "annotation-queue.jsonl").write_text("".join(json.dumps(row) + "\n" for row in queue))
    for name, item in manifests.items():
        print(name, item["primary_groups"], item["primary_components"], item["parser_by_case"],
              item["per_seed_coverage"], "exact negatives", item["exact_verified_false_image_links"],
              "2x2", item["2x2"]["groups"], flush=True)


def read_split_counts(canonical, cohorts):
    val_ids = set((canonical / "splits/val.txt").read_text().splitlines())
    used_val = {r["sample_id"] for name in NAMES[1:] for r in cohorts[name][1]}
    opened_albums = {album(image) for name in NAMES[1:] for row in cohorts[name][1]
                     for image in (row["query_image_id"], row["target_image_id"], *row["positive_image_ids"])}
    unseen_query = val_ids - used_val
    val_scope = [row for row in iter_jsonl(canonical / "samples.jsonl")
                 if row["sample_id"] in unseen_query]
    no_album_overlap = sum(
        not opened_albums.intersection(album(i) for i in
            (row["query_image_id"], row["target_image_id"], *row["positive_image_ids"]))
        for row in val_scope
    )
    return {
        "canonical_val_query_count": len(val_ids), "already_opened_in_this_d_family": len(used_val),
        "other_val_queries": len(unseen_query),
        "other_val_queries_with_no_direct_album_overlap": no_album_overlap,
        "independence": "Unestablished. Older methods were selected using full VAL and current archive lineage is incomplete.",
        "previously_reported_TEST": ["384-query/2048-image prior independent pilot", "4-query prior schema-7 smoke"],
        "new_TEST_executions": 0,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "pilot", "extra", "canonical", "output"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
