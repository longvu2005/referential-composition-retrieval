"""Trace supervised image/text labels and holdout provenance without scoring TEST."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from types import SimpleNamespace

import torch
from audit_ladder import Archive, arguments
from cohorts import load_cohort, vetted_rows
from diagnose import groups_from_truth
from prepare_unary import (
    NAMES,
    SEEDS,
    album,
    album_components,
    both_verified,
    frozen_key,
)
from review_queue import support
from unary import extract, joint_rename, normalized_condition

from rcr.common.data import (
    inference_sample,
    sample_selection_texts,
    split_image_ids,
)
from rcr.common.detection import DetectionCache
from rcr.common.io import iter_jsonl, sha256_file, write_json, write_jsonl
from rcr.dataset.audit import negative_exclusions
from rcr.dataset.context_pairs import (
    normalize_negative_change,
    pair_inputs,
    validate_candidate,
)
from rcr.dataset.positive_audit import audit_full_positives
from rcr.proposed.nn.pointers import canonical_subject_ids, condition_pointers
from rcr.proposed.ranking import mine_hard_negatives
from rcr.proposed.sampling import identity_candidate_pools
from rcr.proposed.supervision import align_identities


def read_canonical(root):
    splits = {
        name: (root / f"splits/{name}.txt").read_text().splitlines()
        for name in ("train", "val")
    }
    keys = set().union(*map(set, splits.values()))
    samples = {
        row["sample_id"]: row
        for row in iter_jsonl(root / "samples.jsonl")
        if row["sample_id"] in keys
    }
    assert samples.keys() == keys
    images = {
        row["image_id"]: row
        for row in iter_jsonl(root / "images.jsonl")
        if row["path"].split("/", 1)[0] in splits
    }
    gallery = [
        row["image_id"]
        for row in iter_jsonl(root / "gallery.jsonl")
        if row["image_id"] in images
    ]
    heads = defaultdict(list)
    for box in iter_jsonl(root / "head_boxes.jsonl"):
        if box["image_id"] in images:
            heads[box["image_id"]].append(box)
    return SimpleNamespace(
        splits=splits,
        samples_by_id=samples,
        images_by_id=images,
        gallery_ids=gallery,
        gt_head_boxes_by_image=heads,
    )


def published_provenance(root, data, catalog, pairs):
    raw = root.parent / "work/context_pairs"
    candidates = {
        r["pair_id"]: r
        for r in iter_jsonl(raw / "candidates.jsonl")
        if r["split"] in data.splits
    }
    decisions = {
        r["pair_id"]: r
        for r in iter_jsonl(raw / "reviewed.jsonl")
        if r["pair_id"] in candidates
    }
    sources = {
        r["pair_id"]: r
        for r in pair_inputs(
            data.samples_by_id.values(),
            data.images_by_id.values(),
            (b for boxes in data.gt_head_boxes_by_image.values() for b in boxes),
            data.splits,
        )
    }
    verified = {}
    stats = {}
    for split, subset in pairs.items():
        counts = Counter(
            f"published/{r['status']}" for r in catalog if r["split"] == split
        )
        for qid, entry in subset.items():
            pid = entry["pair_id"]
            candidate, decision = candidates.get(pid), decisions.get(pid)
            if not candidate or not decision:
                counts["source_log_unavailable"] += 1
                continue
            truth = sources[pid]
            change = validate_candidate(truth, candidate)
            if (
                decision["candidate_sha256"] != candidate["candidate_sha256"]
                or decision["decision"] != "accept"
            ):
                counts["raw_decision_stale_or_unaccepted"] += 1
                continue
            if decision.get("negative_change"):
                change = normalize_negative_change(
                    decision["negative_change"], truth["final_change"]
                )
            if change != entry["negative"]["final_change"]:
                counts["published_differs_from_decision"] += 1
                continue
            counts["matching_accepted_and_hashed"] += 1
            verified[qid] = {
                "candidate_sha256": candidate["candidate_sha256"],
                "pair_id": pid,
            }
        stats[split] = dict(counts)
    return verified, stats


def unary_key(row, public):
    """An exact conjunction key with the role names and clause order erased."""
    predicate, _ = extract(public)
    if predicate is None:
        return None
    selectors = sample_selection_texts(row)
    roles = [tuple(sorted(map(str, x["identity_ids"]))) for x in row["subjects"]]
    if any(len(role) != 1 for role in roles) or len(set(roles)) != len(roles):
        return None
    descriptions = tuple(
        sorted(
            zip(roles, (" ".join(s.casefold().split()) for s in selectors), strict=True)
        )
    )
    captions = tuple(sorted(zip(roles, predicate.captions, strict=True)))
    return (row["query_image_id"], descriptions), captions


def exact_key(row, public):
    return frozen_key(row), normalized_condition(
        canonical_subject_ids(public)["final_change"]
    )


def build_ledgers(rows, pairs, verified):
    exact, unary = defaultdict(dict), defaultdict(dict)
    conflicts = {"exact": set(), "exact_unary_role_order": set()}
    for sample in rows:
        qid = sample["sample_id"]
        observations = [
            (inference_sample(sample), image, True, f"reviewed_full_positive:{qid}")
            for image in sample["positive_image_ids"]
        ]
        if qid in pairs and qid in verified:
            pair = pairs[qid]
            observations.append(
                (
                    pair["negative"],
                    pair["target"],
                    False,
                    f"accepted_context:{pair['pair_id']}:{verified[qid]['candidate_sha256']}",
                )
            )
        for public, image, value, provenance in observations:
            for name, key, bank in (
                ("exact", exact_key(sample, public), exact),
                ("exact_unary_role_order", unary_key(sample, public), unary),
            ):
                if key is None or (key, image) in conflicts[name]:
                    continue
                previous = bank[key].get(image)
                if previous and previous["value"] != value:
                    conflicts[name].add((key, image))
                    del bank[key][image]
                else:
                    bank[key][image] = {"value": value, "source": provenance}
    return exact, unary, {k: len(v) for k, v in conflicts.items()}


def balance_roles(data, pairs, verified, supported_bindings):
    clusters = album_components(data.samples_by_id.values())
    oracle = {r["sample_id"]: r["oracle"] for r in supported_bindings}
    rows, summary = [], {}
    for split, pair_map in pairs.items():
        orders = defaultdict(Counter)
        count = 0
        for qid, pair in pair_map.items():
            if pair["kind"] != "pure" or qid not in verified:
                continue
            sample = data.samples_by_id[qid]
            texts = (inference_sample(sample), pair["negative"])
            variant = []
            for renamed in (False, True):
                permutation = list(range(len(sample["subjects"])))
                public = list(texts)
                if renamed:
                    positive, permutation = joint_rename(texts[0])
                    negative, other = joint_rename(texts[1])
                    assert other == permutation
                    public = [positive, negative]
                entries = []
                for query, original, label in zip(
                    public, texts, (True, False), strict=True
                ):
                    body, pointers = condition_pointers(query)
                    old_body, old_pointers = condition_pointers(original)
                    assert body == old_body
                    assert [
                        (permutation[p], lo, hi) for p, lo, hi in pointers
                    ] == old_pointers
                    orders[tuple(p for p, _, _ in pointers)][label] += 1
                    entries.append(
                        {"value": label, "public": query, "pointer_spans": pointers}
                    )
                subjects = [
                    {**sample["subjects"][old], "subject_id": query["subject_id"]}
                    for old, query in zip(
                        permutation, public[0]["subjects"], strict=True
                    )
                ]
                slots = oracle.get(qid)
                variant.append(
                    {
                        "renamed": renamed,
                        "subjects": subjects,
                        "entries": entries,
                        "slot_permutation": permutation,
                        "oracle_slots_when_cached": [slots[j] for j in permutation]
                        if slots
                        else None,
                    }
                )
            rows.append(
                {
                    "sample_id": qid,
                    "split": split,
                    "image": pair["target"],
                    "album_component": clusters[album(sample["query_image_id"])],
                    "provenance": verified[qid],
                    "variants": variant,
                }
            )
            count += 1
        assert all(v[True] == v[False] for v in orders.values())
        total = sum(v.total() for v in orders.values())
        summary[split] = {
            "original_pairs": count,
            "variants": count * 2,
            "role_order_majority_accuracy": sum(
                max(v.values()) for v in orders.values()
            )
            / total,
            "pointer_order_counts": {
                str(k): {"positive": v[True], "negative": v[False]}
                for k, v in orders.items()
            },
        }
    return rows, summary


def key_stats(data, pairs, verified, detector, baseline, banks, audit):
    def truth(im):
        index = detector.by_id.get(im)
        if index is None:
            return []
        return align_identities(
            detector.load_geometry(index), data.gt_head_boxes_by_image.get(im, [])
        )

    truth = lru_cache(None)(truth)
    out, link_rows, bindings, matrices = {}, [], [], []
    for split, keys in data.splits.items():
        rows = [data.samples_by_id[k] for k in keys]
        exact, unary, conflicts = banks[split]
        provenance = {r["sample_id"]: r for r in audit["splits"][split]["queries"]}
        results = {}
        for scope, selected in (
            ("all_canonical", rows),
            (
                "verified_pair_catalog",
                [r for r in rows if r["sample_id"] in pairs[split]],
            ),
            (
                "verified_pair_outside_pilot",
                [
                    r
                    for r in rows
                    if r["sample_id"] in pairs[split] and r["sample_id"] not in baseline
                ],
            ),
        ):
            c = Counter()
            groups = []
            for row in selected:
                qid = row["sample_id"]
                anno = provenance[qid]
                ids = set(anno["id_positive_image_ids"])
                positives = set(anno["full_positive_image_ids"])
                usable = ids - positives - set(anno["disputed_image_ids"])
                status = anno["scope_status"]
                c.update(
                    {
                        "queries": 1,
                        f"catalog/{status}": 1,
                        "same_id_image_links": len(ids),
                        "full_positive_links": len(positives),
                        "after_full_positive_removal": len(ids - positives),
                        "after_disagreement_removal": len(usable),
                        "complete_catalog_unselected": len(
                            usable & set(anno["catalog_negative_image_ids"])
                        )
                        if status == "complete_catalog"
                        else 0,
                        "unknown_scope_unselected": len(
                            usable & set(anno["unconfirmed_negative_image_ids"])
                        ),
                        "identity_compatible_unlabeled": len(usable),
                    }
                )
                public = inference_sample(row)
                base, _ = extract(public)
                if base:
                    c.update(
                        parser_supported_queries=1,
                        parser_supported_alternatives=len(usable),
                    )
                direct = exact[exact_key(row, public)]
                same_roles = unary.get(unary_key(row, public), {})
                exact_neg = {
                    im: x for im, x in direct.items() if im in usable and not x["value"]
                }
                broad_neg = {
                    im: x
                    for im, x in same_roles.items()
                    if im in usable and not x["value"]
                }
                c.update(
                    exact_verified_negative_links=len(exact_neg),
                    extra_exact_unary_verified_negative_links=len(
                        broad_neg.keys() - exact_neg.keys()
                    ),
                )
                for im, source in {**broad_neg, **exact_neg}.items():
                    if scope == "all_canonical":
                        link_rows.append(
                            {
                                "split": split,
                                "sample_id": qid,
                                "image": im,
                                "positive_images": sorted(positives),
                                "case": row["case_type"],
                                "parser_supported": bool(base),
                                **source,
                            }
                        )
                    if base:
                        c["parser_supported_verified_negative_links"] += 1
                pair = pairs[split].get(qid)
                if pair is None:
                    continue
                c[f"published_pair/{pair['kind']}"] += 1
                if qid not in verified:
                    continue
                c["audited_text_labels"] += 1
                wrong, _ = extract(pair["negative"])
                if base is None or wrong is None:
                    continue
                c["two_parsed_texts"] += 1
                pure = (
                    pair["kind"] == "pure"
                    and wrong.captions == base.captions[::-1]
                    and base.captions[0] != base.captions[1]
                )
                c["exact_unary_pure_swap"] += pure
                in_cache = (
                    row["query_image_id"] in detector.by_id
                    and pair["target"] in detector.by_id
                )
                c["reference_and_target_in_pilot_crop_cache"] += in_cache
                oracle = (
                    groups_from_truth(
                        row, truth(row["query_image_id"]), truth(pair["target"])
                    )
                    if in_cache
                    else None
                )
                c["oracle_assignable_bpjdets_in_pilot_crop_cache"] += oracle is not None
                if pure:
                    c["pure_swap_in_pilot_crop_cache"] += in_cache
                    c["pure_swap_oracle_assignable_in_pilot_crop_cache"] += (
                        oracle is not None
                    )
                details = {
                    "split": split,
                    "sample_id": qid,
                    "case": row["case_type"],
                    "target": pair["target"],
                    "positive": public,
                    "negative": pair["negative"],
                    "pure": pure,
                    "in_pilot": qid in baseline,
                    "crop_cached": in_cache,
                    "oracle": None,
                    "provenance": verified[qid],
                }
                if oracle:
                    owner, assignment = oracle
                    details["oracle"] = assignment[0][owner.argmax(-1)].tolist()
                groups.append(details)
            result = dict(c)
            result["explicit_groups_2_by_2"] = len(
                both_verified(selected, pairs[split], exact)
            )
            if scope == "all_canonical":
                bindings.extend(groups)
                for g in both_verified(selected, pairs[split], exact):
                    matrices.append({"split": split, **g})
            results[scope] = result
        out[split] = {"filters": results, "exact_provenance_conflicts": conflicts}
    return out, link_rows, bindings, matrices


def audit_pilot(archive, links, groups):
    verified = defaultdict(set)
    for row in links:
        verified[row["sample_id"]].add(row["image"])
    bindings = {row["sample_id"]: row for row in groups}
    output = {}
    for name in NAMES:
        export, rows, _ = load_cohort(archive.pilot, archive.extra, name)
        excluded = negative_exclusions(rows)
        out, intersections = {}, {}
        for seed in SEEDS:
            fixed, _ = archive.fixed("D", name, seed)
            images = fixed["gallery_ids"]
            coords = {im: i for i, im in enumerate(images)}
            identity = identity_candidate_pools(export, rows, images)
            legacy = mine_hard_negatives(rows, fixed, identity, excluded)
            eligible = mine_hard_negatives(
                rows, fixed, identity, excluded, reviewed=verified
            )
            counts = Counter()
            work = {
                "binding_any": set(),
                "binding_complete": set(),
                "binding_correct_complete": set(),
                "pure_complete": set(),
                "image_complete": set(),
            }
            for row in rows:
                qid = row["sample_id"]
                sample = inference_sample(row)
                parsed, _ = extract(sample)
                r = fixed["rows"][qid]
                same = set(identity[qid])
                candidates = [images[i] for i in r["local_indices"][:500].tolist()]
                full = set(row["positive_image_ids"])
                possible = same - full
                coverage = r["coverage"][:500].tolist()
                cross = [
                    i
                    for i, im in enumerate(candidates)
                    if im in possible and im not in excluded.get(qid, ())
                ]
                counts.update(
                    queries=1,
                    id_in_gallery=len(same),
                    after_remove_full=len(possible),
                    after_remove_conflicts=len(possible - excluded.get(qid, set())),
                    after_top500=len(cross),
                    after_predicted_coverage=sum(coverage[i] > 0 for i in cross),
                    legacy_pool_negatives=len(legacy[qid]["semantic"]),
                    legacy_possible_image_pairs=len(legacy[qid]["semantic"])
                    * len(legacy[qid]["positives"]),
                    after_direct_verification=len(eligible[qid]["semantic"]),
                )
                if parsed:
                    counts["after_parser_legacy"] += len(legacy[qid]["semantic"])
                    states = {
                        j: support(r, coords, candidates[j])["evidence"]
                        for j in legacy[qid]["semantic"] + legacy[qid]["positives"]
                    }
                    counts["after_unary_supported_legacy_negatives"] += sum(
                        states[j] in ("complete", "partial")
                        for j in legacy[qid]["semantic"]
                    )
                    counts["after_unary_complete_legacy_negatives"] += sum(
                        states[j] == "complete" for j in legacy[qid]["semantic"]
                    )
                    for j in eligible[qid]["positives"]:
                        for k in eligible[qid]["semantic"]:
                            if states[j] == states[k] == "complete":
                                work["image_complete"].add(
                                    (qid, candidates[j], candidates[k])
                                )
                bind = bindings.get(qid)
                if bind is None:
                    continue
                state = support(r, coords, bind["target"])["evidence"]
                counts[f"verified_binding/{state}"] += 1
                if state in ("partial", "complete"):
                    work["binding_any"].add(qid)
                if state == "complete":
                    work["binding_complete"].add(qid)
                    if bind["pure"]:
                        work["pure_complete"].add(qid)
                    j = int(
                        (r["local_indices"] == coords[bind["target"]])
                        .nonzero()
                        .flatten()[0]
                    )
                    own = r["membership"].gt(0)
                    matched = r["assignment"][j : j + 1].long()
                    slots = (
                        torch.where(own & matched.ge(0), matched, -1).amax(-1).tolist()
                    )
                    if slots == bind["oracle"]:
                        work["binding_correct_complete"].add(qid)
            out[seed] = {
                "filters": dict(counts),
                "supported": {k: len(v) for k, v in work.items()},
            }
            intersections[seed] = work
        output[name] = {
            "by_seed": out,
            "seed_intersection": {
                k: len(intersections[0][k] & intersections[21][k])
                for k in intersections[0]
            },
        }
    return output


def canonical_detector_coverage(detector, pilot_detector, data, groups):
    """Measure possible expansion on the separate canonical BPJDet index."""

    @lru_cache(None)
    def labels(image):
        if image not in detector.by_id:
            return []
        return align_identities(
            detector.load_geometry(detector.by_id[image]),
            data.gt_head_boxes_by_image.get(image, []),
        )

    output = {"cache_id": detector.cache_id, "by_split": {}}
    for split in data.splits:
        rows = [g for g in groups if g["split"] == split]
        resolved, additional = [], set()
        for group in rows:
            row = data.samples_by_id[group["sample_id"]]
            images = (row["query_image_id"], group["target"])
            if groups_from_truth(row, *(labels(image) for image in images)) is None:
                continue
            resolved.append(group)
            if group["pure"]:
                additional.update(
                    image for image in images if image not in pilot_detector.by_id
                )
        output["by_split"][split] = {
            "two_parsed_texts": len(rows),
            "oracle_resolvable_in_canonical_detector": len(resolved),
            "pure_swap_resolvable_in_canonical_detector": sum(
                r["pure"] for r in resolved
            ),
            "new_images_to_encode_to_cover_resolved_pure_swaps": len(additional),
            "new_images": sorted(additional),
        }
    return output


def holdout(data, archive, cohorts):
    opened = [r for name, rows in cohorts.items() if name != "train" for r in rows]
    training = cohorts["train"]
    opened_ids = {r["sample_id"] for r in opened}
    unopened = [
        data.samples_by_id[k] for k in data.splits["val"] if k not in opened_ids
    ]
    roles = {
        "reference": lambda r: [r["query_image_id"]],
        "seed_target": lambda r: [r["target_image_id"]],
        "full_positive": lambda r: r["positive_image_ids"],
    }

    def images(rows):
        return {im for row in rows for fn in roles.values() for im in fn(row)}

    open_images, train_images = images(opened), images(training)
    open_albums, gallery_training = (
        set(map(album, open_images)),
        set(
            split_image_ids(
                load_cohort(archive.pilot, archive.extra, "train")[0], "train"
            )
        ),
    )
    gallery_albums = set(map(album, gallery_training))
    graph = album_components(data.samples_by_id.values())
    open_groups = {graph[a] for a in open_albums}
    train_groups = {graph[a] for a in gallery_albums if a in graph}
    no_graph_overlap = [
        r for r in unopened if graph[album(r["query_image_id"])] not in open_groups
    ]
    stronger = [
        r
        for r in no_graph_overlap
        if graph[album(r["query_image_id"])] not in train_groups
    ]
    per_role = {
        role: {
            "overlap_opened_images": sum(
                bool(set(fn(r)) & open_images) for r in unopened
            ),
            "overlap_calibration_training_images": sum(
                bool(set(fn(r)) & train_images) for r in unopened
            ),
            "overlap_opened_albums": sum(
                bool({album(i) for i in fn(r)} & open_albums) for r in unopened
            ),
            "overlap_projection_gallery_albums": sum(
                bool({album(i) for i in fn(r)} & gallery_albums) for r in unopened
            ),
        }
        for role, fn in roles.items()
    }
    return {
        "opened_val_queries": len(opened),
        "unopened_in_this_campaign_queries": len(unopened),
        "context_held_out_candidate": {
            "queries": len(no_graph_overlap),
            "components": len(
                {graph[album(r["query_image_id"])] for r in no_graph_overlap}
            ),
            "albums": len({album(im) for im in images(no_graph_overlap)}),
        },
        "also_outside_d_train_gallery_components": {
            "queries": len(stronger),
            "albums": len({album(im) for im in images(stronger)}),
        },
        "certified_fully_held_out": {
            "queries": 0,
            "albums": 0,
            "reason": (
                "Earlier checkpoint and recipe selection used full VAL. "
                "No separately verified new album source is registered."
            ),
        },
        "projection_pilot_train_gallery_images": len(gallery_training),
        "calibration_train_queries": len(training),
        "reference_target_full_positive_overlap": per_role,
    }


def main():
    args = arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    torch.set_num_threads(2)
    archive = Archive(args)
    root = args.root / "dataset/data/final"
    data = read_canonical(root)
    cohorts = {
        name: load_cohort(archive.pilot, archive.extra, name)[1] for name in NAMES
    }
    pilot_ids = {r["sample_id"] for rows in cohorts.values() for r in rows}
    catalog = [
        row
        for row in iter_jsonl(root / "context_pairs.jsonl")
        if row["split"] in data.splits
    ]
    pairs = {
        s: vetted_rows(data, [data.samples_by_id[k] for k in keys], s, catalog)
        for s, keys in data.splits.items()
    }
    verified, provenance = published_provenance(root, data, catalog, pairs)
    positive_root = root.parent / "work/positives"
    task_path, decision_path = (
        positive_root / "positive_set_input.jsonl",
        positive_root / "positive_sets.jsonl",
    )
    approval = [
        row
        for row in iter_jsonl(decision_path)
        if row["sample_id"] in data.samples_by_id
    ]
    review = audit_full_positives(
        data,
        [
            row
            for row in iter_jsonl(task_path)
            if row["sample_id"] in data.samples_by_id
        ],
        approval,
    )
    banks = {
        s: build_ledgers([data.samples_by_id[k] for k in keys], pairs[s], verified)
        for s, keys in data.splits.items()
    }
    stats, links, bindings, matrices = key_stats(
        data, pairs, verified, archive.det, pilot_ids, banks, review
    )
    write_jsonl(args.output / "verified-image-links.jsonl", links)
    write_jsonl(args.output / "canonical-supported-text-contrasts.jsonl", bindings)
    write_json(args.output / "verified-2x2.json", matrices)
    balanced, balance_counts = balance_roles(data, pairs, verified, bindings)
    write_jsonl(args.output / "role-balanced-groups.jsonl", balanced)
    print(
        "Canonical label audit",
        {s: r["filters"]["verified_pair_catalog"] for s, r in stats.items()},
        flush=True,
    )
    write_json(
        args.output / "supervision.json",
        {
            "source_sha256": {
                p.name: sha256_file(p)
                for p in (
                    task_path,
                    decision_path,
                    root / "samples.jsonl",
                    root / "context_pairs.jsonl",
                    root / "head_boxes.jsonl",
                )
            },
            "canonical": stats,
            "raw_context_provenance": provenance,
            "role_balanced": balance_counts,
            "positive_decision_schemas": dict(
                Counter(",".join(sorted(d)) for d in approval)
            ),
            "canonical_positive_review_audit": {
                k: v["summary"] for k, v in review["splits"].items()
            },
            "pilot_mining_funnel": audit_pilot(archive, links, bindings),
            "holdout": holdout(data, archive, cohorts),
            "canonical_detector_coverage": canonical_detector_coverage(
                DetectionCache(args.root / "cache/detections"),
                archive.det,
                data,
                bindings,
            ),
            "canonical_negative_policy": (
                "Positive-only decisions leave unselected outcomes unknown. "
                "Context accepts provide one explicit text/image negative. "
                "Exact selector, identity and condition joins precede model support."
            ),
            "main_gate": "BLOCKED_DATA"
            if not any(r["split"] == "train" and r["parser_supported"] for r in links)
            else "CHECK_SUPPORTED_TRAIN_PAIRS",
        },
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
