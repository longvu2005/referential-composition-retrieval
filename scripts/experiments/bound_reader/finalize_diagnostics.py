"""Reconcile detection and first-failure counts and combine opened VAL contrasts."""

import argparse
import gzip
import json
from collections import Counter, defaultdict

import numpy as np
import torch
from audit_ladder import (
    ARMS,
    FAILURES,
    FAMILIES,
    Archive,
    Truth,
    arguments,
    first_failure,
    ratio,
)
from cohorts import load_cohort
from inputs import read
from ladder_scores import annotation_index, binding_report, dual_support
from prepare_unary import NAMES, SEEDS, album_components
from unary import extract

from rcr.common.data import inference_sample
from rcr.common.io import write_json


def revise_record(row, target_miss):
    for arm in row["arms"].values():
        arm["flags"] = (arm["flags"] & ~2) | (2 if target_miss else 0)
        arm["first"] = int(first_failure(torch.tensor(arm["flags"])))


def fail_counts(bits):
    first = first_failure(bits)
    counts = Counter(
        {
            f"first/{label}": int(first.eq(i + 1).sum())
            for i, label in enumerate(FAILURES)
        }
    )
    counts["first/clear"] = int(first.eq(0).sum())
    counts[f"flag/{FAILURES[1]}"] = int(bits.bitwise_and(2).ne(0).sum())
    return counts


def reconcile(archive, output, family, cohort, seed, rows, truth, annotation):
    def file(prefix):
        return output / f"{prefix}-{family}-{cohort}-{seed}.json.gz"

    fixed, _ = archive.fixed(family, cohort, seed)
    with gzip.open(file("full-positives"), "rt") as stream:
        positives = json.load(stream)
    with gzip.open(file("binding"), "rt") as stream:
        bindings = json.load(stream)
    path = output / f"evidence-{family}-{cohort}-{seed}.npz"
    with np.load(path) as saved:
        evidence = {k: torch.from_numpy(saved[k]) for k in saved.files}
    positive_index = defaultdict(list)
    binding_index = {r["sample_id"]: r for r in bindings}
    for record in positives:
        positive_index[record["query"]].append(record)
    agg = defaultdict(Counter)
    more = defaultdict(Counter)
    correct_at_full_confidence = defaultdict(Counter)
    for i, sample in enumerate(rows):
        qid = sample["sample_id"]
        case = sample["case_type"]
        row = fixed["rows"][qid]
        parsed, _ = extract(inference_sample(sample))
        groups, labels, gt = truth.query(sample, row["query_index"])
        required = torch.cat(groups)
        upper = len(fixed["coarse_topm"][i])
        ids = row["targets"][:upper].long()
        authored_ids = annotation[ids[:, None], required]
        seen_ids = (truth.labels[ids, :, None] == required).any(1)
        missed = (authored_ids & ~seen_ids).any(1)
        missing_gallery_id = ~authored_ids.all(1)
        near_duplicates = truth.duplicated[ids].any(1)
        link_conflict = truth.head_link_conflict[ids].any(1)
        assert torch.equal(authored_ids.all(1), evidence["same_id"][i])
        evidence["flags"][:, i].bitwise_and_(~2)
        evidence["flags"][:, i].bitwise_or_(missed.short() << 1)
        full = evidence["full"][i]
        same_id = evidence["same_id"][i]
        if qid in binding_index:
            b = binding_index[qid]
            ii = archive.det.by_id[b["target"]]
            annotation_missed = annotation[ii, required] & ~(
                truth.labels[ii, :, None] == required
            ).any(0)
            revise_record(b, bool(annotation_missed.any()))
        after = positive_index[qid]
        for p in after:
            ii = archive.det.by_id[p["image"]]
            annotation_missed = annotation[ii, required] & ~(
                truth.labels[ii, :, None] == required
            ).any(0)
            revise_record(p, bool(annotation_missed.any()))
        for scope, mask in (
            ("top500", torch.ones_like(full)),
            ("id_top500", same_id),
            ("full_top500", full),
        ):
            out = Counter(
                pairs=int(mask.sum()),
                annotated_target_ids=int(authored_ids[mask].sum()),
                targets_with_required_ids_absent=int((mask & missing_gallery_id).sum()),
                target_duplicate_pairs=int((mask & near_duplicates).sum()),
                target_head_link_conflict_pairs=int((mask & link_conflict).sum()),
            )
            full_confidence = evidence["coverage"][i].ge(1 - 1e-6) & mask
            correct = evidence["structural_correct"][0, i] & full_confidence
            for kind in ("all", case):
                more[kind, scope].update(out)
                correct_at_full_confidence[kind, scope].update(
                    coverage_one=int(full_confidence.sum()), correct=int(correct.sum())
                )
                for j, arm in enumerate(ARMS):
                    agg[arm, kind, scope].update(
                        fail_counts(evidence["flags"][j, i, mask])
                    )
        for scope, batch in (
            ("full_all", after),
            ("full_parser", after if parsed else []),
        ):
            im = torch.tensor(
                [archive.det.by_id[p["image"]] for p in batch], dtype=torch.long
            )
            out = Counter(
                pairs=len(batch),
                annotated_target_ids=len(required) * len(batch),
                target_duplicate_pairs=int(truth.duplicated[im].any(1).sum()),
                target_head_link_conflict_pairs=int(
                    truth.head_link_conflict[im].any(1).sum()
                ),
            )
            for kind in ("all", case):
                more[kind, scope].update(out)
                for arm in ARMS:
                    bits = torch.tensor(
                        [p["arms"][arm]["flags"] for p in batch], dtype=torch.int16
                    )
                    agg[arm, kind, scope].update(fail_counts(bits))
    new_first = first_failure(evidence["flags"])
    edits = int(new_first.ne(evidence["first"]).sum())
    evidence["first"] = new_first
    np.savez_compressed(path, **{k: v.numpy() for k, v in evidence.items()})
    for prefix, batch in (("full-positives", positives), ("binding", bindings)):
        with gzip.open(file(prefix), "wt") as stream:
            json.dump(batch, stream, ensure_ascii=False)
    stats_path = output / f"support-{family}-{cohort}-{seed}.json"
    stats = read(stats_path)
    for (a, case, scope), counts in agg.items():
        m = stats["targets"][a][case][scope]
        assert sum(v for k, v in counts.items() if k.startswith("first/")) == m["pairs"]
        extra = more[case, scope]
        assert extra["pairs"] == m["pairs"]
        m.update(counts)
        m.update(extra)
        m["matching_recall_given_target_detected"] = ratio(
            m["right"], m["available_target_ids"]
        )
        m["matching_recall_end_to_end"] = ratio(
            m["right"], extra["annotated_target_ids"]
        )
        old = "full_assignment_accuracy_all_candidates_including_expected_nulls"
        if old in m:
            m["full_assignment_accuracy_detectable_including_expected_nulls"] = m.pop(
                old
            )
        m["duplicate_detection_rate"] = ratio(
            extra["target_duplicate_pairs"], m["pairs"]
        )
        m["suspected_head_body_link_rate"] = ratio(
            extra["target_head_link_conflict_pairs"], m["pairs"]
        )
        if a == "O0" and (case, scope) in correct_at_full_confidence:
            high = correct_at_full_confidence[case, scope]
            m["coverage_one_not_correct_complete"] = (
                high["coverage_one"] - high["correct"]
            )
            m["coverage_one"] = high["coverage_one"]
    stats["interpretation"] = {
        "condition_12": "Measured only on the explicitly reviewed text pairs.",
        "first": "First flagged stage by the fixed audit order. Flags can co-occur.",
        "target_absence": "Missing annotation identities and detector misses differ.",
        "duplicate_detection": "Body or valid head detections with IoU > 0.9.",
        "head_body_link": "A head claim falls outside its body or loses the GT match.",
    }
    write_json(stats_path, stats)
    print("Reconciled", family, cohort, seed, "first-stage changes", edits, flush=True)
    return positives, bindings, edits


def main():
    args = arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    torch.set_num_threads(2)
    archive = Archive(args)
    cohorts = {name: load_cohort(archive.pilot, archive.extra, name) for name in NAMES}
    component = album_components(
        [row for _, rows, _ in cohorts.values() for row in rows]
    )
    clusters = {
        r["sample_id"]: component[r["query_image_id"].split("_", 1)[0]]
        for _, rows, _ in cohorts.values()
        for r in rows
    }
    truth = Truth(archive.det, cohorts["train"][0])
    annotation = annotation_index(cohorts["train"][0], archive.det, truth.codes)
    results, combined, changed = {}, {}, {}
    for family in FAMILIES:
        results[family] = {}
        earlier = {seed: [] for seed in SEEDS}
        for name, (_, rows, _) in cohorts.items():
            positives, bindings = {}, {}
            for seed in SEEDS:
                pos, bind, edits = reconcile(
                    archive, args.output, family, name, seed, rows, truth, annotation
                )
                positives[seed], bindings[seed] = pos, bind
                changed[f"{family}/{name}/{seed}"] = edits
                if name != "train":
                    earlier[seed].extend(bind)
            results[family][name] = {
                "positive_support": dual_support(positives),
                "binding": binding_report(bindings, clusters),
            }
        combined[family] = binding_report(earlier, clusters)
    write_json(args.output / "ladder-summary.json", results)
    write_json(args.output / "opened-val-binding.json", combined)
    write_json(
        args.output / "failure-mask-verification.json",
        {"first_stage_edits": changed, "ranks_or_H_changed": False},
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
