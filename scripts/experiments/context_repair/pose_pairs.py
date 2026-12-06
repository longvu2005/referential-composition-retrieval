"""Join incompatible, explicitly reviewed TRAIN pose facts into image contrasts."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from rcr.common.data import load_rcr_data, split_samples
from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.proposed.conditions import MENTION, POLARITY, SCENE
from scripts.experiments.context_reasoner.diagnose import album_components

POSE = re.compile(
    r"^(?:who\s+)?(?:is\s+(?:now\s+)?|now\s+)?"
    r"(?P<pose>stands|standing|sits|sitting|seated|lying\s+on)\b"
)
TRANSITION = re.compile(
    r"\b(?:standing up|stands up|sits down|sitting down|half-standing|half-sitting|"
    r"about to|trying to|starting to|getting up|leaning into a seat)\b"
)
STATES = {
    "stands": "standing",
    "standing": "standing",
    "sits": "seated",
    "sitting": "seated",
    "seated": "seated",
    "lying on": "lying",
}


def subject_poses(sample):
    """Read claims in public Subject slot order without access to identity labels."""
    subjects = {str(s["subject_id"]): i for i, s in enumerate(sample["subjects"])}
    text = " ".join(SCENE.sub("", sample["final_change"]).casefold().split())
    mentions = list(MENTION.finditer(text))
    facts = defaultdict(set)
    for i, mention in enumerate(mentions):
        person = subjects.get(mention[1])
        if person is None:
            continue
        end = mentions[i + 1].start() if i + 1 < len(mentions) else len(text)
        clause = text[mention.end() : end].strip(" ,;.")
        if POLARITY.search(clause) or TRANSITION.search(clause):
            continue
        if pose := POSE.match(clause):
            state = STATES[pose["pose"]]
            facts[person].add(state)
    return {p: next(iter(labels)) for p, labels in facts.items() if len(labels) == 1}


def pose_facts(sample):
    """Resolve a public pose label to an identity only for TRAIN supervision."""
    return {
        str(sample["subjects"][slot]["identity_ids"][0]): state
        for slot, state in subject_poses(sample).items()
        if len(sample["subjects"][slot]["identity_ids"]) == 1
    }


def observations(data, rows, decisions):
    by_image = defaultdict(dict)
    conflicts = set()
    for row in rows:
        qid = row["sample_id"]
        declared = decisions[qid]
        ids = set(row["positive_image_ids"])
        if not ids <= set(declared["positive_image_ids"]):
            raise ValueError(f"{qid}: source review differs from the canonical export")
        for image in ids:
            for person, state in pose_facts(row).items():
                evidence = {
                    "pose": state,
                    "reviewed_query": qid,
                    "claim": row["final_change"],
                    "annotated_positive": image,
                }
                # Restrict the logical join to unique canonical occurrences.
                heads = data.gt_head_boxes_by_image.get(image, ())
                if sum(str(b["identity_id"]) == person for b in heads) != 1:
                    continue
                previous = by_image[image].get(person)
                if previous and previous["pose"] != state:
                    conflicts.add((image, person))
                elif previous is None:
                    by_image[image][person] = evidence
    for image, person in conflicts:
        del by_image[image][person]
    return by_image, len(conflicts)


def build(data, decisions):
    rows = split_samples(data, "train")
    albums = album_components(rows)
    evidence, conflicts = observations(data, rows, decisions)
    images_by_person = defaultdict(set)
    for image, heads in data.gt_head_boxes_by_image.items():
        if not data.images_by_id[image]["path"].startswith("train/"):
            continue
        by_person = Counter(str(b["identity_id"]) for b in heads)
        for person, number in by_person.items():
            if number == 1:
                images_by_person[person].add(image)
    results = {}
    contradictory_positive = []
    for row, album in zip(rows, albums, strict=True):
        people = [s["identity_ids"] for s in row["subjects"]]
        if len(people) != 2 or any(len(s) != 1 for s in people):
            continue
        facts = pose_facts(row)
        if not facts:
            continue
        people = [str(s[0]) for s in people]
        candidates = images_by_person[people[0]] & images_by_person[people[1]]
        missing = []
        for image in sorted(candidates - {row["query_image_id"]}):
            proofs = [
                {"identity_id": p, "required": state, **evidence[image][p]}
                for p, state in facts.items()
                if p in evidence.get(image, {}) and state != evidence[image][p]["pose"]
            ]
            if not proofs:
                continue
            if image in row["positive_image_ids"]:
                contradictory_positive.append((row["sample_id"], image))
                continue
            missing.append({"image": image, "contradictions": proofs})
        if missing or any(qid == row["sample_id"] for qid, _ in contradictory_positive):
            results[row["sample_id"]] = {
                "positive": row["positive_image_ids"],
                "negative": missing,
                "claim": row["final_change"],
                "case": row["case_type"],
                "album_component": str(album),
            }
    # A conflict between reviewers on the query's own positives is a stronger
    # reason to abstain than to treat the rest of that query as clean.
    for qid, _ in contradictory_positive:
        results.pop(qid, None)
    return {
        "conflicting_image_pose_facts": conflicts,
        "conflicting_query_positive_cells": contradictory_positive,
        "pose_facts": sum(map(len, evidence.values())),
        "queries": len(results),
        "by_case": dict(Counter(r["case"] for r in results.values())),
        "image_negatives": sum(len(r["negative"]) for r in results.values()),
        "atoms": dict(evidence),
        "contrasts": results,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("final-dir", "decisions", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    args = cli.parse_args()
    data = load_rcr_data(args.final_dir)
    rows = {
        r["sample_id"]: r
        for r in iter_jsonl(args.decisions)
        if r["sample_id"].startswith("train__")
    }
    report = build(data, rows)
    report["review_source_sha256"] = sha256_file(args.decisions)
    report["basis"] = (
        "Mutually exclusive direct pose statements from reviewed Full Positives"
    )
    write_json(args.output, report)
    print(
        {
            k: v
            for k, v in report.items()
            if k
            not in (
                "contrasts",
                "atoms",
                "conflicting_query_positive_cells",
            )
        }
    )


if __name__ == "__main__":
    main()
