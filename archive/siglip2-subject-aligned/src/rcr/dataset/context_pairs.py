"""Build the separate context-pair catalog from canonical RCR annotations."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from rcr.common.io import atomic_write_text, index_unique, load_jsonl
from rcr.dataset.text import CHANGE_PREFIX

PAIR_FILE = "context_pairs.jsonl"
WORK_DIR = Path("dataset/data/work/context_pairs")
CASE_TYPES = {"DUAL", "RELATIONAL"}
SUBJECT_MARKER = re.compile(r"\bsubject\s+(\d+)\b", re.IGNORECASE)


def digest(value) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pair_inputs(samples, images, head_boxes, splits):
    """Resolve each eligible seed pair against the authoritative sample split."""
    by_sample = index_unique(samples, "sample_id", "samples")
    paths = {row["image_id"]: row["path"] for row in images}
    heads = defaultdict(list)
    for row in head_boxes:
        heads[row["image_id"], row["identity_id"]].append(
            [row["x"], row["y"], row["width"], row["height"]]
        )

    def view(image_id, subjects):
        boxes = {
            f"Subject {subject['subject_id']}": sorted(
                box
                for identity in subject["identity_ids"]
                for box in heads.get((image_id, identity), ())
            )
            for subject in subjects
        }
        return {"image_id": image_id, "path": paths[image_id], "boxes": boxes}

    rows = []
    for split, sample_ids in splits.items():
        for sample_id in sample_ids:
            sample = by_sample[sample_id]
            case = sample["case_type"]
            if case not in CASE_TYPES:
                continue

            row = {
                "sample_id": sample_id,
                "split": split,
                "case_type": case,
                "reference": view(sample["query_image_id"], sample["subjects"]),
                "target": view(sample["target_image_id"], sample["subjects"]),
                "subject_sizes": [len(s["identity_ids"]) for s in sample["subjects"]],
                "final_desc": sample["final_desc"],
                "final_change": sample["final_change"],
            }
            rows.append({"pair_id": digest(row), **row})
    return rows


def normalize_negative_change(text: str, original: str) -> str:
    """Canonicalize the text without judging the edit against the image."""
    if not isinstance(text, str):
        raise ValueError("the rewritten condition must be text")
    sentence = " ".join(text.strip().strip('`"').split()).strip('"')
    if sentence.lower().startswith(CHANGE_PREFIX):
        sentence = sentence[len(CHANGE_PREFIX) :]
    sentence = sentence.strip().rstrip(".;:!?").rstrip()
    sentence = SUBJECT_MARKER.sub(lambda m: f"Subject {m[1]}", sentence)
    if set(SUBJECT_MARKER.findall(sentence)) != {"1", "2"}:
        raise ValueError("the rewritten condition must mention Subject 1 and Subject 2")
    change = CHANGE_PREFIX + sentence
    if change.casefold() == " ".join(original.split()).rstrip(".;:!?").casefold():
        raise ValueError("the rewritten condition is unchanged")
    return change


def validate_candidate(pair: dict, candidate: dict) -> str:
    """Return canonical candidate text after checking its recorded fingerprint."""
    value = normalize_negative_change(
        candidate["negative_change"], pair["final_change"]
    )
    pair_id = pair["pair_id"]
    if candidate["negative_change"] != value:
        raise ValueError(f"{pair_id}: candidate condition is not canonical")
    contents = {
        key: content for key, content in candidate.items() if key != "candidate_sha256"
    }
    if candidate["candidate_sha256"] != digest(contents):
        raise ValueError(f"{pair_id}: candidate fingerprint differs")
    return value


def write_catalog(output, pairs, *, work_dir=WORK_DIR):
    """Publish the inventory with accepted labels bound to reviewed candidates."""
    candidates, reviews = (
        index_unique(load_jsonl(path), "pair_id", str(path)) if path.is_file() else {}
        for path in (work_dir / "candidates.jsonl", work_dir / "reviewed.jsonl")
    )
    rows = []
    for pair in pairs:
        pair_id = pair["pair_id"]
        row = {
            **{
                key: pair[key] for key in ("pair_id", "sample_id", "split", "case_type")
            },
            "query_image_id": pair["reference"]["image_id"],
            "target_image_id": pair["target"]["image_id"],
            "status": "pending_generation",
        }
        candidate = candidates.get(pair_id)
        if candidate is not None:
            status = candidate["status"]
            if status in {"skip", "error"}:
                row.update(status=status, reason=candidate["reason"])
            elif status == "candidate":
                value = validate_candidate(pair, candidate)
                review = reviews.get(pair_id)
                if (
                    review is None
                    or review["candidate_sha256"] != candidate["candidate_sha256"]
                ):
                    row["status"] = "pending_review"
                elif review["decision"] in {"accept", "reject"}:
                    row["status"] = (
                        "verified" if review["decision"] == "accept" else "rejected"
                    )
                else:
                    raise ValueError(
                        f"{pair_id}: review decision must be accept or reject"
                    )
                if row["status"] == "verified":
                    if "negative_change" in review:
                        value = normalize_negative_change(
                            review["negative_change"], pair["final_change"]
                        )
                    row.update(negative_change=value, source=candidate["source"])
            else:
                raise ValueError(f"{pair_id}: invalid candidate status {status!r}")
        rows.append(row)
    atomic_write_text(
        output,
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
    )
    return rows
