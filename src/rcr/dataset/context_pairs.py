"""Build the separate context-pair catalog from canonical RCR annotations."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from rcr.common.io import atomic_write_text, index_unique, load_jsonl
from rcr.dataset.text import CHANGE_PREFIX, validate_review_output

PAIR_FILE = "context_pairs.jsonl"
WORK_DIR = Path("dataset/data/work/context_pairs")
CASE_TYPES = {"DUAL", "RELATIONAL"}
ROLE = re.compile(r"\bSubject ([12])\b")
DIRECTION = re.compile(r"\b(left|right)(?= of (?:the )?Subject [12]\b)")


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


def apply_edit(pair, edit_type: str, original: str, replacement: str) -> str:
    """Apply one visibly scoped edit; preserve the canonical text verbatim elsewhere."""
    change = pair["final_change"]
    condition = change.removeprefix(CHANGE_PREFIX)
    if not original or original != original.strip() or condition.count(original) != 1:
        raise ValueError("original_span must match exactly once inside the condition")
    roles = ROLE.findall(original)
    if edit_type == "spatial_direction" and pair["case_type"] == "RELATIONAL":
        expected, count = DIRECTION.subn(
            lambda m: "right" if m[1] == "left" else "left", original
        )
        if count != 1 or set(roles) != {"1", "2"} or replacement != expected:
            raise ValueError("spatial edit must invert one left/right relation")
    elif edit_type == "action_role_swap":
        expected = ROLE.sub(lambda m: f"Subject {3 - int(m[1])}", original)
        if (
            sorted(roles) != ["1", "2"]
            or len(set(pair["subject_sizes"])) != 1
            or replacement != expected
        ):
            raise ValueError(
                "action edit must exchange the two compatible Subject markers"
            )
    else:
        raise ValueError("edit type is incompatible with this query")
    negative = CHANGE_PREFIX + condition.replace(original, replacement, 1)
    validate_review_output(
        pair["case_type"], {"final_desc": pair["final_desc"], "final_change": negative}
    )
    return negative


def write_catalog(output, pairs, *, work_dir=WORK_DIR):
    """Publish the inventory and merge only current, explicitly reviewed eval labels."""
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
                value = apply_edit(
                    pair,
                    candidate["edit_type"],
                    candidate["original_span"],
                    candidate["replacement_span"],
                )
                if candidate["negative_change"] != value:
                    raise ValueError(
                        f"{pair_id}: candidate text does not match its edit"
                    )
                fingerprint = digest(
                    {
                        key: content
                        for key, content in candidate.items()
                        if key != "candidate_sha256"
                    }
                )
                if candidate["candidate_sha256"] != fingerprint:
                    raise ValueError(f"{pair_id}: candidate fingerprint differs")
                review = reviews.get(pair_id)
                if pair["split"] == "train":
                    row["status"] = "unverified"
                elif review is None or review["candidate_sha256"] != fingerprint:
                    row["status"] = "pending_review"
                elif review["decision"] in {"accept", "reject"}:
                    row["status"] = (
                        "verified" if review["decision"] == "accept" else "rejected"
                    )
                else:
                    raise ValueError(
                        f"{pair_id}: review decision must be accept or reject"
                    )
                if row["status"] in {"verified", "unverified"}:
                    row.update(
                        edit_type=candidate["edit_type"],
                        negative_change=value,
                        source=candidate["source"],
                    )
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
