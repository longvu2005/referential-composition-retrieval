"""TRAIN role supervision from the aligned target members of each Subject."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.io import sha256_file
from rcr.common.json_views import object_spans, selected_jsonl
from rcr.common.protocol import require_training
from rcr.whoweave.reader.public import verified_pairs


def strict_slots(sample, labels):
    if len(sample["subjects"]) != 2 or any(
        len(s["identity_ids"]) != 1 for s in sample["subjects"]
    ):
        return None, "several_people"
    slots = [
        [
            i
            for i, label in enumerate(labels)
            if label is not None and str(label) == str(s["identity_ids"][0])
        ]
        for s in sample["subjects"]
    ]
    if any(len(rows) != 1 for rows in slots) or slots[0] == slots[1]:
        return None, "not_exactly_one_crop"
    return [rows[0] for rows in slots], "kept"


def member_slots(sample, labels):
    """Detection slots of each Subject's aligned members, at least one per Subject."""
    if len(sample["subjects"]) != 2:
        return None, "not_two_subjects"
    slots = []
    for subject in sample["subjects"]:
        matched = [
            [i for i, label in enumerate(labels) if str(label) == str(identity)]
            for identity in subject["identity_ids"]
        ]
        slots.append([rows[0] for rows in matched if len(rows) == 1])
    if not all(slots):
        return None, "no_matched_member"
    return slots, "kept"


def subject_target(ev, rows):
    """Normalized mean member feature; one member keeps its own feature exactly."""
    rows = torch.tensor(rows, device=ev.device)
    features = F.normalize(
        ev.body[rows].float() + ev.head[rows].float() * ev.head_valid[rows, None],
        dim=-1,
    )
    return features[0] if len(rows) == 1 else F.normalize(features.mean(0), dim=-1)


def inputs_digest(cfg):
    root = Path(cfg["data"]["final_dir"])
    return {
        str(p): sha256_file(p)
        for p in (
            root / "samples.jsonl",
            root / "context_pairs.jsonl",
            Path(cfg["supervision"]["cache_path"]),
        )
    }


def load_targets(cfg, ev, wanted=None):
    require_training(cfg)
    root = Path(cfg["data"]["final_dir"])
    train_ids = set((root / "splits/train.txt").read_text().split())
    if wanted is not None and not set(wanted) <= train_ids:
        raise PermissionError("reader supervision is restricted to TRAIN sample IDs")
    pairs = verified_pairs(
        root / "context_pairs.jsonl",
        "train",
        train_ids if wanted is None else set(wanted),
    )
    samples = {
        s["sample_id"]: s
        for s in selected_jsonl(
            root / "samples.jsonl", "sample_id", {p["sample_id"] for p in pairs}
        )
    }
    if len({p["sample_id"] for p in pairs}) != len(pairs):
        raise ValueError("expected one verified pair per TRAIN sample")
    # The cache is image -> identity per detector slot. Route keys before values.
    labels = object_spans(
        object_spans(Path(cfg["supervision"]["cache_path"]).read_text())["identities"]
    )
    image_rows = {image: i for i, image in enumerate(ev.image_ids)}
    examples, counts = [], Counter()
    for pair in pairs:
        sample = samples[pair["sample_id"]]
        image = sample["target_image_id"]
        identities = json.loads(labels[image])
        j = image_rows[image]
        start, end = ev.offsets[j : j + 2].tolist()
        if len(identities) != end - start:
            raise ValueError("supervision detection slots differ from gallery offsets")
        if cfg["role_reader"]["targets"] == "single":
            slots, reason = strict_slots(sample, identities)
            slots = slots and [[slot] for slot in slots]
        else:
            slots, reason = member_slots(sample, identities)
        counts[pair["case_type"] + "/" + reason] += 1
        if slots is None:
            continue
        target = torch.stack(
            [subject_target(ev, [start + slot for slot in rows]) for rows in slots]
        )
        examples.append(
            {
                "sample": sample,
                "pair": pair,
                "target": target.detach(),
                "detection_rows": [[start + slot for slot in rows] for rows in slots],
            }
        )
    counts["verified"] = len(pairs)
    counts["kept"] = len(examples)
    return examples, dict(counts)
