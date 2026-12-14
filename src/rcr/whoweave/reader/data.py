"""Strict TRAIN role supervision; pairs without one crop per Subject are not fitted."""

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
        slots, reason = strict_slots(sample, identities)
        counts[pair["case_type"] + "/" + reason] += 1
        if slots is None:
            continue
        rows = torch.tensor([start + slot for slot in slots], device=ev.device)
        target = (
            ev.body[rows].float() + ev.head[rows].float() * ev.head_valid[rows, None]
        )
        examples.append(
            {
                "sample": sample,
                "pair": pair,
                "target": F.normalize(target, dim=-1).detach(),
            }
        )
    counts["verified"] = len(pairs)
    counts["kept"] = len(examples)
    return examples, dict(counts)
