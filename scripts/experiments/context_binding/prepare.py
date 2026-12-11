"""Trace supervision and prepare canonical TRAIN rows for the context pilot."""

import json
from collections import Counter

import torch

from rcr.common.data import inference_sample, load_rcr_data, split_samples
from rcr.common.io import iter_jsonl, sha256_file
from rcr.dataset.positives import validate_positive_set
from scripts.experiments.context_general.build_plan import PLAN, anonymize
from scripts.experiments.context_optim.common import OUT as OPTIM
from scripts.experiments.context_optim.common import ROOT, load_torch
from scripts.experiments.context_reasoner.diagnose import album_components
from scripts.experiments.context_reasoner.supervision import (
    exact_image_labels,
    pure_swap,
    verified_reviews,
)

RUN = ROOT / "runs/rcr-context-binding-20261207"
WORK = ROOT / "dataset/data/work"


def review_index(samples, tracked):
    task_path = WORK / "positives/positive_set_input.jsonl"
    decision_path = WORK / "positives/positive_sets.jsonl"
    decisions = {
        r["sample_id"]: r
        for r in iter_jsonl(decision_path)
        if r["sample_id"] in tracked
    }
    valid = {}
    status = Counter()
    for task in iter_jsonl(task_path):
        sid = task["sample_id"]
        if sid not in tracked:
            continue
        sample = samples[sid]
        keys = ("case_type", "query_image_id", "subjects", "final_desc", "final_change")
        if (
            sid not in decisions
            or task["seed_target_image_id"] != sample["target_image_id"]
            or any(task[k] != sample[k] for k in keys)
        ):
            status["missing_or_stale"] += 1
            continue
        labels = validate_positive_set(task, decisions[sid])["positive_image_ids"]
        if set(labels) != set(sample["positive_image_ids"]):
            status["decision_differs"] += 1
            continue
        valid[sid] = set(c["image_id"] for c in task["candidates"])
        status["matched"] += 1
    return valid, status


def pair_train_layout():
    train = load_torch(PLAN / "trainlarge.pt")
    old = json.loads((OPTIM / "regions/plan-train-large.json").read_text())
    by_id = {q["sample_id"]: q for q in old["queries"]}
    regions = []
    for group in train["groups"]:
        for entry in by_id[group["sample_id"]]["entries"]:
            regions.append(old["rows"][entry["row"]])
    assert len(regions) == len(train["ints"])
    return train, regions


def main():
    torch.set_num_threads(4)
    RUN.mkdir(parents=True, exist_ok=True)
    data = load_rcr_data(ROOT / "dataset/data/final")
    samples = split_samples(data, "train")
    by_id = {s["sample_id"]: s for s in samples}
    albums = dict(zip(by_id, album_components(samples).tolist(), strict=True))
    train, regions = pair_train_layout()
    single = load_torch(PLAN / "single-train.pt")
    single_plan = json.loads((PLAN / "people-plan.json").read_text())
    single_regions = (
        json.loads((OPTIM / "regions/plan-768.json").read_text())["rows"]
        + single_plan["rows"]
    )
    scope, status = review_index(
        by_id, {r["sample_id"] for x in (train, single) for r in x["groups"]}
    )
    accepted, counts = verified_reviews(data, "train", WORK / "context_pairs")
    exact, collisions = exact_image_labels(samples, accepted)
    texts = json.loads((PLAN / "texts.json").read_text())
    neg_rows, label_rows = [], []
    stats = Counter()
    for index, (row, region) in enumerate(
        zip(train["ints"].tolist(), regions, strict=True)
    ):
        gi, ti, *_, positive = row
        group = train["groups"][gi]
        sample_id = group["sample_id"]
        sample, image_id = by_id[sample_id], region["image_id"]
        assert texts[ti]["key"] == f"q:{sample_id}"
        assert bool(positive) == (image_id in sample["positive_image_ids"])
        scoped = image_id in scope.get(sample_id, ())
        decision = "positive" if positive else "catalog_negative"
        stats[f"{group['case']}/{decision if scoped else 'outside_scope'}"] += 1
        label_rows.append(bool(scoped))
        if sample_id not in accepted or image_id != sample["target_image_id"]:
            continue
        public = inference_sample(sample)
        negative = accepted[sample_id]["negative_change"]
        neg_text = anonymize({**public, "final_change": negative})
        if neg_text is None or sorted({s[2] for s in neg_text["spans"]}) != [0, 1]:
            stats["missing_negative_mentions"] += 1
            continue
        pure = pure_swap(public["final_change"], negative)
        review = accepted[sample_id]
        if pure:
            assert texts[ti]["text"] == neg_text["text"]
        neg_rows.append(
            {
                "index": index,
                "text_index": ti,
                "sample_id": sample_id,
                "image_id": image_id,
                "case": group["case"],
                "component": albums[sample_id],
                "pure": pure,
                "key": f"verified-train:{sample_id}",
                **neg_text,
                **review,
            }
        )
        stats[f"{group['case']}/{'pure' if pure else 'rewrite'}_accepted"] += 1
    (RUN / "train-verified.json").write_text(json.dumps(neg_rows, indent=2) + "\n")
    single_scoped = []
    for row in single["ints"].tolist():
        sid = single["groups"][row[0]]["sample_id"]
        image = single_regions[row[2]]["path"].split("/")[-1].removesuffix(".jpg")
        assert bool(row[-1]) == (image in by_id[sid]["positive_image_ids"])
        inside = image in scope.get(sid, ())
        single_scoped.append(inside)
        decision = "positive" if row[-1] else "catalog_negative"
        stats[
            f"{by_id[sid]['case_type']}/{decision if inside else 'outside_scope'}"
        ] += 1
    torch.save(
        {
            "pair_scope": torch.tensor(label_rows),
            "single_scope": torch.tensor(single_scoped),
            "pair_albums": [albums[r["sample_id"]] for r in train["groups"]],
            "single_albums": [albums[r["sample_id"]] for r in single["groups"]],
        },
        RUN / "supervision.pt",
    )
    summary = {
        "validation_catalog_archived": "1799/1799 queries exposed in prior archive",
        "canonical_train_rewrites": counts,
        "exact_verified_same_caption_image_groups": len(exact),
        "exact_join_conflicts": collisions,
        "catalog_and_decision": status,
        "used_labels": stats,
        "train_components": dict(Counter(albums.values()).most_common()),
        "inputs": {
            str(p.relative_to(ROOT)): sha256_file(p)
            for p in (
                WORK / "positives/positive_set_input.jsonl",
                WORK / "positives/positive_sets.jsonl",
                WORK / "context_pairs/candidates.jsonl",
                WORK / "context_pairs/reviewed.jsonl",
                data.final_dir / "context_pairs.jsonl",
                PLAN / "trainlarge.pt",
                PLAN / "single-train.pt",
            )
        },
    }
    (RUN / "supervision.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "train_components"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
