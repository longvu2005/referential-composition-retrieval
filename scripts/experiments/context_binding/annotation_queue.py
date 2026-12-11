"""Prepare blinded, four-cell TRAIN reviews without turning omissions into labels."""

import csv
import hashlib
import json
from collections import Counter, defaultdict

import torch

from rcr.common.data import load_rcr_data
from scripts.experiments.context_binding.prepare import RUN, pair_train_layout
from scripts.experiments.context_optim.common import ROOT, Cohort, load_torch


def select(c, samples, reviews, cap):
    """Prioritize target coverage and a difficult genuine same-ID comparison."""
    artifact = load_torch(RUN / "phase1/raw" / f"h-{c.key}.pt")
    output = c.output
    candidates = defaultdict(list)
    for i, row in enumerate(samples):
        sid = row["sample_id"]
        if sid not in reviews:
            continue
        review = reviews[sid]
        archive_pos = torch.tensor(
            [
                output["gallery_ids"][j] == row["target_image_id"]
                for j in output["coarse_topm"][i].tolist()
            ]
        )
        if not archive_pos.any():
            continue
        m = int(archive_pos.nonzero()[0])
        mask = c.same[i] & ~c.full[i] & c.context[i]
        if not mask.any() or not c.context[i, m]:
            continue
        raw = artifact["sgts"][i, :, 0]
        strong = output["final_scores"][i]
        disagreement = ((raw > raw[m]) != (strong > strong[m])).float()
        # Difficult and disputed ranking positions are the most informative to review.
        priority = (disagreement + (strong - strong[m]).abs().neg().exp()).masked_fill(
            ~mask, -torch.inf
        )
        for m2 in priority.argsort(descending=True, stable=True)[:4].tolist():
            if not mask[m2]:
                continue
            image = output["gallery_ids"][output["coarse_topm"][i, m2]]
            method = "pure_swap" if review["pure"] else "rewrite"
            candidates[(row["case_type"], method)].append(
                (float(priority[m2]), sid, image)
            )
    rows, used, component_counts = [], set(), Counter()
    for group, items in sorted(candidates.items()):
        n = 0
        for _, sid, image in sorted(items, reverse=True):
            component = reviews[sid]["component"]
            if sid in used or component_counts[component, group] >= 2:
                continue
            used.add(sid)
            component_counts[component, group] += 1
            rows.append((sid, image))
            n += 1
            if n == cap:
                break
    return rows


def main():
    torch.set_num_threads(4)
    data = load_rcr_data(ROOT / "dataset/data/final")
    reviews = {
        r["sample_id"]: r for r in json.loads((RUN / "train-verified.json").read_text())
    }
    c = Cohort("train", 0)
    selected = select(c, c.samples, reviews, 16)
    train, regions = pair_train_layout()
    sid_paths = defaultdict(list)
    for i, (row, region) in enumerate(
        zip(train["ints"].tolist(), regions, strict=True)
    ):
        if row[-1] == 0:
            sid_paths[train["groups"][row[0]]["sample_id"]].append(
                (region["image_id"], i)
            )
    # Backfill components outside the smaller retrieval pilot with scoped catalog rows.
    seen = {sid for sid, _ in selected}
    for sid in sorted(reviews, key=lambda k: hashlib.sha256(k.encode()).digest()):
        if sid not in seen and sid_paths[sid] and len(selected) < 96:
            selected.append((sid, sid_paths[sid][0][0]))
    out = RUN / "annotation-queue"
    out.mkdir(exist_ok=True)
    sources, questions = [], []
    for sid, alternate in selected:
        review = reviews[sid]
        sample = data.samples_by_id[sid]
        key = hashlib.sha256((sid + ":" + alternate).encode()).hexdigest()[:16]
        swap_text, swap_image = int(key[0], 16) % 2, int(key[1], 16) % 2
        texts = [sample["final_change"], review["negative_change"]][
            :: 1 - 2 * swap_text
        ]
        images = [sample["target_image_id"], alternate][:: 1 - 2 * swap_image]
        heads = []
        for image in images:
            roles = {
                str(m): x["subject_id"]
                for x in sample["subjects"]
                for m in x["identity_ids"]
            }
            heads.append(
                [
                    {
                        **{k: v for k, v in b.items() if k != "identity_id"},
                        "subject_id": roles[str(b["identity_id"])],
                    }
                    for b in data.gt_head_boxes_by_image[image]
                    if str(b["identity_id"]) in roles
                ]
            )
        questions.append(
            {
                "item": key,
                "case": sample["case_type"],
                "reference": f"train/{sample['query_image_id']}.jpg",
                "description": sample["final_desc"],
                "conditions": texts,
                "targets": [f"train/{x}.jpg" for x in images],
                "bound_subject_heads": heads,
            }
        )
        sources.append(
            {
                "item": key,
                "sample_id": sid,
                "training_album_component": review["component"],
                "source": review["pair_id"],
                "candidate_sha256": review["candidate_sha256"],
                "existing_verified_target_index": swap_image,
                "existing_verified_true_condition_index": swap_text,
                "pure_swap": review["pure"],
            }
        )
    for name, rows in (("review", questions), ("provenance", sources)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with (out / "labels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "item",
                "image_A_text_A",
                "image_A_text_B",
                "image_B_text_A",
                "image_B_text_B",
                "role_swap_changes_truth_in_A",
                "role_swap_changes_truth_in_B",
                "notes",
            )
        )
        writer.writerows([x["item"], *([""] * 7)] for x in questions)
    print(len(questions), "blinded review units", Counter(x["case"] for x in questions))


if __name__ == "__main__":
    main()
