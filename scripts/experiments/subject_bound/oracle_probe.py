"""Evaluate verified detector assignments separately from predicted inference."""
import argparse
from pathlib import Path
from statistics import fmean

import torch

from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism

from diagnose import groups_from_truth, identity_labels, masked_view, score_inputs, swap_visual
from inputs import Paths, load, read
from models import ContextOnly, Evidence
from train_eval import Cohort, DEVICE, PROTOCOL


def oracle_pairs(model, cache, cohort, labels, logits):
    by_query, swaps = [], []
    for i, sample in enumerate(cohort.rows):
        qid = sample["sample_id"]
        row = cohort.fixed["rows"][qid]
        original = cohort.public[i]
        reference_slots = list(labels.get(sample["query_image_id"], ()))
        reference = cache.load_evidence(torch.tensor([row["query_index"]]))
        same = set(cohort.identities[qid])
        gallery = cohort.fixed["gallery_ids"]
        positives = set(sample["positive_image_ids"])
        exclusions = cohort.excluded.get(qid, set())
        retained, assignments, targets, gold = [], [], [], []
        for j, local in enumerate(row["local_indices"][:cohort.width].tolist()):
            image = gallery[local]
            if image not in same or (image in exclusions and image not in positives):
                continue
            oracle = groups_from_truth(sample, reference_slots, list(labels.get(image, ())))
            if oracle:
                membership, aligned = oracle
                retained.append(j)
                assignments.append(aligned)
                targets.append(int(row["targets"][j]))
                gold.append(image in positives)
        if gold and any(gold) and not all(gold):
            assignment = torch.cat(assignments)
            evidence = cache.load_evidence(torch.tensor(targets), slots=assignment)
            oracle_scores = score_inputs(model, cohort.text, original, reference, evidence, membership, assignment)
            predicted = logits[i, retained]
            keep = torch.tensor(gold)
            result = {"sample_id": qid, "case": sample["case_type"], "positive": int(keep.sum()),
                      "negative": int((~keep).sum())}
            for key, scores in (("oracle", oracle_scores), ("predicted", predicted)):
                diff = scores[keep, None] - scores[None, ~keep]
                ranked = keep[scores.argsort(descending=True, stable=True)]
                ap = (ranked.cumsum(0) / torch.arange(1, len(ranked) + 1))[ranked].mean()
                result[key] = {"accuracy": float((diff > 0).float().mean()), "ties": int((diff == 0).sum()),
                               "ap": float(ap), "comparisons": diff.numel()}
            by_query.append(result)
        pair = cohort.catalog.get(qid)
        if pair is None or pair["kind"] != "pure":
            continue
        target_id = pair["target"]
        pair_oracle = groups_from_truth(sample, reference_slots, list(labels.get(target_id, ())))
        if not pair_oracle:
            continue
        membership, aligned = pair_oracle
        first, second = [((owner > 0) & (aligned[0] >= 0)).nonzero().flatten() for owner in membership]
        if len(first) != len(second):
            continue
        target = cache.load_evidence(torch.tensor([cache.by_id[target_id]]), slots=aligned)
        perm = torch.arange(len(aligned[0]))
        perm[first], perm[second] = second, first

        def score(condition, visual):
            return float(score_inputs(model, cohort.text, condition, reference, visual, membership, aligned)[0])

        positive = score(original, target)
        negative = score(pair["negative"], target)
        zero = masked_view(target, person=False, scene=False, geometry=False)
        swaps.append({
            "sample_id": qid, "case": sample["case_type"], "oracle_pointer_margin": positive - negative,
            "appearance_delta": positive - score(original, swap_visual(target, perm, False)),
            "full_delta": positive - score(original, swap_visual(target, perm, True)),
            "text_only_margin": score(original, zero) - score(pair["negative"], zero),
        })
    return {
        "same_id_candidates_common_to_predicted_and_oracle": by_query,
        "summary": {key: {"accuracy": fmean(row[key]["accuracy"] for row in by_query),
                          "ap": fmean(row[key]["ap"] for row in by_query),
                          "ties": sum(row[key]["ties"] for row in by_query),
                          "comparisons": sum(row[key]["comparisons"] for row in by_query)}
                    for key in ("oracle", "predicted")} if by_query else {},
        "swap_pairs": swaps,
        "swap_summary": {key: {"n": len(swaps), "direction_correct": sum(row[key] > 1e-7 for row in swaps),
                               "ties": sum(abs(row[key]) <= 1e-7 for row in swaps)}
                         for key in ("oracle_pointer_margin", "appearance_delta", "full_delta", "text_only_margin")},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    configure_determinism()
    torch.set_num_threads(3)
    paths = Paths(Path("/workspace/runs"), Path("/dev/shm"), args.output.resolve())
    cache = Evidence(paths, {"crop4"})
    cache.mode = "crop4"
    detection = DetectionCache(paths.detections)
    lock = read(paths.output / "selection-lock.json")
    results = {}
    for seed in PROTOCOL["seeds"]:
        folder = paths.output / f"D-E4-{seed}"
        checkpoint = folder / "checkpoint.pt"
        assert lock["checkpoints"][folder.name]["sha256"] == sha256_file(checkpoint)
        model = ContextOnly("subject-bound", None, **PROTOCOL["model"]).to(DEVICE).eval()
        model.load_state_dict(load(checkpoint)["model"])
        outcomes = {}
        for name in ("dev", "confirm", "extra"):
            cohort = Cohort(paths, cache, name, seed)
            labels = identity_labels(detection, cohort.data)
            scores = load(folder / f"{name}-rankings.pt")
            result = oracle_pairs(model, cache, cohort, labels, scores["H"])
            outcomes[name] = result
            print(seed, name, result["summary"], result["swap_summary"], flush=True)
        results[str(seed)] = outcomes
    write_json(paths.output / "oracle-probe.json", results)


if __name__ == "__main__":
    main()
