"""Replay the DEV-locked pilot on already-opened validation cohorts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from rcr.common.data import inference_sample, load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.dataset.context_pairs import SUBJECT_MARKER
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.conditions import caption_prompt, condition
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    re_rank,
    subsets,
    summarize,
)
from scripts.experiments.context_reasoner.evaluate import (
    common_scale,
    paired,
    readout_scores,
    verified_scores,
)
from scripts.experiments.context_reasoner.evidence import prompts
from scripts.experiments.context_reasoner.pack_scores import Pairs
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_reasoner.scorer import (
    FEATURES,
    FeatureBank,
    ordered_reads,
    raw_scores,
)
from scripts.experiments.context_reasoner.supervision import (
    has_directed_evidence,
    pure_swap,
    slots_for,
    verified_reviews,
)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def source_rows(args, lock):
    cohorts = {}
    for name, baseline, final in args.baseline:
        digest = sha256_file(baseline)
        if digest != lock["held_baselines_sha256"][name]:
            raise ValueError(f"{name}: baseline differs from DEV lock")
        data = load_rcr_data(final)
        output, _, samples = load_artifact(baseline, data)
        cohorts[name] = (data, output, samples)
    return cohorts


def wanted(verified, sample):
    qid = sample["sample_id"]
    if qid not in verified:
        return None
    row = inference_sample(sample)
    neg = {**row, "final_change": verified[qid]["negative_change"]}
    pure = pure_swap(row["final_change"], neg["final_change"])
    if pure and not has_directed_evidence(row):
        return None
    return {
        "sample_id": qid,
        "positive": row,
        "negative": neg,
        "target": sample["target_image_id"],
        "case": sample["case_type"],
        "pure_swap": pure,
        "review": verified[qid],
    }


def candidate_rows(output, samples, detector):
    gated = output["complete_support"] & output["confidence"].gt(0)
    for i, sample in enumerate(samples):
        ids = gated[i].nonzero().flatten()
        if not len(ids):
            continue
        images = [
            output["gallery_ids"][g] for g in output["coarse_topm"][i, ids].tolist()
        ]
        image_indices = torch.tensor([detector.by_id[im] for im in images])
        yield (
            i,
            sample,
            ids,
            images,
            image_indices,
            output["target_slots"][i][ids].long(),
        )


def request(args, lock, original):
    detector = DetectionCache(args.detections)
    canonical = load_rcr_data(args.canonical)
    verified, _ = verified_reviews(canonical, "val", args.review_work)
    needed_text, slots, reviews = set(), set(), {}
    for _, output, samples in source_rows(args, lock).values():
        for _, sample, _, _, images, selected in candidate_rows(
            output, samples, detector
        ):
            needed_text.update(prompts(sample))
            slots.update((detector.offsets[images, None] + selected).flatten().tolist())
        for sample in samples:
            if item := wanted(verified, sample):
                reviews[item["sample_id"]] = item
                needed_text.update(prompts(item["positive"]))
                needed_text.update(prompts(item["negative"]))
                target = detector.by_id[item["target"]]
                known = align_identities(
                    detector.load_geometry(target),
                    canonical.gt_head_boxes_by_image.get(item["target"], ()),
                    settings={"head_iou": 0.50, "match_offset": 0.30},
                )
                if gold := slots_for(sample, known):
                    slots.update(
                        (detector.offsets[target] + torch.tensor(gold)).tolist()
                    )
    write_json(
        args.output,
        {
            "detection_cache_id": original["detection_cache_id"],
            "texts": sorted(needed_text - set(original["texts"]) - {""}),
            "slots": sorted(slots - set(original["slots"])),
            "pairs": [],
            "reviews": reviews,
            "lock_sha256": sha256_file(args.lock),
        },
    )


def blend(original, base, new_request, new):
    request = {
        "slots": original["slots"] + new_request["slots"],
        "pairs": original["pairs"],
    }
    features = {
        "text": {
            "texts": base["text"]["texts"] + new["text"]["texts"],
            "vectors": torch.cat((base["text"]["vectors"], new["text"]["vectors"])),
        },
        "body_patch": torch.cat((base["body_patch"], new["body_patch"])),
        "union": base["union"],
        "union_valid": base["union_valid"],
    }
    return request, features


def score_one(bank, pairs, data, output, samples, reviews, champion, seed):
    method = champion["arm"]
    readout = champion["weights"][seed]
    learned = {
        method: torch.nn.functional.pad(readout, (0, len(FEATURES) - len(readout)))
    }
    baseline_mask = output["context_support"] & output["confidence"].gt(0)
    support = torch.zeros_like(baseline_mask)
    raw = {
        arm: torch.zeros((*baseline_mask.shape, 2))
        for arm in (method, "native_roles", "A4")
    }
    verified = []
    invariance = Counter()
    for i, sample, indices, images, image_rows, slots in candidate_rows(
        output, samples, bank.detector
    ):
        evidence = bank.gather(image_rows, slots, union=False)
        public = inference_sample(sample)
        values = ordered_reads(public, evidence, bank.vectors)
        support[i, indices] = condition(sample) is not None or bool(relations(sample))
        for arm in raw:
            raw[arm][i, indices] = raw_scores(values, arm, learned)
        changed = {
            **public,
            "final_change": SUBJECT_MARKER.sub(
                lambda m: f"Subject {int(m[1]) + 17}", public["final_change"]
            ),
            "subjects": [
                {**s, "subject_id": int(s["subject_id"]) + 17}
                for s in public["subjects"]
            ],
        }
        original_caption = caption_prompt(public["final_change"])
        renamed_caption = caption_prompt(changed["final_change"])
        assert learned[method][FEATURES.index("native_global")] == 0

        def renamed_text(
            texts, original_caption=original_caption, renamed_caption=renamed_caption
        ):
            return bank.vectors(
                [original_caption if t == renamed_caption else t for t in texts]
            )

        changed_values = ordered_reads(changed, evidence, renamed_text)
        shuffled = bank.gather(image_rows, slots.flip(1), union=False).flipped()
        shuffled_values = ordered_reads(public, shuffled, bank.vectors)
        base_value = raw_scores(values, method, learned)
        for control, variant in (
            ("subject_renaming", changed_values),
            ("detection_permutation", shuffled_values),
        ):
            delta = float(
                (raw_scores(variant, method, learned) - base_value).abs().max()
            )
            invariance[control] = max(invariance[control], delta)
        invariance["query_candidate_pairs"] += len(indices)
        review = reviews.get(sample["sample_id"])
        if review and review["target"] in images:
            j = images.index(review["target"])
            target_slots = slots[j].tolist()
            gold = pairs.oracle(sample["sample_id"], review["target"])
            actual = pairs.contrasts(review, target_slots, use_controls=True)
            reference = pairs.oracle(sample["sample_id"], sample["query_image_id"])
            member = output["membership"][i, :2].gt(0)
            correct_source = reference is not None and bool(
                member.sum(1).eq(1).all() and member[torch.arange(2), reference].all()
            )
            verified.append(
                {
                    **actual,
                    **review,
                    "correct_source": correct_source,
                    "correct_target": target_slots == gold,
                    "oracle": pairs.contrasts(review, gold, use_controls=False),
                    "a4_pair_support": all(
                        condition(review[side]) for side in ("positive", "negative")
                    ),
                    "predicate_pair_support": any(
                        relations(review[side]) for side in ("positive", "negative")
                    ),
                }
            )
    if max(invariance["subject_renaming"], invariance["detection_permutation"]) > 2e-5:
        raise ValueError(f"binding equivariance failed: {invariance}")
    delta = (raw["A4"][..., 0] - output["h_bound"]).abs().masked_fill(~baseline_mask, 0)
    if delta.max() > 2e-5:
        raise ValueError(f"A4 H mismatch on archived cohort: {delta.max()}")
    sigma = common_scale(output)
    weight = output["score_config"]["recipe"]["context_weight"]
    candidates = {
        "A4": output,
        "context_off": re_rank(output, torch.zeros_like(output["context_readout"])),
        method: readout_scores(output, raw[method], support, sigma, weight),
        f"{method}_unbound": readout_scores(
            output, raw[method], support, sigma, weight, unbound=True
        ),
        f"{method}_common": readout_scores(
            output, raw[method], baseline_mask, sigma, weight
        ),
        "native_roles": readout_scores(
            output, raw["native_roles"], support, sigma, weight
        ),
    }
    labels = label_sets(data, output, samples)
    metrics = {
        arm: measure(data, samples, ranking, labels)
        for arm, ranking in candidates.items()
    }
    local_reviews = {
        row["sample_id"]: reviews[row["sample_id"]]
        for row in samples
        if row["sample_id"] in reviews
    }
    return (
        metrics,
        {arm: ranks["rankings"] for arm, ranks in candidates.items()},
        {
            "verified": {
                arm: verified_scores(verified, arm, learned, local_reviews)
                for arm in (method, "native_roles", "A4")
            },
            "invariance": dict(invariance),
            "a4_max_abs": float(delta.max()),
            "added_supported_candidates": int((support & ~baseline_mask).sum()),
        },
    )


def run(args, lock, original):
    raw = json.loads(args.held_request.read_text())
    added = load(args.extra_gpu)
    if added["request_sha256"] != sha256_file(args.held_request) or raw[
        "lock_sha256"
    ] != sha256_file(args.lock):
        raise ValueError("held evidence must follow the locked DEV recipe")
    if sha256_file(args.champion) != lock["champion_sha256"]:
        raise ValueError("held checkpoint differs from the DEV lock")
    req, features = blend(original, load(args.gpu), raw, added)
    detector = DetectionCache(args.detections)
    crops = CropCache(args.crops)
    crops.validate_detections(detector)
    bank = FeatureBank(detector, crops, load(args.scene)["scene"], req, features)
    pairs = Pairs(bank, load_rcr_data(args.canonical))
    outcomes, rankings = {}, {}
    for name, (data, output, samples) in source_rows(args, lock).items():
        cohort, seed = name.rsplit("-", 1)
        metrics, ranking, mechanism = score_one(
            bank,
            pairs,
            data,
            output,
            samples,
            raw["reviews"],
            load(args.champion),
            int(seed),
        )
        groups = subsets(samples)
        record = outcomes.setdefault(
            cohort, {"summaries": {}, "metrics": {}, "mechanism": {}}
        )
        record["metrics"][seed] = metrics
        record["mechanism"][seed] = mechanism
        record["summaries"][seed] = {
            arm: {key: summarize(m, ids) for key, ids in groups.items()}
            for arm, m in metrics.items()
        }
        record["groups"], record["album_components"] = groups, album_components(samples)
        rankings[name] = ranking
        print(
            name,
            {arm: values["overall"]["full_map"] for arm, values in metrics.items()},
            flush=True,
        )
    for record in outcomes.values():
        record["paired_vs_A4"] = paired(
            record["metrics"], record.pop("groups"), record.pop("album_components")
        )
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(
        args.output / "report.json",
        {
            "purpose": "previously opened VAL diagnostic only",
            "lock_sha256": sha256_file(args.lock),
            "champion_sha256": sha256_file(args.champion),
            "evidence_sha256": sha256_file(args.extra_gpu),
            "cohorts": outcomes,
        },
    )
    torch.save(rankings, args.output / "rankings.pt")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("request", "run"))
    for key in ("lock", "request", "canonical", "detections", "output"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    for key in (
        "review-work",
        "held-request",
        "crops",
        "scene",
        "gpu",
        "extra-gpu",
        "champion",
    ):
        cli.add_argument(f"--{key}", type=Path)
    cli.add_argument("--baseline", nargs=3, action="append", required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    lock = json.loads(args.lock.read_text())
    original = json.loads(args.request.read_text())
    (request if args.stage == "request" else run)(args, lock, original)


if __name__ == "__main__":
    main()
