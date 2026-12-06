"""Measure grounding and freeze context evidence without altering the base ranker."""

import argparse
from collections import Counter, defaultdict

import torch
from audit_labels import read_canonical
from audit_ladder import (
    Archive,
    Matcher,
    Truth,
    arguments,
    reference_counts,
    summarize_ref,
)
from cohorts import load_cohort
from inputs import read
from selector_model import selectors
from unary import extract, single_slots

from rcr.common.data import inference_sample, split_fingerprint, split_image_ids
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.proposed.ranking import rerank_topm


def membership_from_prediction(result, original):
    if result is None or result["tied"] or min(result["slots"]) < 0:
        return original, False
    membership = torch.zeros_like(original)
    members = torch.tensor(result["slots"])
    assert members.shape == (2,) and members.unique().numel() == 2
    membership[torch.arange(2), members] = 1
    return membership, not torch.equal(membership.gt(0), original.gt(0))


def pair_evidence(similarity, matching, membership):
    slots, at_most_one = single_slots(membership, matching)
    complete = at_most_one & slots.ge(0).all(-1)
    if similarity.shape[-1]:
        values = similarity.gather(2, matching.clamp_min(0).long()[..., None]).squeeze(
            -1
        )
        values = values.masked_fill(matching.lt(0), -1)
        selected = membership.gt(0).any(0)
        confidence = (
            values[:, selected].amin(-1)
            if selected.any()
            else values.new_full((len(values),), -1.0)
        )
    else:
        confidence = similarity.new_full((len(matching),), -1.0)
    return slots.short(), complete, confidence


def assignment_counts(membership, chosen, truth, expected, image_truth, is_positive):
    slots, distinct = single_slots(membership, chosen)
    complete = distinct & slots.ge(0).all(-1)
    if not complete.any() or not image_truth.shape[-1]:
        return int(complete[is_positive].sum()), 0
    target_ids = image_truth.gather(1, slots.clamp_min(0).long())
    good_target = torch.stack(
        [torch.isin(target_ids[:, i], group) for i, group in enumerate(truth)], -1
    )
    good_reference = (
        ((membership.gt(0) & expected)[None] & chosen.ge(0)[:, None]).any(-1).all(-1)
    )
    complete_correct = complete & good_reference & good_target.all(-1)
    complete_correct &= all(len(group) == 1 for group in truth)
    return int(complete[is_positive].sum()), int((complete_correct & is_positive).sum())


def audit_cohort(archive, truth, prediction, family, name, seed, data, samples, split):
    fixed, source = archive.fixed(family, name, seed)
    assert fixed["fingerprint"] == split_fingerprint(data, split)
    assert fixed["gallery_ids"] == split_image_ids(data, split)
    assert fixed["sample_ids"] == [s["sample_id"] for s in samples]
    assert torch.equal(fixed["coarse_topm"], fixed["coarse_rankings"][:, :500])
    assert torch.equal(
        rerank_topm(fixed["coarse_rankings"], fixed["coarse_topm"], fixed["base"]),
        fixed["context_off_rankings"],
    )
    matcher = Matcher(archive, family, seed)
    modes = {"archive": {}}
    modes.update(
        {
            arm.split("/")[0]: values[name]
            for arm, values in prediction.items()
            if arm.endswith(f"/{seed}")
        }
    )
    counts = defaultdict(Counter)
    per_query = {key: {} for key in modes}
    memberships = {key: {} for key in modes}
    for row in samples:
        qid = row["sample_id"]
        public = inference_sample(row)
        parsed = selectors(public)
        if parsed is None or len(parsed) != 2:
            continue
        track = fixed["rows"][qid]
        reference = track["query_index"]
        original = track["membership"]
        if original.shape[-1] == 0:
            continue
        saved_targets = track["targets"].long()
        extra = sorted(
            {archive.det.by_id[image] for image in row["positive_image_ids"]}
            - set(saved_targets.tolist())
        )
        targets = torch.cat((saved_targets, torch.tensor(extra, dtype=torch.long)))
        n = len(saved_targets)
        use_unary, _ = extract(public)
        groups, labels, expected = truth.query(row, reference)
        similar, valid = matcher.similarity(reference, targets)
        known_target = truth.labels[targets, : similar.shape[-1]]
        positive = torch.isin(
            targets,
            torch.tensor(
                [archive.det.by_id[image] for image in row["positive_image_ids"]]
            ),
        )
        # Archived assignments are authoritative inside the frozen pool.
        baseline, _ = matcher.predict(similar, valid, original)
        baseline[:n] = track["assignment"].long()
        selectors_visible = expected.sum(-1).gt(0).all()
        scope = [row["case_type"]]
        if use_unary is not None:
            scope.append(f"{row['case_type']}-unary")
        for key, selected in modes.items():
            result = selected.get(qid)
            if result:
                assert result["image"] == reference
            membership, changed = membership_from_prediction(result, original)
            matching = (
                matcher.predict(similar, valid, membership)[0] if changed else baseline
            )
            slots, complete, confidence = pair_evidence(
                similar[:n], matching[:n], membership
            )
            complete_positive, correct_positive = assignment_counts(
                membership, matching, groups, expected, known_target, positive
            )
            # Both the reference and the matched target must own the right IDs.
            ref_exact = bool(
                torch.equal(membership.gt(0), expected) and selectors_visible
            )
            refs = reference_counts(membership, groups, labels, expected)
            query_report = {
                "exact_reference": int(ref_exact),
                "visible_reference": int(selectors_visible),
                "routed": int(changed),
                "full_positives": int(positive.sum()),
                "complete_full_positives": complete_positive,
                "correct_complete_full_positives": correct_positive,
                "complete_top500": int(complete[:500].sum()),
            }
            for group in scope:
                counts[key, group].update(query_report)
                counts[key, group].update({f"ref/{k}": v for k, v in refs.items()})
            per_query[key][qid] = query_report
            memberships[key][qid] = {
                "targets": saved_targets.int(),
                "target_slots": slots,
                "complete": complete,
                "min_similarity": confidence,
                "membership": membership,
                "selector_confidence": result["confidence"] if result else None,
                "similarity_threshold": matcher.threshold,
            }
    scores = {}
    for key in modes:
        scores[key] = {}
        for (arm, scope), row in counts.items():
            if arm != key:
                continue
            scores[key][scope] = {
                **{k: v for k, v in row.items() if not k.startswith("ref/")},
                "reference": summarize_ref(
                    Counter({k[4:]: v for k, v in row.items() if k.startswith("ref/")})
                ),
            }
    return (
        scores,
        per_query,
        memberships,
        {
            "cohort": name,
            "seed": seed,
            "family": family,
            "fingerprint": fixed["fingerprint"],
            "frozen_candidates_sha256": source["frozen_candidates_sha256"],
            "baseline_lock_sha256": archive.hashes[f"{family}_lock"],
            "detection_cache_id": archive.det.cache_id,
        },
    )


def main():
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("--predictions", required=True)
    cli.add_argument("--cohorts", nargs="+", default=["train", "dev"])
    cli.add_argument("--families", nargs="+", default=["D", "FAFA"])
    cli.add_argument("--arms", nargs="+", default=["native", "calibrated", "residual"])
    cli.add_argument("--seeds", nargs="+", type=int, default=[0, 21])
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    archive = Archive(args)
    truth = Truth(archive.det, read_canonical(args.root / "dataset/data/final"))
    predictions = read(args.output / args.predictions)
    prediction = {
        key: values
        for key, values in predictions["arms"].items()
        if key.split("/")[0] in args.arms
    }
    assert (
        predictions["provenance"]["crop_index_sha256"] == archive.d["crop_index_sha256"]
    )
    for name in args.cohorts:
        data, samples, split = load_cohort(archive.pilot, archive.extra, name)
        assert predictions["provenance"]["fingerprints"][name] == split_fingerprint(
            data, split
        )
        for family in args.families:
            for seed in args.seeds:
                scores, queries, rows, provenance = audit_cohort(
                    archive, truth, prediction, family, name, seed, data, samples, split
                )
                provenance["selector_prediction_sha256"] = sha256_file(
                    args.output / args.predictions
                )
                prefix = args.output / f"grounding-{family}-{name}-{seed}"
                save_torch(
                    {"provenance": provenance, "arms": rows}, prefix.with_suffix(".pt")
                )
                write_json(
                    prefix.with_suffix(".json"),
                    {
                        "provenance": provenance,
                        "scores": scores,
                        "per_query": queries,
                    },
                )
                print(
                    prefix.name,
                    {
                        arm: {
                            case: report["correct_complete_full_positives"]
                            for case, report in groups.items()
                        }
                        for arm, groups in scores.items()
                    },
                    flush=True,
                )


if __name__ == "__main__":
    main()
