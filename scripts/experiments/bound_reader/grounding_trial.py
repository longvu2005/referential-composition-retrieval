"""Screen a public-only singular-selector grounding rule inside the frozen D pool."""

import argparse
from collections import Counter

import numpy as np
import torch
from audit_ladder import (
    Archive,
    Matcher,
    Truth,
    arguments,
    audit_pairs,
    reference_counts,
    summarize_ref,
)
from cohorts import load_cohort
from inputs import import_pilot, load, read
from ladder_ranking import WEIGHTS, estimate, evidence, ranking_values
from ladder_scores import NativeScores
from prepare_unary import SEEDS, album_components
from summarize_unary import Components
from train_eval import final_scores
from unary import extract

from rcr.common.data import inference_sample
from rcr.common.io import sha256_file, write_json
from rcr.common.torch_io import save_torch
from rcr.proposed.matching import ownership_log_probs


def singular_membership(public, logits, valid, baseline):
    """Prefer a unique pair of existing crops when both public selectors support it."""
    parsed, _ = extract(public)
    if (
        parsed is None
        or len(parsed.captions) != 2
        or valid.sum() < 2
        or baseline.gt(0).sum(1).eq(1).all()
    ):
        return baseline, "outside_rule"
    permitted = valid[None] & logits.gt(0)
    pairs = permitted[0, :, None] & permitted[1, None, :]
    pairs.fill_diagonal_(False)
    if not pairs.any():
        return baseline, "no_pair_above_background"
    utility = (logits[0, :, None] + logits[1, None]).masked_fill(~pairs, -torch.inf)
    best = (utility == utility.max()).nonzero()
    if len(best) != 1:
        return baseline, "tie"
    weights = ownership_log_probs(logits[None], person_mask=valid[None])[0, 1:].exp()
    choice = best[0]
    slots = torch.arange(2)
    result = torch.zeros_like(baseline)
    result[slots, choice] = weights[slots, choice]
    return result, "changed"


def trial(archive, output, truth, native, name, seed, data, samples, logits, predict):
    fixed, _ = archive.fixed("D", name, seed)
    pilot, _ = import_pilot(archive)
    assert (
        list(logits["rows"]) == fixed["sample_ids"]
        and logits["fingerprint"] == fixed["fingerprint"]
    )
    prior = evidence(output, "D", name, seed)
    flags = Counter()
    gold_members, predicted_members = Counter(), Counter()
    base, coverage, h, use = (
        fixed["base"].clone(),
        prior["coverage"].clone(),
        prior["H"][0].clone(),
        prior["use"][0].clone(),
    )
    positives, assignments = {}, {}
    meta = read(archive.bound / "p0-inputs.json")[name]["rows"]
    bind = []
    for i, sample in enumerate(samples):
        qid = sample["sample_id"]
        row = fixed["rows"][qid]
        ground = logits["rows"][qid]
        reference = row["query_index"]
        assert ground["index"] == reference
        torch.testing.assert_close(
            ground["membership"], row["membership"], atol=1e-6, rtol=0.0
        )
        assert torch.equal(ground["membership"].gt(0), row["membership"].gt(0))
        public = inference_sample(sample)
        parsed, _ = extract(public)
        membership, route = singular_membership(
            public, ground["logits"], ground["valid"], row["membership"]
        )
        flags[route] += 1
        if parsed is None or len(parsed.captions) != 2:
            continue
        groups, labels, gt = truth.query(sample, reference)
        gold_members.update(reference_counts(row["membership"], groups, labels, gt))
        predicted_members.update(reference_counts(membership, groups, labels, gt))
        saved, n = row["targets"].long(), len(row["targets"])
        extra = sorted(
            {archive.det.by_id[im] for im in sample["positive_image_ids"]}
            - set(saved.tolist())
        )
        all_images = torch.cat([saved, torch.tensor(extra, dtype=torch.long)])
        sim, valid = predict.similarity(reference, all_images)
        a, orig_cov = predict.predict(sim, valid, row["membership"])
        a[:n], orig_cov[:n] = row["assignment"].long(), row["coverage"]
        if route == "changed":
            assigned, new_cov = predict.predict(sim, valid, membership)
        else:
            assigned, new_cov = a, orig_cov
        target = truth.labels[all_images, : sim.shape[-1]]
        no_duplicate_flags = torch.zeros_like(new_cov, dtype=torch.bool)
        original = audit_pairs(
            row["membership"],
            a,
            groups,
            labels,
            target,
            gt,
            no_duplicate_flags,
            parsed,
            orig_cov.gt(0),
        )
        revised = audit_pairs(
            membership,
            assigned,
            groups,
            labels,
            target,
            gt,
            no_duplicate_flags,
            parsed,
            new_cov.gt(0),
        )
        positions = {
            archive.det.image_ids[j]: k for k, j in enumerate(all_images.tolist())
        }
        for image in sample["positive_image_ids"]:
            j = positions[image]
            positives[f"{qid}|{image}"] = {
                "case": sample["case_type"],
                "route": route,
                "original_complete": bool(original["complete"][j]),
                "original_correct": bool(original["correct_complete"][j]),
                "revised_complete": bool(revised["complete"][j]),
                "revised_correct": bool(revised["correct_complete"][j]),
                "revised_slots": revised["slots"][j].tolist(),
            }
        if meta[qid]["primary"]:
            entry = meta[qid]["paired"]
            j = positions[entry["target"]]
            wrong, _ = extract(entry["negative"])
            image = all_images[j : j + 1]

            margins = []
            for status in (original, revised):
                margin = None
                if status["use"][j]:
                    places = status["slots"][j : j + 1]
                    margin = float(
                        native.score(parsed, image, places)[0, 0]
                        - native.score(wrong, image, places)[0, 0]
                    )
                margins.append(margin)

            bind.append(
                {
                    "sample_id": qid,
                    "route": route,
                    "original_margin": margins[0],
                    "revised_margin": margins[1],
                    "original_complete": bool(original["complete"][j]),
                    "revised_complete": bool(revised["complete"][j]),
                }
            )
        if route != "changed":
            continue
        k = fixed["coarse_topm"].shape[1]
        idx = assigned.clamp_min(0)
        values = (
            sim.gather(2, idx[..., None]).squeeze(-1).masked_fill(assigned.lt(0), 0.0)
        )
        weight = (membership / membership.sum(1, keepdim=True).clamp_min(1e-6)).sum(
            0
        ) / len(membership)
        similarity = (values * weight).sum(1)[:k]
        components = fixed["components"][i].clone()
        components[:, 2] = new_cov[:k]
        components[:, 3] = pilot.zscore(similarity[None])[0]
        base[i] = pilot.scores(components, fixed["provenance"]["recipe"]["weights"])
        coverage[i] = new_cov[:k]
        observed = revised["use"][:k]
        use[i] = observed
        h[:, i] = 0.0
        if observed.any():
            h[:, i, observed] = native.score(
                parsed, saved[:k][observed], revised["slots"][:k][observed]
            )
        assignments[qid] = {
            "membership": membership,
            "assignment": assigned[:k].short(),
            "coverage": new_cov[:k],
            "original_coarse_top500": fixed["coarse_topm"][i],
            "targets": all_images[:k].int(),
        }
    results = {
        "route_counts": dict(flags),
        "original_reference": summarize_ref(gold_members),
        "revised_reference": summarize_ref(predicted_members),
        "dual_full_positives": positives,
        "binding": bind,
    }
    write_json(output / f"grounding-trial-{name}-{seed}.json", results)
    print("Grounding trial", name, seed, dict(flags), flush=True)
    return fixed, h, use, base, coverage, assignments, results


def trial_scenarios(archive, revised, h, support):
    archive_base, archive_cov, archive_fit = archive
    base, coverage, new_fit = revised
    replaced = base.ne(archive_base)
    evidence_only = support & archive_cov.gt(0)
    consistent = support & coverage.gt(0)
    yield "N0", archive_base, torch.zeros_like(support)
    yield "revised/N0", base, replaced
    for weight in WEIGHTS:
        values = final_scores(archive_base, archive_cov, h[0], archive_fit, weight)
        yield (
            f"evidence_only/{weight:g}/N3",
            torch.where(evidence_only, values, archive_base),
            evidence_only,
        )
        for i, arm in enumerate(("N3", "N4")):
            values = final_scores(base, coverage, h[i], new_fit, weight)
            yield (
                f"revised/{weight:g}/{arm}",
                torch.where(consistent, values, base),
                consistent | replaced,
            )


def main():
    args = arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    torch.set_num_threads(3)
    arch = Archive(args)
    output = args.output
    lock = output / "grounding-trial-lock.json"
    assert lock.is_file()
    captured_path = output / "grounding-logits.pt"
    captured = load(captured_path)
    assert (
        captured["detection_cache_id"] == arch.det.cache_id
        and captured["scene_cache_id"] == arch.d["scene_cache_id"]
    )
    check = {seed: sha256_file(arch.checkpoint(seed)) for seed in SEEDS}
    assert captured["checkpoints"] == check
    native = NativeScores(arch)
    train, tr, _ = load_cohort(arch.pilot, arch.extra, "train")
    dev, dv, split = load_cohort(arch.pilot, arch.extra, "dev")
    truth = Truth(arch.det, train)
    case = np.asarray([r["case_type"] for r in dv])
    clusters = album_components(tr + dv)
    bootstrap = Components([clusters[r["query_image_id"].split("_", 1)[0]] for r in dv])
    by_seed, all_per_query = {}, {}
    for seed in SEEDS:
        matcher = Matcher(arch, "D", seed)
        _, h, use, _, cov, _, _ = trial(
            arch,
            output,
            truth,
            native,
            "train",
            seed,
            train,
            tr,
            captured["cohorts"][f"train/{seed}"],
            matcher,
        )
        values = h[0][use & cov.gt(0)].double()
        new_fit = {
            "center": float(values.mean()),
            "scale": float(values.std(unbiased=False).clamp_min(0.05)),
            "train_count": len(values),
        }
        archive_fit = read(arch.bound / "p1-dev-selection.json")["calibration"][
            str(seed)
        ]["N3"]
        fixed, h, use, base, cov, changed, result = trial(
            arch,
            output,
            truth,
            native,
            "dev",
            seed,
            dev,
            dv,
            captured["cohorts"][f"dev/{seed}"],
            matcher,
        )
        archive_cov = torch.stack(
            [fixed["rows"][q]["coverage"][:500] for q in fixed["sample_ids"]]
        )
        use_consistent = use & cov.gt(0)
        scenarios = trial_scenarios(
            (fixed["base"], archive_cov, archive_fit), (base, cov, new_fit), h, use
        )
        score_path = output / "rankings" / f"grounding-trial-dev-{seed}.pt"
        score_path.parent.mkdir(exist_ok=True)
        metrics, per_query, _ = ranking_values(
            fixed,
            {"coverage": archive_cov},
            scenarios,
            dev,
            dv,
            split,
            score_path,
            None,
        )
        save_torch(
            {
                "input_checkpoint": check[seed],
                "lock_sha256": sha256_file(lock),
                "coverage_revised": cov,
                "support_revised": use_consistent,
                "changed": changed,
            },
            output / f"grounding-trial-candidates-{seed}.pt",
        )
        for scenario, measures in per_query.items():
            all_per_query.setdefault(scenario, {})[seed] = measures
        positives = [
            r for r in result["dual_full_positives"].values() if r["case"] == "DUAL"
        ]
        by_seed[seed] = {
            "train_calibration": new_fit,
            "train_frozen_calibration": archive_fit,
            "metrics": metrics,
            "dual_unary_full": {
                "pairs": len(positives),
                **{
                    k: sum(r[k] for r in positives)
                    for k in (
                        "original_complete",
                        "original_correct",
                        "revised_complete",
                        "revised_correct",
                    )
                },
            },
        }
    effects = {
        "revised_N0_vs_D_N0": estimate(
            bootstrap, case, all_per_query["revised/N0"], all_per_query["N0"]
        )
    }
    for w in WEIGHTS:
        for a, b in (
            (f"evidence_only/{w:g}/N3", "N0"),
            (f"revised/{w:g}/N3", "revised/N0"),
            (f"revised/{w:g}/N3", f"revised/{w:g}/N4"),
        ):
            effects[f"{a}_minus_{b}"] = estimate(
                bootstrap, case, all_per_query[a], all_per_query[b]
            )
    supported = all(
        r["dual_unary_full"]["revised_correct"]
        > r["dual_unary_full"]["original_correct"]
        for r in by_seed.values()
    )
    id_guard = all(
        r["metrics"]["revised/N0"]["overall"]["id_r1"]
        - r["metrics"]["N0"]["overall"]["id_r1"]
        >= -0.01
        for r in by_seed.values()
    )
    quality = effects["revised_N0_vs_D_N0"]["checkpoint_score"]["mean"] >= 0.0
    write_json(
        output / "grounding-trial.json",
        {
            "train_dev_only": True,
            "locked_screen_sha256": sha256_file(lock),
            "logits_sha256": sha256_file(captured_path),
            "by_seed": by_seed,
            "effects": effects,
            "gates": {
                "support_improved_both_seeds": supported,
                "id_r1_guard": id_guard,
                "checkpoint_score_guard": quality,
            },
            "eligible_to_continue": supported and id_guard and quality,
        },
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
