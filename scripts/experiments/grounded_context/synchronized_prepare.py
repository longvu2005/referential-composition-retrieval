"""Rebuild shared grounding, matching, confidence and context evidence for A0–A5."""

import argparse
from itertools import product
from pathlib import Path

import torch
from audit_ladder import Archive, Matcher, arguments
from cohorts import load_cohort
from evaluate_grounding import pair_evidence
from inputs import load, read
from reasoner import LearnedReasoner, PairVisuals, features, fixed_scores
from trust_context import features as trust_features

from rcr.common.data import inference_samples, split_fingerprint, split_image_ids
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.proposed.ranking import rerank_topm


def identity_component(similarity, assignment, membership):
    role = membership / membership.sum(-1, keepdim=True).clamp_min(1e-6)
    if similarity.shape[-1]:
        values = similarity.gather(
            2, assignment.clamp_min(0).long()[..., None]
        ).squeeze(-1)
    else:
        values = torch.zeros_like(assignment, dtype=similarity.dtype)
    average = (values.masked_fill(assignment.lt(0), 0) * role.mean(0)).sum(1)
    return (average - average.mean()) / average.std(unbiased=False).clamp_min(1e-6)


def gate(archive, evidence, matcher, public, model, minimum_scale):
    complete = evidence["complete"]
    difference = evidence["min_similarity"] - matcher.threshold
    confidence = (difference / minimum_scale).clamp(0, 1).masked_fill(~complete, 0.0)
    identity = trust_features(archive, evidence, matcher, public)
    if identity is not None:
        active, values, _ = identity
        norm = (values - values.new_tensor(model["center"])) / values.new_tensor(
            model["scale"]
        )
        confidence[active] = (
            norm @ values.new_tensor(model["coef"]) + model["bias"]
        ).sigmoid()
    return confidence


def score_context(visuals, targets, slots, language, claim, trained):
    view = visuals.gather(targets, slots)
    ordered = features(language, claim, view)
    swapped = features(language, claim, view.flipped())
    h = fixed_scores(ordered, "hybrid")
    other = fixed_scores(swapped, "hybrid")
    return h, (h + other) * 0.5, trained(ordered) - h


def archive_checks(archive, data, rows, split, fixed):
    assert fixed["fingerprint"] == split_fingerprint(data, split)
    assert fixed["sample_ids"] == [row["sample_id"] for row in rows]
    assert fixed["gallery_ids"] == split_image_ids(data, split)
    assert torch.equal(fixed["coarse_topm"], fixed["coarse_rankings"][:, :500])
    expected = rerank_topm(
        fixed["coarse_rankings"], fixed["coarse_topm"], fixed["base"]
    )
    assert torch.equal(expected, fixed["context_off_rankings"])
    return torch.tensor([archive.det.by_id[image] for image in fixed["gallery_ids"]])


@torch.inference_mode()
def capture(archive, matcher, prior, config, name, family, seed, data, samples, split):
    fixed, meta = archive.fixed(family, name, seed)
    gallery = archive_checks(archive, data, samples, split, fixed)
    path = prior / f"grounding-{family}-{name}-{seed}.pt"
    grounding = load(path)
    assert (
        grounding["provenance"]["frozen_candidates_sha256"]
        == meta["frozen_candidates_sha256"]
    )
    labels = grounding["arms"]["residual"]
    bundle, bank, visuals, trained, trust_model, margin = config
    assert bundle["fingerprints"][name] == fixed["fingerprint"]
    width = fixed["coarse_topm"].shape[1]
    shape = fixed["base"].shape
    claims = bundle["cohorts"][name]
    public = inference_samples(samples)
    support = torch.zeros(shape, dtype=torch.bool)
    confidence = torch.zeros_like(fixed["base"])
    h = {
        mode: torch.zeros_like(fixed["base"])
        for mode in ("ordered", "unordered", "residual")
    }
    rows, routed, old, new = {}, [], {}, {}
    d_delta = torch.zeros_like(fixed["base"])
    d_replay_drift = 0.0
    for i, sample in enumerate(public):
        qid = sample["sample_id"]
        if qid not in labels:
            continue
        original, remembered = fixed["rows"][qid], labels[qid]
        reference = original["query_index"]
        targets = original["targets"][:width].long()
        assert reference == archive.det.by_id[sample["query_image_id"]]
        assert torch.equal(targets, gallery[fixed["coarse_topm"][i]])
        membership = remembered["membership"]
        before = original["membership"]
        changed = not torch.equal(membership.gt(0), before.gt(0))
        sim, valid = matcher.similarity(reference, targets)
        original_assignment = original["assignment"][:width].long()
        original_coverage = original["coverage"][:width]
        if changed:
            assignment, coverage = matcher.predict(sim, valid, membership)
        else:
            membership, assignment, coverage = (
                before,
                original_assignment,
                original_coverage,
            )
        slots, complete, minimum = pair_evidence(sim, assignment, membership)
        assert torch.equal(slots, remembered["target_slots"][:width]), (
            family,
            name,
            seed,
            qid,
        )
        assert torch.equal(complete, remembered["complete"][:width])
        torch.testing.assert_close(
            minimum, remembered["min_similarity"][:width], rtol=1e-5, atol=1e-6
        )
        current = {
            "membership": membership,
            "assignment": assignment.short(),
            "coverage": coverage,
            "targets": targets.int(),
            "query_index": reference,
        }
        rows[qid] = current
        if complete.any():
            confidence[i] = gate(
                archive,
                {
                    **current,
                    "complete": complete,
                    "target_slots": slots,
                    "min_similarity": minimum,
                    "selector_confidence": remembered["selector_confidence"],
                },
                matcher,
                sample,
                trust_model,
                margin,
            )
            if qid in claims:
                support[i] = complete
                outputs = score_context(
                    visuals,
                    targets[complete],
                    slots[complete].long(),
                    bank["text"],
                    claims[qid]["positive"],
                    trained,
                )
                for arm, score in zip(h.values(), outputs, strict=True):
                    arm[i, complete] = score
        if changed:
            routed.append(i)
            if family == "D":
                new_id = identity_component(sim, assignment, membership)
                old_id = identity_component(sim, original_assignment, before)
                archived = fixed["components"][i, :, 3]
                d_replay_drift = max(
                    d_replay_drift, float((old_id - archived).abs().max())
                )
                weights = fixed["provenance"]["recipe"]["weights"]
                d_delta[i] = weights[2] * (coverage - original_coverage) + weights[
                    3
                ] * (new_id - archived)
            else:
                new[qid] = current
                old[qid] = {
                    **current,
                    "membership": before,
                    "assignment": original_assignment.short(),
                    "coverage": original_coverage,
                }
    indices = torch.tensor(routed, dtype=torch.long)
    source = {
        "fingerprint": fixed["fingerprint"],
        "frozen_sha256": meta["frozen_candidates_sha256"],
        "grounding_sha256": sha256_file(path),
        "scene_cache_id": fixed["provenance"]["scene_cache_id"],
        "detection_cache_id": archive.det.cache_id,
    }
    diagnostics = {
        "review": read(path.with_suffix(".json"))["scores"],
        "routed_queries": len(routed),
        "context_candidates": int(support.sum()),
        "confidence_candidates": int(confidence.gt(0).sum()),
        "archived_d_identity_replay_max_abs": d_replay_drift,
    }
    record = {
        "source": source,
        "routed": indices,
        "support": support,
        "confidence": confidence,
        "h": h,
        "rows": rows,
        "d_delta": d_delta,
        "diagnostics": diagnostics,
    }
    request = {
        "cohort": name,
        "seed": seed,
        "sample_ids": fixed["sample_ids"],
        "gallery_ids": fixed["gallery_ids"],
        "samples": [public[i] for i in routed],
        "coarse_topm": fixed["coarse_topm"][indices],
        "changed_indices": indices,
        "old": old,
        "new": new,
        "scene_cache_id": source["scene_cache_id"],
        "input_frozen_sha256": source["frozen_sha256"],
    }
    return record, request


def main():
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--cohorts", nargs="+", required=True)
    cli.add_argument("--batch", required=True)
    args = cli.parse_args()
    configure_determinism()
    torch.set_num_threads(3)
    protocol = read(args.output / "protocol.json")
    if set(args.cohorts) - {"train", "dev"}:
        assert (args.output / "selection-lock.json").is_file()
    prior = args.prior or args.root / "runs/rcr-grounded-context-20261206"
    archive = Archive(args)
    old_lock = read(prior / "round1/selection-lock.json")
    trust = read(prior / "round3/selection-lock.json")
    checkpoint = load(prior / "reasoner-models.pt")
    assert old_lock["models_sha256"] == sha256_file(prior / "reasoner-models.pt")
    assert old_lock["source_locks"] == archive.hashes
    banks, cohort_data = {}, {}
    for name in args.cohorts:
        suffix = "-held" if name in ("confirm", "extra") else ""
        input_path = prior / f"context{suffix}-inputs.json"
        bank_path = prior / f"context{suffix}-features.pt"
        req, bank = read(input_path), load(bank_path)
        assert bank["provenance"]["input_sha256"] == sha256_file(input_path)
        assert bank["provenance"]["crop_index_sha256"] == archive.d["crop_index_sha256"]
        assert (
            bank["provenance"]["scene_index_sha256"]
            == checkpoint["provenance"]["scene_index_sha256"]
        )
        bank["artifact_sha256"] = sha256_file(bank_path)
        banks[name] = req, bank
        cohort_data[name] = load_cohort(archive.pilot, archive.extra, name)
    first = next(iter(banks.values()))[1]
    visuals = PairVisuals(archive, first["scene"])
    request, summaries = {}, {}
    for family, seed in product(protocol["families"], protocol["seeds"]):
        matcher = Matcher(archive, family, seed)
        trained = LearnedReasoner().eval()
        trained.load_state_dict(checkpoint["models"][f"learned_pure/{seed}"])
        key = f"{family}/{seed}"
        scale = old_lock["calibration"][key]["identity_margin"]
        for cohort in args.cohorts:
            req, bank = banks[cohort]
            assert torch.equal(first["scene"], bank["scene"])
            config = req, bank, visuals, trained, trust["models"][key], scale
            tag = f"{family}-{cohort}-{seed}"
            capsule, req_gpu = capture(
                archive,
                matcher,
                prior,
                config,
                cohort,
                family,
                seed,
                *cohort_data[cohort],
            )
            capsule["source"]["context_features_sha256"] = bank["artifact_sha256"]
            capsule["source"]["reasoner_sha256"] = old_lock["models_sha256"]
            capsule["source"]["confidence_fit_sha256"] = sha256_file(
                prior / "round3/selection-lock.json"
            )
            save_torch(capsule, args.output / f"capture-{tag}.pt")
            if family == "FAFA":
                request[tag] = req_gpu
                peer = load(args.output / f"capture-D-{cohort}-{seed}.pt")["rows"]
                assert peer.keys() == capsule["rows"].keys()
                for qid, value in capsule["rows"].items():
                    assert torch.equal(
                        value["membership"].gt(0), peer[qid]["membership"].gt(0)
                    )
            summaries[tag] = capsule["diagnostics"]
            print(
                tag,
                {k: v for k, v in summaries[tag].items() if k != "review"},
                flush=True,
            )
    lock = {
        "fafa_lock": archive.hashes["FAFA_lock"],
        "assigned_script": sha256_file(archive.siglip / "assigned_fda.py"),
        "rerank_script": sha256_file(archive.siglip / "rerank.py"),
        "checkpoints": {
            seed: sha256_file(archive.checkpoint(seed)) for seed in protocol["seeds"]
        },
        "detection_cache_id": archive.det.cache_id,
    }
    save_torch(
        {"locks": lock, "cases": request}, args.output / f"fafa-input-{args.batch}.pt"
    )
    write_json(args.output / f"capture-{args.batch}.json", summaries)


if __name__ == "__main__":
    main()
