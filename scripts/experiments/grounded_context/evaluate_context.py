"""Screen and replay context residuals on the unchanged archived candidate pools."""

import argparse
from collections import Counter
from itertools import product
from statistics import fmean, median

import numpy as np
import torch
from audit_labels import read_canonical
from audit_ladder import Archive, Truth, arguments
from cohorts import load_cohort
from inputs import load, read
from ladder_ranking import estimate
from prepare_unary import album, album_components
from reasoner import LearnedReasoner, PairVisuals, features, fixed_scores
from summarize_unary import Components, quality

from rcr.common.data import split_fingerprint
from rcr.common.io import sha256_file, write_json
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import (
    TopMSelectionEvaluator,
    evaluate_retrieval_output,
    selection_metrics,
)
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.sampling import identity_candidate_pools

SEEDS = (0, 21)


def score_functions(config, frozen, seed):
    scorers = {
        arm: lambda value, name=arm: fixed_scores(value, name)
        for arm in config["fixed_arms"]
    }
    for arm in config["learned_arms"]:
        model = LearnedReasoner().eval()
        model.load_state_dict(frozen["models"][f"{arm}/{seed}"])
        scorers[arm] = model
    return scorers


def identity_margin(truth, row, evidence, covered):
    ref = truth.det.by_id[row["query_image_id"]]
    groups, _, expected = truth.query(row, ref)
    ownership = evidence["membership"].gt(0)
    if (ownership & expected).any(1).sum() != 2 or any(
        len(group) != 1 for group in groups
    ):
        return []
    targets, slots = (
        evidence["targets"][:500][covered].long(),
        evidence["target_slots"][:500][covered].long(),
    )
    labels = truth.labels[targets[:, None], slots]
    required = torch.cat(groups)
    correct = labels.eq(required).all(1)
    values = evidence["min_similarity"][:500][covered][correct]
    return (values - evidence["similarity_threshold"]).tolist()


def verify_pair(claim, positive, negative, visuals, language, scorers, has_support):
    if not has_support:
        return {scorer: (0.0, 0.0, 0.0) for scorer in scorers}
    forward = features(language, positive, visuals)
    reverse = features(language, negative, visuals)
    flipped = visuals.flipped()
    forward_alt = features(language, positive, flipped)
    reverse_alt = features(language, negative, flipped)
    null = features(language, positive, visuals.blank())
    null_alternative = features(language, negative, visuals.blank())
    assert torch.count_nonzero(null) == torch.count_nonzero(null_alternative) == 0
    result = {}
    for arm, score in scorers.items():
        bound = score(forward) - score(reverse)
        swapped = score(forward_alt) - score(reverse_alt)
        invariant = ((bound + swapped) * 0.5).item()
        if claim["kind"] == "pure":
            # Count true syntax invariance, including parser losses, as measured.
            assert abs(invariant) < 2e-5, (arm, invariant)
        result[arm] = (bound.item(), invariant, swapped.item())
    return result


@torch.no_grad()
def capture(
    archive, args, req, bank, visuals, config, frozen, name, family, seed, truth=None
):
    fixed, source = archive.fixed(family, name, seed)
    data, rows, split = load_cohort(archive.pilot, archive.extra, name)
    assert (
        fixed["fingerprint"]
        == req["fingerprints"][name]
        == split_fingerprint(data, split)
    )
    ground_path = args.output / f"grounding-{family}-{name}-{seed}.pt"
    ground = load(ground_path)
    assert (
        ground["provenance"]["frozen_candidates_sha256"]
        == source["frozen_candidates_sha256"]
    )
    key = "archive", config["grounding_arm"]
    shape = fixed["base"].shape
    scorers = score_functions(config, frozen, seed)
    matrices = {
        gate: {
            "use": torch.zeros(shape, dtype=torch.bool),
            "gap": torch.zeros(shape),
            "literal": torch.zeros(len(rows), dtype=torch.bool),
            "h": {arm: torch.zeros(shape) for arm in scorers},
            "unbound": {arm: torch.zeros(shape) for arm in scorers},
            "pair": {},
            "correct_similarity_gaps": [],
        }
        for gate in key
    }
    expected = req["cohorts"][name]
    language = bank["text"]
    for i, row in enumerate(rows):
        qid = row["sample_id"]
        if qid not in expected:
            continue
        query = expected[qid]
        claim = query["positive"]
        literal_cue = any(edge["kind"] == "horizontal" for edge in claim["edges"])
        literal_cue |= any(spatial[0] != 0 for spatial in claim["spatial"])
        for gate in key:
            output = matrices[gate]
            record = ground["arms"][gate].get(qid)
            output["literal"][i] = literal_cue
            paired = query.get("paired")
            if record is None:
                continue
            assert torch.equal(record["targets"], fixed["rows"][qid]["targets"].int())
            use, slots, targets = (
                record["complete"][:500],
                record["target_slots"][:500],
                record["targets"][:500].long(),
            )
            if truth is not None and gate != "archive":
                output["correct_similarity_gaps"].extend(
                    identity_margin(truth, row, record, use)
                )
            if use.any():
                vision = visuals.gather(targets[use], slots[use])
                bound = features(language, claim, vision)
                reversed_values = features(language, claim, vision.flipped())
                output["use"][i] = use
                output["gap"][i, use] = (
                    record["min_similarity"][:500][use] - record["similarity_threshold"]
                ).clamp_min(0)
                for arm, score in scorers.items():
                    values = score(bound)
                    other = score(reversed_values)
                    output["h"][arm][i, use] = values
                    output["unbound"][arm][i, use] = 0.5 * (values + other)
            if paired:
                matches = record["targets"].eq(paired["image"]).nonzero().flatten()
                has_support = len(matches) == 1 and bool(record["complete"][matches][0])
                vision = (
                    visuals.gather(
                        record["targets"][matches].long(),
                        record["target_slots"][matches],
                    )
                    if has_support
                    else None
                )
                output["pair"][qid] = {
                    "kind": paired["kind"],
                    "case": row["case_type"],
                    "has_support": has_support,
                    "margins": verify_pair(
                        paired,
                        claim,
                        paired["negative"],
                        vision,
                        language,
                        scorers,
                        has_support,
                    ),
                }
    return matrices, data, rows, split, fixed


def calibrate(bank):
    fit = {}
    for key, matrices in bank.items():
        fit[key] = {"scale": {}}
        use = matrices["use"]
        fit[key]["covered_train_candidates"] = int(use.sum())
        for arm, h in matrices["h"].items():
            spreads = []
            for vals, valid in zip(h, use, strict=True):
                if valid.sum() > 3:
                    q = torch.quantile(vals[valid], torch.tensor([0.25, 0.75]))
                    spreads.append((q[1] - q[0]).item())
            fit[key]["scale"][arm] = max(0.20, median(spreads)) if spreads else 0.20
    active = [v for v in bank if v != "archive"][0]
    gaps = bank[active]["correct_similarity_gaps"]
    fit["identity_margin"] = max(0.02, median(gaps))
    fit["identity_margin_num_pairs"] = len(gaps)
    return fit


def eligible(matrices, arm):
    use = matrices["use"]
    return use & matrices["literal"][:, None] if arm == "spatial" else use


def centered(h, use, arm):
    if arm == "spatial":
        return h
    centers = h.masked_fill(~use, float("nan")).nanmedian(1).values.nan_to_num(0)
    return h - centers[:, None]


def delta(table, fit, base, recipe, *, field="h", mode=None):
    arm = recipe["arm"]
    key = "archive" if mode == "old_grounding" else recipe["grounding"]
    matrices = table[key]
    use = eligible(matrices, arm)
    if recipe["window"] < base.shape[1]:
        order = base.argsort(dim=1, descending=True, stable=True)
        keep = torch.zeros_like(use).scatter(1, order[:, : recipe["window"]], True)
        use = use & keep
    gate = (
        (matrices["gap"] / fit["identity_margin"]).clamp(0, 1)
        if recipe["gate"] == "identity"
        else 1.0
    )
    score = matrices[field][arm]
    score = centered(score, eligible(matrices, arm), arm)
    residual = (
        (score / fit[recipe["grounding"]]["scale"][arm]).tanh()
        if mode != "gate_only"
        else torch.ones_like(score)
    )
    return (recipe["weight"] * residual * gate).masked_fill(~use, 0.0), use


def trial_grid(config, weights):
    for arm, weight, window, gate in product(
        config["fixed_arms"] + config["learned_arms"],
        weights[1:],
        config["rerank_windows"],
        config["gate_modes"],
    ):
        yield {
            "arm": arm,
            "weight": weight,
            "window": window,
            "gate": gate,
            "grounding": config["grounding_arm"],
        }


def replay_base(fixed, data, rows, split):
    ranked = rerank_topm(fixed["coarse_rankings"], fixed["coarse_topm"], fixed["base"])
    assert torch.equal(ranked, fixed["context_off_rankings"])
    return evaluate_retrieval_output(
        data, rows, {**fixed, "rankings": ranked}, split=split
    )


def screen(table, fit, fixed, data, rows, split, recipes):
    baseline = replay_base(fixed, data, rows, split)
    by_image = {image: i for i, image in enumerate(fixed["gallery_ids"])}
    ids = {
        key: {by_image[image] for image in values}
        for key, values in identity_candidate_pools(
            data, rows, fixed["gallery_ids"]
        ).items()
    }
    identity = torch.tensor(
        [
            [int(index) in ids[row["sample_id"]] for index in top]
            for row, top in zip(rows, fixed["coarse_topm"].tolist(), strict=True)
        ]
    )
    select = TopMSelectionEvaluator(rows, fixed)
    result = []
    for recipe in recipes:
        addition, use = delta(table, fit, fixed["base"], recipe)
        reranked = (fixed["base"] + addition).argsort(
            dim=1, descending=True, stable=True
        )
        details = select.evaluate(reranked)
        summary = selection_metrics(details)
        id_r1 = identity.gather(1, reranked[:, :1]).double().mean().item()
        result.append(
            {
                **summary,
                "id_r1": id_r1,
                "delta_full_map": summary["full_map"] - baseline["overall"]["full_map"],
                "delta_id_r1": id_r1 - baseline["overall"]["id_r1"],
                "case_full_map": {
                    k: v["full_map"] for k, v in details["by_case"].items()
                },
                "updated_pairs": int(use.sum()),
                "updated_queries": int(use.any(1).sum()),
            }
        )
    return result


def choose(recipes, results):
    summarized = []
    for i, recipe in enumerate(recipes):
        runs = {str(seed): results[f"FAFA/{seed}"][i] for seed in SEEDS}
        gain = fmean(run["delta_full_map"] for run in runs.values())
        id_loss = fmean(run["delta_id_r1"] for run in runs.values())
        summarized.append(
            {
                "recipe": recipe,
                "runs": runs,
                "full_map_gain": gain,
                "id_r1_gain": id_loss,
                "score": fmean(run["checkpoint_score"] for run in runs.values()),
                "eligible": id_loss >= -0.005
                and all(run["delta_full_map"] > 0 for run in runs.values()),
            }
        )
    summarized.sort(key=lambda x: x["score"], reverse=True)
    best = next((row for row in summarized if row["eligible"]), None)
    return best or summarized[0], summarized


def measure_pairs(table, arm):
    summary = {}
    for key, matrices in table.items():
        for group in ("pure", "rewrite"):
            groups = [row for row in matrices["pair"].values() if row["kind"] == group]
            counts = Counter(
                total=len(groups), supported=sum(r["has_support"] for r in groups)
            )
            for row in groups:
                for mode, margin in zip(
                    ("bound", "unbound", "swap"), row["margins"][arm], strict=True
                ):
                    result = (
                        "wins"
                        if margin > 1e-6
                        else "losses"
                        if margin < -1e-6
                        else "ties"
                    )
                    counts[f"{mode}/{result}"] += 1
            summary[f"{key}/{group}"] = dict(counts)
    return summary


def per_query_metric(data, rows, split, fixed, rank):
    report = evaluate_retrieval_output(
        data, rows, {**fixed, "rankings": rank}, split=split
    )
    gallery = {image: i for i, image in enumerate(fixed["gallery_ids"])}
    id_only = identity_candidate_pools(data, rows, fixed["gallery_ids"])
    values = {
        key: np.asarray([row[key] for row in report["per_query"]])
        for key in ("full_ap", "full_r1", "id_ap", "id_r1", "candidate_recall_500")
    }
    values["same_id_ap"] = np.asarray(
        [
            quality(
                order,
                {gallery[i] for i in id_only[row["sample_id"]]},
                {gallery[i] for i in row["positive_image_ids"]},
            )
            for row, order in zip(rows, rank.tolist(), strict=True)
        ]
    )
    return report, values


def evaluate_recipe(table, fit, fixed, data, rows, split, recipe, folder, tag):
    base = fixed["base"]
    scores = {"base": base}
    for name, field, mode in (
        ("bound", "h", None),
        ("unbound", "unbound", None),
        ("old_grounding", "h", "old_grounding"),
        ("gate_only", "h", "gate_only"),
    ):
        addition, _ = delta(table, fit, base, recipe, field=field, mode=mode)
        scores[name] = base + addition
    values, reports, rankings = {}, {}, {}
    for mode, score in scores.items():
        rank = rerank_topm(fixed["coarse_rankings"], fixed["coarse_topm"], score)
        assert torch.equal(rank[:, 500:], fixed["coarse_rankings"][:, 500:])
        if mode == "base":
            assert torch.equal(rank, fixed["context_off_rankings"])
        report, values[mode] = per_query_metric(data, rows, split, fixed, rank)
        report["same_id_ap"] = float(values[mode]["same_id_ap"].mean())
        reports[mode] = report
        rankings[mode] = rank.int()
    metrics_path = folder / f"metrics-{tag}.json"
    rankings_path = folder / f"rankings-{tag}.pt"
    write_json(
        metrics_path,
        {
            "recipe": recipe,
            "scores": reports,
            "pairs": measure_pairs(table, recipe["arm"]),
        },
    )
    save_torch(
        {
            "sample_ids": fixed["sample_ids"],
            "gallery_ids": fixed["gallery_ids"],
            "fingerprint": fixed["fingerprint"],
            "rankings": rankings,
            "base": base,
            "scores": scores,
            "coarse_topm": fixed["coarse_topm"],
            "coarse_rankings": fixed["coarse_rankings"],
        },
        rankings_path,
    )
    return values


def ablate_reader(archive, args, req, bank, visuals, config, frozen, lock, folder):
    chosen = lock["choice"]["recipe"]
    variants = config["fixed_arms"] + config["learned_arms"]
    for name, family in product(args.cohorts, args.families):
        all_values, reports = {}, {}
        for seed in SEEDS:
            table, data, rows, split, fixed = capture(
                archive, args, req, bank, visuals, config, frozen, name, family, seed
            )
            fit = lock["calibration"][f"{family}/{seed}"]
            all_values[seed], reports[str(seed)] = {}, {}
            for arm in variants:
                recipe = {**chosen, "arm": arm}
                residual, _ = delta(table, fit, fixed["base"], recipe)
                ranking = rerank_topm(
                    fixed["coarse_rankings"],
                    fixed["coarse_topm"],
                    fixed["base"] + residual,
                )
                result, all_values[seed][arm] = per_query_metric(
                    data, rows, split, fixed, ranking
                )
                reports[str(seed)][arm] = {
                    "overall": result["overall"],
                    "by_case": result["by_case"],
                    "same_id_ap": float(all_values[seed][arm]["same_id_ap"].mean()),
                }
        group = album_components(rows)
        paired = Components([group[album(row["query_image_id"])] for row in rows])
        cases = np.asarray([row["case_type"] for row in rows])
        learned = {seed: all_values[seed][chosen["arm"]] for seed in SEEDS}
        write_json(
            folder / f"reader-ablation-{family}-{name}.json",
            {
                "recipe": chosen,
                "scorers": reports,
                "effect": {
                    control: estimate(
                        paired,
                        cases,
                        learned,
                        {s: all_values[s][control] for s in SEEDS},
                    )
                    for control in variants
                    if control != chosen["arm"]
                },
            },
        )
        print("Reader ablation", family, name, flush=True)


def main():
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("stage", choices=["screen", "replay", "ablate"])
    cli.add_argument("--cohorts", nargs="+", default=["dev"])
    cli.add_argument("--families", nargs="+", default=["FAFA", "D"])
    cli.add_argument("--context-input", default="context-inputs.json")
    cli.add_argument("--context-bank", default="context-features.pt")
    cli.add_argument("--round-folder", default="round1")
    cli.add_argument("--context-protocol", default="context-round1.json")
    cli.add_argument("--context-model", default="reasoner-models.pt")
    args = cli.parse_args()
    torch.set_num_threads(3)
    folder = args.output / args.round_folder
    folder.mkdir(exist_ok=True)
    archive = Archive(args)
    protocol_path = args.output / args.context_protocol
    input_path, bank_path = (
        args.output / args.context_input,
        args.output / args.context_bank,
    )
    model_path = args.output / args.context_model
    config, req, bank, frozen = (
        read(protocol_path),
        read(input_path),
        load(bank_path),
        load(model_path),
    )
    assert bank["provenance"]["input_sha256"] == sha256_file(input_path)
    assert frozen["provenance"]["protocol_sha256"] == sha256_file(protocol_path)
    assert bank["provenance"]["encoder"] == req["encoder"] == archive.crop["encoder"]
    assert bank["provenance"]["crop_index_sha256"] == archive.d["crop_index_sha256"]
    assert (
        bank["provenance"]["scene_index_sha256"]
        == frozen["provenance"]["scene_index_sha256"]
    )
    visuals = PairVisuals(archive, bank["scene"])
    lock_path = folder / "selection-lock.json"
    captured = {}
    if args.stage == "screen":
        assert args.cohorts == ["dev"] and "train" in req["cohorts"]
        truth = Truth(archive.det, read_canonical(args.root / "dataset/data/final"))
        grid = list(
            trial_grid(
                config, read(args.output / "protocol.json")["reasoner"]["weight_grid"]
            )
        )
        fits, trials = {}, {}
        for family in args.families:
            for seed in SEEDS:
                key = f"{family}/{seed}"
                train = capture(
                    archive,
                    args,
                    req,
                    bank,
                    visuals,
                    config,
                    frozen,
                    "train",
                    family,
                    seed,
                    truth,
                )
                fits[key] = calibrate(train[0])
                captured[key] = capture(
                    archive,
                    args,
                    req,
                    bank,
                    visuals,
                    config,
                    frozen,
                    "dev",
                    family,
                    seed,
                )
                trials[key] = screen(
                    captured[key][0],
                    fits[key],
                    captured[key][4],
                    *captured[key][1:4],
                    grid,
                )
                print("Screened", key, len(grid), flush=True)
        chosen, summary = choose(grid, trials)
        lock = {
            "choice": chosen,
            "calibration": fits,
            "source_locks": archive.hashes,
            "config_sha256": sha256_file(protocol_path),
            "models_sha256": sha256_file(model_path),
            "dev_input_sha256": sha256_file(input_path),
            "dev_features_sha256": sha256_file(bank_path),
        }
        write_json(
            folder / "dev-grid.json",
            {
                "trials": {
                    key: list(zip(grid, values, strict=True))
                    for key, values in trials.items()
                },
                "primary_ordered": summary,
            },
        )
        write_json(lock_path, lock)
        print("Locked", chosen, flush=True)
    else:
        lock = read(lock_path)
        assert lock["config_sha256"] == sha256_file(protocol_path)
        assert lock["models_sha256"] == sha256_file(model_path)
        assert lock["source_locks"] == archive.hashes
    if args.stage == "ablate":
        ablate_reader(archive, args, req, bank, visuals, config, frozen, lock, folder)
        return
    choice, fits = lock["choice"]["recipe"], lock["calibration"]
    results = {}
    for name, family in product(args.cohorts, args.families):
        effects = {}
        for seed in SEEDS:
            key = f"{family}/{seed}"
            features_and_data = captured.get(key)
            if features_and_data is None:
                features_and_data = capture(
                    archive,
                    args,
                    req,
                    bank,
                    visuals,
                    config,
                    frozen,
                    name,
                    family,
                    seed,
                )
            table, data, rows, split, fixed = features_and_data
            tag = f"{family}-{name}-{seed}"
            effects[seed] = evaluate_recipe(
                table, fits[key], fixed, data, rows, split, choice, folder, tag
            )
            print("Scored", tag, flush=True)
        components = album_components(rows)
        ci = Components([components[album(row["query_image_id"])] for row in rows])
        cases = np.asarray([row["case_type"] for row in rows])
        bound = {s: effects[s]["bound"] for s in SEEDS}
        results[f"{family}/{name}"] = {
            control: estimate(ci, cases, bound, {s: effects[s][control] for s in SEEDS})
            for control in ("base", "old_grounding", "gate_only", "unbound")
        }
        write_json(folder / f"paired-{family}-{name}.json", results[f"{family}/{name}"])


if __name__ == "__main__":
    main()
