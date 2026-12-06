"""Use the official retrieval evaluator and paired component bootstrap on frozen native scores."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch

from cohorts import load_cohort
from inputs import load, read
from rcr.common.io import sha256_file, write_json
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import TopMSelectionEvaluator, evaluate_retrieval_output, selection_metrics
from rcr.evaluation.metrics import average_precision
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.sampling import identity_candidate_pools

from train_eval import final_scores


ARMS = ("N0", "N1", "N2", "N3", "N4")
NAMES = ("dev", "confirm", "extra")
SEEDS = (0, 21)
TOL = 1e-6


class Components:
    def __init__(self, components):
        _, ids = np.unique(components, return_inverse=True)
        self.ids = ids
        self.count = len(set(components))
        if self.count:
            rng = np.random.default_rng(381)
            self.weights = rng.multinomial(self.count, [1. / self.count] * self.count, size=8000)
        else:
            self.weights = np.zeros((8000, 0))

    def _one(self, values, mask):
        use = np.isfinite(values) & mask
        counts = np.bincount(self.ids[use], minlength=self.count)
        totals = np.bincount(self.ids[use], weights=values[use], minlength=self.count)
        num, den = self.weights @ totals, self.weights @ counts
        samples = np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)
        point = float(values[use].mean()) if use.any() else np.nan
        return point, samples, int(use.sum()), int((counts > 0).sum())

    def estimate(self, array, *, masks=None, checkpoint=False):
        masks = [np.ones(len(self.ids), dtype=bool)] if masks is None else masks
        outputs = []
        for values in np.atleast_2d(np.asarray(array, dtype=float)):
            estimates = [self._one(values, mask) for mask in masks]
            point = fmean(row[0] for row in estimates)
            draws = np.mean([row[1] for row in estimates], axis=0)
            if checkpoint:
                all_point, all_draws, _, _ = self._one(values, np.ones(len(values), dtype=bool))
                point = .5 * (point + all_point)
                draws = .5 * (draws + all_draws)
            outputs.append((point, draws, [row[2] for row in estimates], [row[3] for row in estimates]))
        draws = np.mean([item[1] for item in outputs], axis=0)
        point = fmean([item[0] for item in outputs])

        def interval(boot, enough):
            valid = np.isfinite(boot)
            return np.quantile(boot[valid], [.025, .975]).tolist() if enough and valid.any() else None

        return {
            "mean": float(point) if np.isfinite(point) else None,
            "ci95": interval(draws, min(n for item in outputs for n in item[3]) > 1),
            "per_seed": [float(item[0]) if np.isfinite(item[0]) else None for item in outputs],
            "ci95_by_seed": [interval(item[1], min(item[3]) > 1) for item in outputs],
            "queries_by_seed_case": [item[2] for item in outputs], "components_by_seed_case": [item[3] for item in outputs],
            "usable_draws": int(np.isfinite(draws).sum()),
        }


def margin(scores):
    return float(scores[0] - scores[1])


def correctness(x):
    return 1. if x > TOL else 0. if x < -TOL else .5


def measure(variants, components):
    group_values, delta, counts = {}, {}, {}
    for seed, rows in variants.items():
        group_values[seed] = {k: fmean(correctness(x) for x in values) for k, values in rows.items()}
        flat = [item for family in rows.values() for item in family]
        count = Counter("win" if x > TOL else "loss" if x < -TOL else "tie" for x in flat)
        counts[seed] = {"original_groups": len(rows), "variants": len(flat),
                        "components": len({components[k] for k in rows}),
                        "variant_wins": count["win"], "variant_losses": count["loss"], "variant_ties": count["tie"],
                        "strict_accuracy": count["win"] / len(flat) if flat else None}
        delta[seed] = {"mean_signed": fmean(flat) if flat else None,
                       "median_signed": float(np.median(flat)) if flat else None,
                       "min": min(flat, default=None), "max": max(flat, default=None)}
    all_ids = sorted(set().union(*(rows.keys() for rows in group_values.values())))
    estimate = Components([components[k] for k in all_ids]).estimate(
        [[group_values[seed].get(k, np.nan) for k in all_ids] for seed in SEEDS])
    return {"accuracy": estimate, "seed_counts": counts, "signed_margins": delta}


def mechanism_effect(a, b, components):
    keys = sorted(set().union(*(set(a[s]) & set(b[s]) for s in SEEDS)))
    values = [[fmean(map(correctness, a[seed][q])) - fmean(map(correctness, b[seed][q]))
               if q in a[seed] and q in b[seed] else np.nan for q in keys] for seed in SEEDS]
    return Components([components[k] for k in keys]).estimate(values)


def archive_audit(args, metadata):
    archive = read(args.gpu / "archive-binding.json")
    reports = {}
    for name, cohort in metadata.items():
        components = {k: v["component"] for k, v in cohort["rows"].items()}
        grouped = {arm: {seed: archive["rows"][f"{name}/D-{arm}-{seed}"] for seed in SEEDS}
                   for arm in ("E2", "E4")}
        result = {}
        for scope, keep in (
            ("catalog", lambda r: True), ("covered_catalog", lambda r: r["coverage"] > 0),
            ("pure", lambda r: r["kind"] == "pure"), ("rewrite", lambda r: r["kind"] == "rewrite"),
            ("directed_relation_or_other_pure", lambda r: r["category"] == "directed_relation_or_other" and r["kind"] == "pure"),
            ("primary_unary_pure", lambda r: r["primary"]),
        ):
            models = {}
            for arm, rows in grouped.items():
                def pick(fn):
                    return {seed: {r["sample_id"]: fn(r) for r in batch if keep(r)} for seed, batch in rows.items()}

                variants = {"original": pick(lambda r: [margin(r["original"])]),
                            "balanced": pick(lambda r: [margin(r["original"]), margin(r["rename"])]),
                            "visual_null": pick(lambda r: [margin(r["visual_null_original"]), margin(r["visual_null_rename"])]),
                            "order_original": pick(lambda r: [r["order_original"]]),
                            "order_balanced": pick(lambda r: [r["order_original"], r["order_renamed"]])}
                models[arm] = {key: measure(values, components) for key, values in variants.items()}
                models[arm]["balanced_minus_visual_null"] = mechanism_effect(
                    variants["balanced"], variants["visual_null"], components)
                models[arm]["balanced_minus_order_only"] = mechanism_effect(
                    variants["balanced"], variants["order_balanced"], components)
            result[scope] = models
        result["invariance"] = {}
        for arm, rows in grouped.items():
            for seed, values in rows.items():
                result["invariance"][f"{arm}/{seed}"] = {}
                for test in ("rename", "permuted_detections"):
                    deltas = np.abs([[x - y for x, y in zip(r["original"], r[test], strict=True)] for r in values])
                    result["invariance"][f"{arm}/{seed}"][test] = {
                        "max_abs": float(deltas.max()), "mean_abs": float(deltas.mean()),
                        "pair_count_over_1e-6": int((deltas.max(axis=1) > TOL).sum()),
                        "groups": len(values),
                    }
        result["order_balance_counts"] = {
            field: {side: dict(Counter(str(item[field][i]) for item in grouped["E2"][0] if item["primary"]))
                    for i, side in enumerate(("correct", "incorrect"))}
            for field in ("original_order", "renamed_order")}
        reports[name] = result
    write_json(args.output / "p0-shortcut-metrics.json", {"cohorts": reports, "timing": archive["timing"]})


def native_audit(args, metadata):
    report = {}
    for name, cohort in metadata.items():
        data = {s: read(args.gpu / f"binding-{name}-{s}.json") for s in SEEDS}
        components = {k: v["component"] for k, v in cohort["rows"].items()}
        out = {}
        for key, selector in (
            ("primary_full", lambda r: r["primary"]),
            ("primary_predicted_support", lambda r: r["primary"] and r["matched_support"]),
            ("primary_predicted_complete", lambda r: r["primary"] and r["complete"]),
            ("primary_oracle_resolvable", lambda r: r["primary"] and "oracle" in r),
            ("supported_rewrite", lambda r: r["kind"] == "rewrite" and r["matched_support"]),
        ):
            entry = {}
            for view in ("predicted", "oracle") if key == "primary_oracle_resolvable" else ("predicted",):
                variants = {}
                for arm in (*ARMS[1:], "global_raw"):
                    variants[arm] = {}
                    for seed, rows in data.items():
                        keep = [r for r in rows if selector(r)]
                        out_values = {}
                        for r in keep:
                            if arm == "global_raw":
                                # Raw numbered full caption diagnostic. It need not
                                # have the native anonymous text's renaming invariance.
                                values = [margin(r["global_raw"])]
                            else:
                                first = r[view]["arms"][arm]
                                second = r.get("rename" if view == "predicted" else "oracle_rename", r[view])["arms"][arm]
                                values = [margin(first), margin(second)]
                            out_values[r["sample_id"]] = values
                        variants[arm][seed] = out_values
                comparisons = {f"N3-{arm}": mechanism_effect(variants["N3"], variants[arm], components) for arm in ARMS[1:] if arm != "N3"}
                entry[view] = {"arms": {arm: measure(values, components) for arm, values in variants.items()},
                               "effects": comparisons}
            out[key] = entry
        issues = {}
        for seed, rows in data.items():
            keep = [r for r in rows if r["primary"]]
            issues[seed] = dict(Counter(
                "complete" if r["complete"] else "one_crop" if r["matched_support"] else
                "multiple_assigned" if max(r["subject_matched_counts"]) > 1 else "zero_assigned"
                for r in keep
            ))
        both = {r["sample_id"] for r in data[0] if r["primary"] and "oracle" in r}
        changes = {}
        for seed, rows in data.items():
            keep = [r for r in rows if r["sample_id"] in both]
            changes[seed] = []
            for r in keep:
                predicted = margin(r["predicted"]["arms"]["N3"])
                oracle = margin(r["oracle"]["arms"]["N3"])
                changes[seed].append({"sample_id": r["sample_id"], "predicted": predicted, "oracle": oracle,
                                      "corrected": correctness(oracle) > correctness(predicted),
                                      "degraded": correctness(oracle) < correctness(predicted)})
        out["support_diagnostic"] = issues
        out["oracle_vs_predicted"] = changes
        out["verification"] = {}
        for seed, rows in data.items():
            kept = [r for r in rows if r["primary"] and r["matched_support"]]
            renaming = [abs(x - y) for r in kept for x, y in zip(r["predicted"]["arms"]["N3"], r["rename"]["arms"]["N3"], strict=True)]
            swap = [abs(r["predicted"]["arms"]["N3"][1] - r["appearance_swap"]["arms"]["N3"][0]) for r in kept]
            out["verification"][seed] = {"groups": len(kept), "rename_max_abs": max(renaming, default=None),
                                         "pure_swap_equivalence_max_abs": max(swap, default=None)}
            assert max(renaming, default=0) <= TOL and max(swap, default=0) <= TOL
        report[name] = out
    write_json(args.output / "p1-binding-metrics.json", report)


def input_score(args, name, seed):
    path = args.gpu / f"native-{name}-{seed}.npz"
    with np.load(path) as value:
        result = {"h": torch.from_numpy(value["h"]), "use": torch.from_numpy(value["supported"]),
                  "slots": torch.from_numpy(value["slots"])}
    return result


def ranking_inputs(args, name, seed):
    filename = args.prior / "remote" / f"D-{seed}-{name}" / "frozen_candidates.pt"
    fixed = load(filename)
    native = input_score(args, name, seed)
    coverage = torch.stack([fixed["rows"][q]["coverage"][:native["use"].shape[1]] for q in fixed["sample_ids"]])
    assert not (native["use"] & ~coverage.gt(0)).any()
    assert not native["h"][:, ~native["use"]].any()
    return fixed, native, coverage


def calibrators(args):
    out = {}
    for seed in SEEDS:
        fixed, native, _ = ranking_inputs(args, "train", seed)
        state = {}
        for i, arm in enumerate(ARMS[1:]):
            logits = native["h"][i, native["use"]].double()
            state[arm] = {"center": float(logits.mean()), "scale": float(logits.std(unbiased=False).clamp_min(.05)),
                          "train_logits": logits.numel(), "train_queries": int(native["use"].any(-1).sum())}
        out[str(seed)] = state
    return out


def fused(fixed, native, coverage, arm, calibrator, lam):
    if arm == "N0" or lam == 0:
        return fixed["base"]
    h = native["h"][ARMS.index(arm) - 1]
    result = final_scores(fixed["base"], coverage, h, calibrator[arm], lam)
    return torch.where(native["use"], result, fixed["base"])


def select(args, calibration, cfg):
    data, rows, split = load_cohort(args.pilot, args.extra, "dev")
    scored = {a: {lam: [] for lam in cfg["deployment_lambda_grid"]} for a in ARMS[1:]}
    for seed in SEEDS:
        fixed, native, coverage = ranking_inputs(args, "dev", seed)
        actual = evaluate_retrieval_output(data, rows, {**fixed, "rankings": fixed["context_off_rankings"]}, split=split)
        evaluator = TopMSelectionEvaluator(rows, fixed)
        zero = fixed["base"].argsort(dim=1, descending=True, stable=True)
        assert selection_metrics(evaluator.evaluate(zero)) == selection_metrics(actual)
        for arm, choices in scored.items():
            for lam, scores in choices.items():
                values = fused(fixed, native, coverage, arm, calibration[str(seed)], lam)
                order = values.argsort(dim=1, descending=True, stable=True)
                scores.append(selection_metrics(evaluator.evaluate(order)))
    weights = {"N0": 0.}
    for arm, variants in scored.items():
        eligible = sorted(variants)
        weights[arm] = max(eligible, key=lambda lam: (fmean(r["checkpoint_score"] for r in variants[lam]), -lam))
    decision = {"weights": weights, "calibration": calibration, "grid_scores": scored,
                "analysis_lock_sha256": sha256_file(args.output / "analysis-lock.json"),
                "native_training_score_hashes": {s: sha256_file(args.gpu / f"native-train-{s}.npz") for s in SEEDS},
                "native_dev_score_hashes": {s: sha256_file(args.gpu / f"native-dev-{s}.npz") for s in SEEDS}}
    write_json(args.output / "p1-dev-selection.json", decision)
    print("Locked DEV coefficients", weights, flush=True)
    return weights


def quality(order, same, positive, coverage_only=None):
    if coverage_only is not None:
        return average_precision([i for i in order if i in same and i in coverage_only], positive)
    return average_precision([i for i in order if i in same], positive)


def retrieval(args, metadata):
    cfg = read(args.output / "analysis-lock.json")
    calibration = calibrators(args)
    deployed = select(args, calibration, cfg)
    tables, effects = {}, {}
    for name in NAMES:
        started = perf_counter()
        data, rows, split = load_cohort(args.pilot, args.extra, name)
        stats, score_values, supports = {}, {}, []
        case = np.asarray([r["case_type"] for r in rows])
        case_masks = [case == key for key in sorted(set(case))]
        clusters = Components([metadata[name]["rows"][r["sample_id"]]["component"] for r in rows])
        for seed in SEEDS:
            fixed, native, coverage = ranking_inputs(args, name, seed)
            gallery = {v: i for i, v in enumerate(fixed["gallery_ids"])}
            identity = identity_candidate_pools(data, rows, fixed["gallery_ids"])
            same = [{gallery[i] for i in identity[r["sample_id"]]} for r in rows]
            positives = [{gallery[i] for i in r["positive_image_ids"]} for r in rows]
            covered = [set(cov[c > 0].tolist()) for cov, c in zip(fixed["coarse_topm"], coverage, strict=True)]
            modes = ("matched", "deployment")
            scores_by_key, order_by_key = {}, {}
            base_idx = fixed["context_off_rankings"][:, 0]
            supports.append(native["use"].any(1).numpy())
            for mode in modes:
                for arm in ARMS:
                    key = f"{mode}/{arm}"
                    lam = (cfg["matched_lambda"] if mode == "matched" else deployed[arm]) if arm != "N0" else 0.
                    scores = fused(fixed, native, coverage, arm, calibration[str(seed)], lam)
                    order = rerank_topm(fixed["coarse_rankings"], fixed["coarse_topm"], scores)
                    assert torch.equal(order[:, 500:], fixed["coarse_rankings"][:, 500:])
                    if not lam:
                        assert torch.equal(order, fixed["context_off_rankings"])
                    assert torch.equal(scores[~native["use"]], fixed["base"][~native["use"]])
                    shared = any(torch.equal(scores, existing) for existing in scores_by_key.values())
                    if shared:
                        other = next(k for k, existing in scores_by_key.items() if torch.equal(scores, existing))
                        record = score_values[other][seed]
                        source = stats[other][seed]
                        metrics, detailed = source["metrics"], source["retrieval"]
                    else:
                        detailed = evaluate_retrieval_output(data, rows, {**fixed, "rankings": order}, split=split)
                        metrics = {**selection_metrics(detailed), **{m: detailed["overall"][m]
                                   for m in ("full_r1", "id_r1", "candidate_recall_500")}}
                        rankings = order.tolist()
                        record = {m: np.asarray([r[m] for r in detailed["per_query"]], dtype=float)
                                  for m in ("full_ap", "full_r1", "id_r1", "candidate_recall_500")}
                        record["same_id_full"] = np.asarray([quality(r, s, p) for r, s, p in
                                                             zip(rankings, same, positives, strict=True)])
                        record["same_id_coverage_shortlist"] = np.asarray([
                            quality(r[:500], s, p, c) for r, s, p, c in zip(rankings, same, positives, covered, strict=True)
                        ])
                        record["same_id_coverage_observed_positive"] = np.where(
                            [bool(p & c) for p, c in zip(positives, covered, strict=True)],
                            record["same_id_coverage_shortlist"], np.nan)
                    base_hits = np.asarray([int(i) in p for i, p in zip(base_idx, positives, strict=True)])
                    f1, id1 = record["full_r1"] > 0, record["id_r1"] > 0
                    stats.setdefault(key, {})[seed] = {"lambda": lam, "metrics": metrics, "retrieval": detailed,
                        "same_id_full": float(record["same_id_full"].mean()),
                        "same_id_coverage_shortlist": float(record["same_id_coverage_shortlist"].mean()),
                        "top1_fixes": int((~base_hits & f1).sum()), "top1_breaks": int((base_hits & ~f1).sum()),
                        "top1_wrong_identity": int((~id1).sum()), "top1_wrong_condition_official": int((id1 & ~f1).sum()),
                        "eligible_queries": int(native["use"].any(1).sum()),
                        "eligible_candidates": int(native["use"].sum()),
                        "case_summary": {k: v["full_map"] for k, v in detailed["by_case"].items()}}
                    score_values.setdefault(key, {})[seed] = record
                    order_by_key[key] = order[:, :500].int()
                    scores_by_key[key] = scores
            save_torch({"sample_ids": fixed["sample_ids"], "gallery_ids": fixed["gallery_ids"], "base": fixed["base"],
                        "coverage": coverage, "support": native["use"], "scores_by_mode": scores_by_key,
                        "top500": order_by_key, "coarse_tail": fixed["coarse_rankings"][:, 500:].contiguous().int(),
                        "dev_selection_sha256": sha256_file(args.output / "p1-dev-selection.json")},
                       args.output / f"ranking-{name}-{seed}.pt")
        compare = {}
        supports = np.stack(supports)
        # Use the exact same eligible query set for every arm and both seeds.
        common = supports.all(0)
        for mode in ("matched", "deployment"):
            for arm, control in [(arm, "N0") for arm in ARMS[1:]] + [("N3", arm) for arm in ("N1", "N2", "N4")]:
                a, b = score_values[f"{mode}/{arm}"], score_values[f"{mode}/{control}"]
                diff = {key: np.stack([a[s][key] - b[s][key] for s in SEEDS]) for key in a[SEEDS[0]]}
                estimates = {key: clusters.estimate(value) for key, value in diff.items()}
                delta = diff["full_ap"]
                estimates.update({
                    "macro_full_map": clusters.estimate(delta, masks=case_masks),
                    "checkpoint_score": clusters.estimate(delta, masks=case_masks, checkpoint=True),
                    "full_ap_shared_supported_queries": clusters.estimate(delta, masks=[common]),
                    "full_ap_by_case": {k: clusters.estimate(delta, masks=[case == k]) for k in sorted(set(case))},
                })
                compare[f"{mode}/{arm}-{control}"] = estimates
        tables[name] = {"queries": len(rows), "case_counts": dict(Counter(case)), "clusters": clusters.count,
                        "shared_supported_queries": int(common.sum()), "arms": stats}
        effects[name] = compare
        print("Full evaluator", name, len(rows), "queries in", round(perf_counter() - started, 2), "seconds", flush=True)
    write_json(args.output / "p1-retrieval.json", tables)
    write_json(args.output / "p1-retrieval-effects.json", effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior", "pilot", "extra", "gpu", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--only", choices=("archive", "native", "retrieval", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(2)
    metadata = read(args.output / "p0-inputs.json")
    if args.only in ("archive", "all"):
        archive_audit(args, metadata)
    if args.only in ("native", "all"):
        native_audit(args, metadata)
    if args.only in ("retrieval", "all"):
        retrieval(args, metadata)


if __name__ == "__main__":
    main()
