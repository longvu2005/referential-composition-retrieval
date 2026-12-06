"""Evaluate oracle-evidence reranking against the frozen full-gallery base."""

import argparse

import numpy as np
import torch
from audit_ladder import ARMS, FAMILIES, Archive, arguments
from cohorts import load_cohort
from inputs import load, read
from prepare_unary import SEEDS, album_components
from summarize_unary import Components, quality
from train_eval import final_scores

from rcr.common.io import write_json
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import evaluate_retrieval_output, selection_metrics
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.sampling import identity_candidate_pools

SCORERS = ("N3", "N4")
COHORTS = ("dev", "confirm", "extra")
WEIGHTS = (0.12, 0.48)


def evidence(output, family, name, seed):
    with np.load(output / f"evidence-{family}-{name}-{seed}.npz") as source:
        return {
            key: torch.from_numpy(source[key])
            for key in (
                "H",
                "use",
                "gated",
                "complete",
                "correct_complete",
                "same_id",
                "full",
                "coverage",
            )
        }


def calibration(archive, output):
    fits = {}
    for family in FAMILIES:
        fits[family] = {}
        for seed in SEEDS:
            e = evidence(output, family, "train", seed)
            fits[family][seed] = {}
            for idx, scorer in enumerate(SCORERS):
                h = e["H"][0, idx][e["gated"][0]].double()
                fits[family][seed][scorer] = {
                    "center": float(h.mean()),
                    "scale": float(h.std(unbiased=False).clamp_min(0.05)),
                    "train_count": len(h),
                    "source": "O0 TRAIN",
                }
    write_json(output / "train-calibration.json", fits)
    return fits


def common_and_h(e, component):
    support = e["use"].all(0)
    complete = e["complete"].all(0)
    scores = {}
    for name, use in (
        ("common", support),
        ("common_complete", complete),
        ("common_same_id", support & e["same_id"]),
    ):
        scores[name] = {
            "pairs": int(use.sum()),
            "queries": int(use.any(1).sum()),
            "components": len(
                set(
                    c
                    for c, flag in zip(component, use.any(1).tolist(), strict=True)
                    if flag
                )
            ),
            "full_positive_pairs": int((use & e["full"]).sum()),
            "scorers": {},
        }
        for i, arm in enumerate(ARMS):
            scores[name]["scorers"][arm] = {
                scorer: float(e["H"][i, j][use].mean()) if use.any() else None
                for j, scorer in enumerate(SCORERS)
            }
    return scores


def infer_variants(fixed, e, fit, archive, name, family, seed):
    base = fixed["base"]
    yield "N0", base, torch.zeros_like(base, dtype=torch.bool)
    if family == "D":
        prior = read(archive.bound / "p1-dev-selection.json")["calibration"][str(seed)]
        with np.load(archive.bound / "gpu" / f"native-{name}-{seed}.npz") as saved:
            archive_use = torch.from_numpy(saved["supported"])
            archive_h = torch.from_numpy(saved["h"][2:])
        assert torch.equal(archive_use, e["gated"][0])
    for lam in WEIGHTS:
        for mode in ("available", "common"):
            for i, arm in enumerate(ARMS):
                use = e["gated"][i] if mode == "available" else e["gated"].all(0)
                h = e["H"][i, 0]
                values = final_scores(base, e["coverage"], h, fit["N3"], lam)
                yield f"{lam:g}/{mode}/{arm}-N3", torch.where(use, values, base), use
            use = e["gated"][0] if mode == "available" else e["gated"].all(0)
            values = final_scores(base, e["coverage"], e["H"][0, 1], fit["N3"], lam)
            yield f"{lam:g}/{mode}/O0-N4", torch.where(use, values, base), use
        if family == "D":
            for j, scorer in enumerate(SCORERS):
                values = final_scores(
                    base, e["coverage"], archive_h[j], prior[scorer], lam
                )
                yield (
                    f"{lam:g}/historical/{scorer}",
                    torch.where(archive_use, values, base),
                    archive_use,
                )


def ranking_values(fixed, e, scenarios, data, rows, split, output_path, historical):
    detail, per_query, saved, final_scores_map = {}, {}, {}, {}
    gallery = {im: i for i, im in enumerate(fixed["gallery_ids"])}
    same = identity_candidate_pools(data, rows, fixed["gallery_ids"])
    relevant = [{gallery[i] for i in r["positive_image_ids"]} for r in rows]
    id_only = [{gallery[i] for i in same[r["sample_id"]]} for r in rows]
    base_correct = np.asarray(
        [
            int(r[0]) in p
            for r, p in zip(fixed["context_off_rankings"], relevant, strict=True)
        ]
    )
    cache = {}
    historic = {}
    for name, scores, use in scenarios:
        assert torch.equal(scores[~use], fixed["base"][~use])
        order = rerank_topm(fixed["coarse_rankings"], fixed["coarse_topm"], scores)
        assert torch.equal(order[:, 500:], fixed["coarse_rankings"][:, 500:])
        if name == "N0":
            assert torch.equal(order, fixed["context_off_rankings"])
        if "/historical/" in name:
            lam, _, arm = name.split("/")
            mode = "matched" if lam == "0.12" else "deployment"
            before = historical["top500"][f"{mode}/{arm}"]
            assert torch.equal(order[:, :500], before)
            historic[name] = {
                "rank_mismatches": int((order[:, :500] != before).sum()),
                "score_max_abs": float(
                    (scores - historical["scores_by_mode"][f"{mode}/{arm}"]).abs().max()
                ),
            }
        saved[name] = order[:, :500].int().contiguous()
        final_scores_map[name] = scores
        key = order[:, :500].numpy().tobytes()
        if key not in cache:
            full = evaluate_retrieval_output(
                data, rows, {**fixed, "rankings": order}, split=split
            )
            record = {
                m: np.asarray([r[m] for r in full["per_query"]])
                for m in ("full_ap", "id_r1", "full_r1", "candidate_recall_500")
            }
            record["same_id_ap"] = np.asarray(
                [
                    quality(rank, same_ids, pos)
                    for rank, same_ids, pos in zip(
                        order.tolist(), id_only, relevant, strict=True
                    )
                ]
            )
            cache[key] = full, record
        full, record = cache[key]
        ok = record["full_r1"] > 0
        per_query[name] = record
        detail[name] = {
            **selection_metrics(full),
            "overall": full["overall"],
            "by_case": full["by_case"],
            "same_id_ap": float(record["same_id_ap"].mean()),
            "pairs_with_context": int(use.sum()),
            "queries_with_context": int(use.any(1).sum()),
            "top1_fixes": int((~base_correct & ok).sum()),
            "top1_breaks": int((base_correct & ~ok).sum()),
            "top1_fixed_query_ids": [
                r["sample_id"]
                for r, flag in zip(rows, ~base_correct & ok, strict=True)
                if flag
            ],
            "top1_broken_query_ids": [
                r["sample_id"]
                for r, flag in zip(rows, base_correct & ~ok, strict=True)
                if flag
            ],
        }
    save_torch(
        {
            "sample_ids": fixed["sample_ids"],
            "gallery_ids": fixed["gallery_ids"],
            "fingerprint": fixed["fingerprint"],
            "coarse_topm": fixed["coarse_topm"].int(),
            "coarse_tail": fixed["coarse_rankings"][:, 500:].int().contiguous(),
            "base": fixed["base"],
            "coverage": e["coverage"],
            "scores": final_scores_map,
            "top500": saved,
        },
        output_path,
    )
    return detail, per_query, historic


def estimate(b, cases, left, right):
    maps = {
        m: np.stack([left[s][m] - right[s][m] for s in SEEDS]) for m in left[SEEDS[0]]
    }
    names = sorted(set(cases))
    masks = [cases == k for k in names]
    out = {k: b.estimate(v) for k, v in maps.items()}
    out.update(
        macro_full_map=b.estimate(maps["full_ap"], masks=masks),
        checkpoint_score=b.estimate(maps["full_ap"], masks=masks, checkpoint=True),
        case_full_map={
            case: b.estimate(maps["full_ap"], masks=[mask])
            for case, mask in zip(names, masks, strict=True)
        },
    )
    return out


def cross_family(archive, output, name, seed):
    left, _ = archive.fixed("D", name, seed)
    right, _ = archive.fixed("FAFA", name, seed)
    assert (
        left["sample_ids"] == right["sample_ids"]
        and left["gallery_ids"] == right["gallery_ids"]
    )
    same_owner = sum(
        torch.equal(left["rows"][qid]["membership"], right["rows"][qid]["membership"])
        for qid in left["sample_ids"]
    )
    same_binary_owner = sum(
        torch.equal(
            left["rows"][qid]["membership"].gt(0),
            right["rows"][qid]["membership"].gt(0),
        )
        for qid in left["sample_ids"]
    )
    a, b = (evidence(output, family, name, seed) for family in FAMILIES)
    totals = {
        "shared_candidates": 0,
        "shared_same_id": 0,
        "shared_full_positive": 0,
        "identical_grounding_membership": same_owner,
        "identical_binary_grounding_membership": same_binary_owner,
        "queries": len(left["sample_ids"]),
        "support": {
            arm: {
                key: 0
                for key in (
                    "D",
                    "FAFA",
                    "intersection",
                    "complete_D",
                    "complete_FAFA",
                    "correct_complete_D",
                    "correct_complete_FAFA",
                )
            }
            for arm in ARMS
        },
    }
    for i in range(len(left["sample_ids"])):
        common, j, k = np.intersect1d(
            left["coarse_topm"][i].numpy(),
            right["coarse_topm"][i].numpy(),
            assume_unique=True,
            return_indices=True,
        )
        totals["shared_candidates"] += len(common)
        totals["shared_same_id"] += int(a["same_id"][i, j].sum())
        totals["shared_full_positive"] += int(a["full"][i, j].sum())
        for w, arm in enumerate(ARMS):
            for family, e, entries in (("D", a, j), ("FAFA", b, k)):
                totals["support"][arm][family] += int(e["use"][w, i, entries].sum())
                for field in ("complete", "correct_complete"):
                    totals["support"][arm][f"{field}_{family}"] += int(
                        e[field][w, i, entries].sum()
                    )
            totals["support"][arm]["intersection"] += int(
                (a["use"][w, i, j] & b["use"][w, i, k]).sum()
            )
    return totals


def main():
    args = arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    torch.set_num_threads(2)
    archive = Archive(args)
    output = args.output
    assert read(output / "replay.json")["status"] == "PASS"
    fits = calibration(archive, output)
    cohorts = {
        name: load_cohort(archive.pilot, archive.extra, name)
        for name in (*COHORTS, "train")
    }
    album_map = album_components(
        [row for data, rows, split in cohorts.values() for row in rows]
    )
    results, bootstrap_results, cross = {}, {}, {}
    (output / "rankings").mkdir(exist_ok=True)
    for name in COHORTS:
        data, rows, split = cohorts[name]
        component = [album_map[r["query_image_id"].split("_", 1)[0]] for r in rows]
        cases = np.asarray([r["case_type"] for r in rows])
        bootstrap = Components(component)
        results[name], bootstrap_results[name] = {}, {}
        for family in FAMILIES:
            metrics, by_query, common, parity = {}, {}, {}, {}
            for seed in SEEDS:
                fixed, _ = archive.fixed(family, name, seed)
                e = evidence(output, family, name, seed)
                h = common_and_h(e, component)
                historical = (
                    load(archive.bound / f"ranking-{name}-{seed}.pt")
                    if family == "D"
                    else None
                )
                values = infer_variants(
                    fixed, e, fits[family][seed], archive, name, family, seed
                )
                path = output / "rankings" / f"{family}-{name}-{seed}.pt"
                both, queries, rep = ranking_values(
                    fixed, e, values, data, rows, split, path, historical
                )
                metrics[seed], common[seed], parity[seed] = both, h, rep
                for variant, each in queries.items():
                    by_query.setdefault(variant, {})[seed] = each
                print(
                    "Official evaluator",
                    family,
                    name,
                    seed,
                    len(both),
                    "score variants",
                    flush=True,
                )
            contrasts = {}
            for lam in WEIGHTS:
                for mode in ("available", "common"):
                    for a, b in (
                        ("O0-N3", "N0"),
                        ("O0-N3", "O0-N4"),
                        ("O1-N3", "O0-N3"),
                        ("O2-N3", "O1-N3"),
                        ("O1b-N3", "O0-N3"),
                        ("O2-N3", "O0-N3"),
                    ):
                        key = f"{lam:g}/{mode}"
                        other = "N0" if b == "N0" else f"{key}/{b}"
                        contrasts[f"{key}/{a}_minus_{b}"] = estimate(
                            bootstrap, cases, by_query[f"{key}/{a}"], by_query[other]
                        )
            results[name][family] = {
                "n_queries": len(rows),
                "album_components": bootstrap.count,
                "by_seed": metrics,
                "H_common_support": common,
                "historical_replay": parity,
            }
            bootstrap_results[name][family] = contrasts
        cross[name] = {s: cross_family(archive, output, name, s) for s in SEEDS}
        write_json(output / "retrieval.json", results)
        write_json(output / "paired-retrieval.json", bootstrap_results)
        write_json(output / "shared-D-FAFA.json", cross)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
