"""Lock and score the synchronized A0–A5 factorial on both archived backbones."""

import argparse
from itertools import product
from statistics import fmean, median

import numpy as np
import torch
from audit_ladder import Archive, arguments
from cohorts import load_cohort
from evaluate_context import per_query_metric
from inputs import load, read
from ladder_ranking import estimate
from prepare_unary import album, album_components
from summarize_unary import Components
from synchronized_fafa import COMPONENTS
from synchronized_prepare import archive_checks

from rcr.common.io import output_directory, save_results, sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import TopMSelectionEvaluator, selection_metrics
from rcr.evaluation.provenance import benchmark_metadata, runtime_metadata
from rcr.evaluation.runner import save_evaluation
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.sampling import identity_candidate_pools

ARMS = ("A0", "A1", "A2", "A3", "A4", "A5")


def base_with_grounding(fixed, capsule, gpu, family):
    base = fixed["base"]
    if family == "D":
        return base + capsule["d_delta"], None, None
    routed = capsule["routed"]
    assert torch.equal(routed, gpu["indices"])
    if not len(routed):
        return base.clone(), base.clone(), 0.0
    assert gpu["input_frozen_sha256"] == capsule["source"]["frozen_sha256"]
    archived = fixed["components"][routed][..., list(COMPONENTS)]
    drift = float((gpu["old"] - archived).abs().max())
    torch.testing.assert_close(gpu["old"], archived, atol=5e-5, rtol=5e-5)
    delta = gpu["new"] - archived
    weights = base.new_tensor(fixed["provenance"]["recipe"]["weights"])[
        list(COMPONENTS)
    ]
    new = base.clone()
    new[routed] += delta @ weights
    only_identity = base.clone()
    only_identity[routed] += delta[..., 1:4] @ weights[1:4]
    return new, only_identity, drift


def read_table(archive, args, gpu, name, family, seed):
    data, rows, split = load_cohort(archive.pilot, archive.extra, name)
    fixed, metadata = archive.fixed(family, name, seed)
    archive_checks(archive, data, rows, split, fixed)
    tag = f"{family}-{name}-{seed}"
    source = args.output / f"capture-{tag}.pt"
    state = load(source)
    assert state["source"]["frozen_sha256"] == metadata["frozen_candidates_sha256"]
    assert state["source"]["fingerprint"] == fixed["fingerprint"]
    evidence = gpu["cases"][tag] if family == "FAFA" else None
    updated, identity_only, discrepancy = base_with_grounding(
        fixed, state, evidence, family
    )
    all_rows = torch.ones(len(rows), dtype=torch.bool)
    all_rows[state["routed"]] = False
    assert torch.equal(updated[all_rows], fixed["base"][all_rows])
    return {
        "dataset": (data, rows, split),
        "fixed": fixed,
        "archive_meta": metadata,
        "state": state,
        "A1": updated,
        "identity_only": identity_only,
        "fafa_drift": discrepancy,
        "capture_sha256": sha256_file(source),
        "fafa_source": evidence,
    }


def context_scale(state):
    spreads = []
    for h, use in zip(state["h"]["ordered"], state["support"], strict=True):
        if use.sum() >= 4:
            q25, q75 = h[use].quantile(h.new_tensor([0.25, 0.75]))
            spreads.append((q75 - q25).item())
    if not spreads:
        raise ValueError("Missing supported TRAIN context to fit a shared hybrid scale")
    return max(median(spreads), 0.20), len(spreads)


def context_readouts(state, scale):
    raw = state["h"]
    seen = state["support"]
    center = raw["unordered"].masked_fill(~seen, torch.nan).nanmedian(1).values
    center = center.nan_to_num(0)[:, None]
    ordered = raw["ordered"]
    return tuple(
        ((h - center) / scale).tanh().masked_fill(~seen, 0.0)
        for h in (raw["unordered"], ordered, ordered + raw["residual"])
    )


def score_arms(table, identity_weight, context_weight, scale):
    fixed, state, base = table["fixed"], table["state"], table["A1"]
    confidence = state["confidence"]
    a2 = base + identity_weight * confidence
    readouts = context_readouts(state, scale)
    context = context_weight * confidence
    return dict(
        zip(
            ARMS,
            (fixed["base"], base, a2, *(a2 + context * v for v in readouts)),
            strict=True,
        )
    )


class Screen:
    def __init__(self, table):
        self.table = table
        fixed = table["fixed"]
        data, rows, _ = table["dataset"]
        self.evaluator = TopMSelectionEvaluator(rows, fixed)
        index = {image: i for i, image in enumerate(fixed["gallery_ids"])}
        ids = {
            key: {index[image] for image in subset}
            for key, subset in identity_candidate_pools(
                data, rows, fixed["gallery_ids"]
            ).items()
        }
        self.identity_mask = torch.tensor(
            [
                [i in ids[row["sample_id"]] for i in top]
                for row, top in zip(rows, fixed["coarse_topm"].tolist(), strict=True)
            ]
        )

    def evaluate(self, score):
        order = score.argsort(dim=1, descending=True, stable=True)
        result = self.evaluator.evaluate(order)
        return {
            **selection_metrics(result),
            "id_r1": float(self.identity_mask.gather(1, order[:, :1]).double().mean()),
        }


def choose(values, scores):
    trials = []
    for value in values:
        report = scores(value)
        trials.append(
            {
                "weight": value,
                "by_backbone_seed": report,
                "mean_checkpoint_score": fmean(
                    row["checkpoint_score"] for row in report.values()
                ),
            }
        )
    return max(trials, key=lambda t: (t["mean_checkpoint_score"], -t["weight"])), trials


def screen(args, protocol, source, train, dev):
    scale = {}
    for key, request in train.items():
        sigma, count = context_scale(request["state"])
        scale[key] = {
            "sigma": sigma,
            "train_queries": count,
            "capture_sha256": request["capture_sha256"],
            "cohort_fingerprint": request["fixed"]["fingerprint"],
        }
    screens = {key: Screen(value) for key, value in dev.items()}
    baseline = {
        key: trial.evaluate(trial.table["A1"]) for key, trial in screens.items()
    }

    def eval_weight(identity, context, arm):
        return {
            key: trial.evaluate(
                score_arms(trial.table, identity, context, scale[key]["sigma"])[arm]
            )
            for key, trial in screens.items()
        }

    identity, trace_identity = choose(
        protocol["identity_weights"], lambda value: eval_weight(value, 0.0, "A2")
    )
    context, trace_context = choose(
        protocol["context_weights"],
        lambda value: eval_weight(identity["weight"], value, "A4"),
    )
    lock = {
        "source": source,
        "identity_weight": identity["weight"],
        "context_weight": context["weight"],
        "context_scales": scale,
        "dev_fingerprints": {
            key: table["fixed"]["fingerprint"] for key, table in dev.items()
        },
        "dev_capture_sha256": {
            key: table["capture_sha256"] for key, table in dev.items()
        },
    }
    write_json(
        args.output / "dev-grid.json",
        {
            "A1": baseline,
            "identity": trace_identity,
            "context": trace_context,
        },
    )
    write_json(args.output / "selection-lock.json", lock)
    print(
        "Locked identity",
        lock["identity_weight"],
        "context",
        lock["context_weight"],
        flush=True,
    )
    return lock


def publish(args, table, lock, arms, ranks, metrics, family, name, seed, runtime):
    fixed, state = table["fixed"], table["state"]
    data, _, split = table["dataset"]
    metadata = benchmark_metadata(data, split, fixed)
    lock_path = args.output / "selection-lock.json"
    for arm in arms:
        output = args.output / "benchmark" / family / name / f"seed-{seed}" / arm
        cfg = {
            "method": "proposed",
            "split": split,
            "output": {"dir": str(output)},
            "data": {
                "final_dir": str(data.final_dir),
                "image_root": str(data.image_root),
            },
            "candidate_ks": [500],
            "arm": arm,
            "identity_weight": lock["identity_weight"],
            "context_weight": lock["context_weight"],
        }
        record = {
            **metadata,
            **runtime,
            "method": "proposed",
            "config": cfg,
            "query_subset": True,
            "backbone": family,
            "cohort": name,
            "checkpoint_seed": seed,
            "arm": arm,
            "checkpoint_sha256": state["source"]["reasoner_sha256"],
            "protocol_sha256": lock["source"]["protocol_sha256"],
            "lock_sha256": sha256_file(lock_path),
            "provenance": state["source"],
            "capture_sha256": table["capture_sha256"],
        }
        rankings = {
            key: fixed[key]
            for key in (
                "sample_ids",
                "gallery_ids",
                "coarse_topm",
                "coarse_rankings",
            )
        }
        save_results(
            output_directory(cfg), {**rankings, "rankings": ranks[arm]}, record
        )
        save_evaluation(cfg, metrics[arm], metadata=record)


def evaluate(args, table, lock, name, family, seed, runtime):
    fixed = table["fixed"]
    data, rows, split = table["dataset"]
    scores = score_arms(
        table,
        lock["identity_weight"],
        lock["context_weight"],
        lock["context_scales"][f"{family}/{seed}"]["sigma"],
    )
    if table["identity_only"] is not None:
        scores["A1_identity_only"] = table["identity_only"]
    report, values, ranks = {}, {}, {}
    for arm, score in scores.items():
        rank = rerank_topm(fixed["coarse_rankings"], fixed["coarse_topm"], score)
        if arm == "A0":
            assert torch.equal(rank, fixed["context_off_rankings"])
        assert torch.equal(rank[:, 500:], fixed["coarse_rankings"][:, 500:])
        report[arm], values[arm] = per_query_metric(data, rows, split, fixed, rank)
        ranks[arm] = rank.int()
        if arm == "A0":
            baseline = table["archive_meta"]["metrics"]
            assert {
                k: v for k, v in report[arm].items() if k != "per_query"
            } == baseline
        else:
            assert np.array_equal(
                values[arm]["candidate_recall_500"],
                values["A0"]["candidate_recall_500"],
            )
    summary = {
        arm: {
            **report[arm]["overall"],
            "by_case": report[arm]["by_case"],
            "same_id_ap": float(value["same_id_ap"].mean()),
            "full_top1_fixed": int(
                ((values["A0"]["full_r1"] == 0) & (value["full_r1"] == 1)).sum()
            ),
            "full_top1_broken": int(
                ((values["A0"]["full_r1"] == 1) & (value["full_r1"] == 0)).sum()
            ),
        }
        for arm, value in values.items()
    }
    state = table["state"]
    tag = f"{family}-{name}-{seed}"
    save_torch(
        {
            "sample_ids": fixed["sample_ids"],
            "gallery_ids": fixed["gallery_ids"],
            "coarse_topm": fixed["coarse_topm"],
            "coarse_rankings": fixed["coarse_rankings"],
            "fingerprint": fixed["fingerprint"],
            "scores": scores,
            "rankings": ranks,
            "capture_sha256": table["capture_sha256"],
            "confidence": state["confidence"],
            "context_support": state["support"],
        },
        args.output / f"rankings-{tag}.pt",
    )
    write_json(
        args.output / f"metrics-{tag}.json",
        {
            "overall": summary,
            "diagnostics": {
                **state["diagnostics"],
                "FAFA_component_replay_max_abs": table["fafa_drift"],
            },
        },
    )
    publish(args, table, lock, ARMS, ranks, report, family, name, seed, runtime)
    print(
        "Evaluated",
        tag,
        {arm: round(s["full_map"], 5) for arm, s in summary.items()},
        flush=True,
    )
    return values, summary


def paired(args, protocol, name, family, rows, values):
    clusters = album_components(rows)
    bootstrap = Components([clusters[album(row["query_image_id"])] for row in rows])
    cases = np.asarray([row["case_type"] for row in rows])
    contrasts = list(protocol["contrasts"])
    if family == "FAFA":
        contrasts.extend(("A1_identity_only-A0", "A1-A1_identity_only"))
    estimates = {}
    for comparison in contrasts:
        left, right = comparison.split("-")
        left_scores = {seed: scores[left] for seed, scores in values.items()}
        right_scores = {seed: scores[right] for seed, scores in values.items()}
        estimates[comparison] = estimate(bootstrap, cases, left_scores, right_scores)
    write_json(
        args.output / f"paired-{family}-{name}.json",
        {
            "cohort": name,
            "family": family,
            "queries": len(rows),
            "album_clusters": bootstrap.count,
            "effects": estimates,
        },
    )


def main():
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("stage", choices=["screen", "replay"])
    cli.add_argument("--batch", required=True)
    cli.add_argument("--cohorts", nargs="+", default=["dev"])
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    protocol_path = args.output / "protocol.json"
    protocol = read(protocol_path)
    archive = Archive(args)
    fafa_path = args.output / f"fafa-output-{args.batch}.pt"
    fafa = load(fafa_path)
    assert fafa["input_sha256"] == sha256_file(
        args.output / f"fafa-input-{args.batch}.pt"
    )
    assert tuple(fafa["component_indices"]) == COMPONENTS
    assert fafa["archives"]["fafa_lock"] == archive.hashes["FAFA_lock"]
    source = {
        "protocol_sha256": sha256_file(protocol_path),
        "archive_locks": archive.hashes,
        "gpu": fafa["gpu"],
        "fafa_scorer_sha256": fafa["source_sha256"],
    }
    lock_path = args.output / "selection-lock.json"
    specs = list(product(protocol["families"], protocol["seeds"]))
    dev = {}
    if args.stage == "screen":
        assert args.cohorts == ["dev"]
        assert not lock_path.exists()
        train = {
            f"{fam}/{seed}": read_table(archive, args, fafa, "train", fam, seed)
            for fam, seed in specs
        }
        dev = {
            f"{fam}/{seed}": read_table(archive, args, fafa, "dev", fam, seed)
            for fam, seed in specs
        }
        lock = screen(args, protocol, source, train, dev)
    else:
        lock = read(lock_path)
        assert lock["source"] == source
    runtime = runtime_metadata(torch.device("cpu"))
    runtime["fafa_gpu"] = {
        "name": fafa["gpu"],
        "torch": fafa["torch"],
        "seconds": fafa["seconds"],
    }
    all_summaries = {}
    for name, family in product(args.cohorts, protocol["families"]):
        values, summaries = {}, {}
        for seed in protocol["seeds"]:
            table = dev.get(f"{family}/{seed}")
            if table is None:
                table = read_table(archive, args, fafa, name, family, seed)
            values[seed], summaries[seed] = evaluate(
                args, table, lock, name, family, seed, runtime
            )
        paired(args, protocol, name, family, table["dataset"][1], values)
        all_summaries[f"{family}/{name}"] = summaries
    write_json(args.output / f"summary-{args.batch}.json", all_summaries)


if __name__ == "__main__":
    main()
