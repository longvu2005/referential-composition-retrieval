"""Tune the log-conditional scorer and pilot score-head updates on archived v11."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from objectives import COARSE, COVERAGE, Recipe, install_base
from pilot import (
    V11_BOUNDED,
    Arm,
    PilotInputs,
    archive_scores,
    check_chunks,
    evaluate,
    fit,
    load_selected,
    runtime,
    scale_for,
    scores_for,
)
from train_pilot import (
    legacy_model_cls,
    make_model,
    measurements,
    read_checkpoint,
    summary,
    write_json,
    write_rows,
)

from rcr.dataset.cases import CASE_TYPES

REQUESTED = Recipe("log_conditional", 0.12, -1.765439, 4.186147)
SEEDS = (0, 21)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recipes_for(train_scale):
    center, std = train_scale
    shapes = [(REQUESTED.center, REQUESTED.std)] + [
        (center + shift * std, std * width)
        for shift, width in product((-0.5, 0.0, 0.5), (0.75, 1.0, 1.5))
    ]
    for gain, (mu, sigma) in product((0.04, 0.08, 0.12, 0.16, 0.20, 0.24), shapes):
        yield Recipe("log_conditional", gain, mu, sigma)


def verify_requested():
    h = torch.linspace(-60, 60, 401, dtype=torch.float64)
    coverage = torch.linspace(0, 1, 401, dtype=torch.float64)
    x = (h + 1.765439) / 4.186147
    expected = 0.18 * (
        torch.log(1 - 0.8 * coverage * (-2 * x).sigmoid())
        - torch.log(1 - 0.4 * coverage)
    )
    got = REQUESTED.residual(h.float(), coverage.float())
    torch.testing.assert_close(got.double(), expected, atol=1e-7, rtol=1e-6)
    assert (REQUESTED.residual(h.float(), torch.zeros_like(got)) == 0).all()


def collect(rows, scores, h, weights, contrasts, cohort, records, metrics):
    for name in scores:
        stats, per_query = evaluate(rows, scores[name], h[name], weights, contrasts)
        metrics[name] = stats
        records.extend(dict(cohort=cohort, system=name, **r) for r in per_query)


def paired_report(records, comparisons, weights, folder, name):
    from summarize import paired_intervals, write_csv

    grouped = defaultdict(list)
    for row in records:
        grouped[row["cohort"], row["system"]].append(row)
    intervals, flips = [], []
    for cohort in sorted({key[0] for key in grouped}):
        for arm, trials, control in comparisons:
            baseline = grouped[cohort, control]
            ref = [(r["sample"], r["case"], r["album"]) for r in baseline]
            candidate = [grouped[cohort, trial] for trial in trials]
            if any(
                [(r["sample"], r["case"], r["album"]) for r in rows] != ref
                for rows in candidate
            ):
                raise ValueError("Paired comparison differs in query or album order")
            cases = np.array([c for _, c, _ in ref])
            albums = np.array([a for _, _, a in ref])
            for field in ("full_ap", "full_r1"):
                start = np.array([float(r[field]) for r in baseline])
                end = np.mean([[float(r[field]) for r in p] for p in candidate], axis=0)
                point, bounds = paired_intervals(end - start, cases, albums, weights)
                labels = ("full_map", "macro", "checkpoint", *CASE_TYPES)
                if field == "full_r1":
                    labels = ("full_r1",)
                for i, label in enumerate(labels):
                    intervals.append(
                        dict(
                            cohort=cohort,
                            system=arm,
                            control=control,
                            metric=label,
                            delta=point[i],
                            ci_low=bounds[0, i],
                            ci_high=bounds[1, i],
                        )
                    )
            for trial, rows in zip(trials, candidate, strict=True):
                for case in ("overall", *CASE_TYPES):
                    changes = Counter(
                        int(r["full_r1"]) - int(s["full_r1"])
                        for r, s in zip(rows, baseline, strict=True)
                        if case == "overall" or r["case"] == case
                    )
                    flips.append(
                        dict(
                            cohort=cohort,
                            system=trial,
                            control=control,
                            case=case,
                            corrected=changes[1],
                            damaged=changes[-1],
                            equal=changes[0],
                        )
                    )
    write_csv(folder / f"{name}_paired.csv", intervals)
    write_csv(folder / f"{name}_top1_flips.csv", flips)


def replay(packs, prior, archive, data_dir, output):
    from summarize import write_csv

    from rcr.common.data import load_rcr_data, split_fingerprint, split_samples
    from rcr.evaluation.evaluate import TopMSelectionEvaluator, selection_metrics

    verify_requested()
    output.mkdir(parents=True, exist_ok=True)
    mining = read_checkpoint(packs / "mining_expanded.pt")
    metadata = mining["provenance"]
    previous = json.loads((packs / "v11_matched-s0.json").read_text())["recipe"]
    scale = (previous["center"], previous["std"])
    checkpoint = sha256(archive / "best.pt")
    if checkpoint != metadata["checkpoint_sha256"]["v11"]:
        raise ValueError("The tuning inputs were built for a different v11 checkpoint")
    weights = read_checkpoint(packs / "shared_val.pt")["val_case_weights"]
    dev = read_checkpoint(prior / "inputs/dev.pt")
    dev_h = [r["old_h"] for r in dev]
    install_base(dev)
    grid = []
    for recipe in recipes_for(scale):
        scores = scores_for(dev, dev_h, recipe)
        orders = [s.argsort(descending=True, stable=True) for s in scores]
        stats = summary(measurements(dev, orders), weights)
        grid.append(
            dict(
                **asdict(recipe),
                checkpoint=stats["checkpoint"],
                full_map=stats["full_map"],
                full_r1=stats["full_r1"],
            )
        )
    grid.sort(key=lambda row: (-row["checkpoint"], row["gain"]))
    write_csv(output / "dev_grid.csv", grid)
    calibrated = Recipe(**{k: grid[0][k] for k in asdict(REQUESTED)})
    recipes = dict(log_requested=REQUESTED, log_calibrated=calibrated)
    lock = dict(
        recipes={name: asdict(recipe) for name, recipe in recipes.items()},
        architecture="fafa-aligned-pair-cls-v11",
        checkpoint_sha256=checkpoint,
        val_sha256=metadata["val_sha256"],
        train_sha256=metadata["train_sha256"],
        train_moments=dict(
            center=scale[0], std=scale[1], queries=metadata["train_queries"]
        ),
        selection=dict(
            cohort="dev",
            queries=len(dev),
            candidates=len(grid),
            metric="checkpoint_score",
        ),
        top_m=500,
        tau_bg=-2.0,
        pooling="subject_mean",
        binding_scale=1.0,
        coverage_weight=COVERAGE,
        fine_coarse_weight=COARSE,
        coarse_beta=1.16,
        z_support="finite_coarse_top_m",
        z_population_std=True,
        z_eps=1e-6,
        sort="stable_coarse_order",
        zero_without_coverage=True,
    )
    write_json(output / "locked_recipes.json", lock)
    print(json.dumps(dict(dev_winner=grid[0], candidates=len(grid))), flush=True)

    confirm = read_checkpoint(prior / "inputs/confirm.pt")
    if {r["album"] for r in dev} & {r["album"] for r in confirm}:
        raise ValueError("DEV and CONFIRM must have disjoint albums")
    full = read_checkpoint(packs / "val_all.pt")
    protocol = read_checkpoint(packs / "val_protocol.pt")
    saved = read_checkpoint(archive / "selected/val/rankings.pt")
    data = load_rcr_data(data_dir)
    samples = split_samples(data, "val")
    if (
        saved["sample_ids"] != [r["sample_id"] for r in samples]
        or saved["sample_ids"] != [r["sample"] for r in full]
        or split_fingerprint(data, "val") != lock["val_sha256"]
        or protocol["val_sha256"] != lock["val_sha256"]
        or saved["provenance"]["validation_sha256"] != lock["val_sha256"]
    ):
        raise ValueError("Canonical VAL, packed rows and v11 archive differ")
    for packed, archived in (
        ("binding", "binding_subject_mean"),
        ("coarse", "coarse_topm_scores"),
        ("coverage", "coverage"),
        ("old_h", "context"),
    ):
        if not torch.equal(torch.stack([r[packed] for r in full]), saved[archived]):
            raise ValueError(f"VAL replay differs from archived {archived}")
    evaluator = TopMSelectionEvaluator(samples, saved)
    by_id = {r["sample"]: r for r in full}
    for r in dev + confirm:
        expected = by_id[r["sample"]]
        if r["album"] != expected["album"] or any(
            not torch.equal(r[k], expected[k])
            for k in ("binding", "coverage", "coarse", "old_h", "full", "tail")
        ):
            raise ValueError("Pilot subset differs from the canonical VAL rows")

    configs = {
        **recipes,
        "log_v11_train_moments": Recipe("log_conditional", 0.12, *scale),
    }
    report, records = {}, []
    for cohort, rows in (("dev", dev), ("confirm", confirm), ("val", full)):
        install_base(rows)
        h = [r["old_h"] for r in rows]
        scores = {
            "base_context_off": [r["s0"] for r in rows],
            "v11_archived": archive_scores(rows, "v11"),
            "v11_bounded": scores_for(rows, h, V11_BOUNDED),
            **{name: scores_for(rows, h, recipe) for name, recipe in configs.items()},
        }
        contrasts = (
            protocol["contrasts"]
            if cohort == "val"
            else mining["contrasts"].get(cohort, [])
        )
        stats = {}
        values = {name: h for name in scores}
        values["base_context_off"] = [torch.zeros_like(v) for v in h]
        collect(
            rows,
            scores,
            values,
            weights,
            contrasts,
            cohort,
            records,
            stats,
        )
        if cohort == "val":
            for name, ranking_scores in scores.items():
                order = torch.stack(ranking_scores).argsort(
                    dim=1, descending=True, stable=True
                )
                official = selection_metrics(evaluator.evaluate(order))
                reference = stats[name]
                r1 = float(evaluator.positives.gather(1, order[:, :1]).double().mean())
                if any(
                    abs(x - y) > 2e-7
                    for x, y in (
                        (official["full_map"], reference["full_map"]),
                        (official["macro_full_map"], reference["macro"]),
                        (official["checkpoint_score"], reference["checkpoint"]),
                        (r1, reference["full_r1"]),
                    )
                ):
                    raise ValueError(f"Official VAL evaluator differs for {name}")
                reference.update(official)
        report[cohort] = dict(
            queries=len(rows), albums=len({r["album"] for r in rows}), metrics=stats
        )
    write_json(
        output / "replay.json", dict(lock=lock, cohorts=report, case_weights=weights)
    )
    write_rows(output / "replay_per_query.csv", records)
    paired_report(
        [r for r in records if r["cohort"] in ("confirm", "val")],
        [(k, [k], "v11_bounded") for k in configs]
        + [("log_calibrated", ["log_calibrated"], "log_requested")],
        weights,
        output,
        "replay",
    )


def fit_v11(inputs, output, legacy, lock, persist):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(device)
    if "L4" not in gpu or "L40" in gpu:
        raise ValueError(f"Expected NVIDIA L4, got {gpu}")
    if sha256(inputs / "v11.pt") != lock["checkpoint_sha256"]:
        raise ValueError("Modal checkpoint differs from the locked v11 archive")
    metadata = read_checkpoint(inputs / "mining_expanded.pt")
    for key in ("train_sha256", "val_sha256"):
        if metadata["provenance"][key] != lock[key]:
            raise ValueError(f"Modal inputs differ in {key}")
    data = PilotInputs(inputs, device, "confirm", metadata, expanded=True)
    ckpt = read_checkpoint(inputs / "v11.pt")
    cls = legacy_model_cls(legacy)
    cls.architecture_version = ckpt["architecture_version"]
    frozen = make_model(cls, ckpt, device, trainable="score")
    parity = check_chunks(data, frozen)
    train_h = data.rank_h(frozen, data.train)
    train_scale = scale_for(data.train, train_h)
    expected = lock["train_moments"]
    if not np.allclose(train_scale, (expected["center"], expected["std"]), atol=0.001):
        raise ValueError("The reconstructed v11 TRAIN score moments changed")
    print(
        f"Verified v11 inputs on {gpu}. Train/retrieval max H error {parity:.3g}",
        flush=True,
    )
    output.mkdir(parents=True, exist_ok=True)
    schemes = {name: Recipe(**cfg) for name, cfg in lock["recipes"].items()}
    if schemes["log_requested"] != REQUESTED:
        raise ValueError("Fine-tuning requires the exact requested formula")
    trials = [
        (
            name,
            fit(
                data,
                cls,
                ckpt,
                Arm(
                    name, mode=recipe.mode, gain=recipe.gain, trainable="score", lr=6e-5
                ),
                seed,
                (recipe.center, recipe.std),
                train_h,
                output,
                persist,
            ),
        )
        for name, recipe in schemes.items()
        for seed in SEEDS
    ]
    # Read CONFIRM scores after all epochs and recipes have been selected on DEV.
    rows = data.confirm
    archived_h = [r["old_h"] for r in rows]
    initial_h = data.rank_h(frozen, rows)
    error = torch.cat([a - b for a, b in zip(initial_h, archived_h, strict=True)]).abs()
    recovered = dict(
        mae=error.mean().item(),
        p99=error.quantile(0.99).item(),
        max=error.max().item(),
        pairs=error.numel(),
    )
    if recovered["mae"] > 0.004 or recovered["p99"] > 0.02:
        raise ValueError(f"v11 CONFIRM forward differs from archive: {recovered}")
    scores = {"v11_bounded": scores_for(rows, archived_h, V11_BOUNDED)}
    values = {"v11_bounded": archived_h}
    for name, recipe in schemes.items():
        scores[f"{name}_frozen"] = scores_for(rows, initial_h, recipe)
        values[f"{name}_frozen"] = initial_h
    selected = {}
    for name, trial in trials:
        model = load_selected(data, cls, ckpt, trial, output)
        h = data.rank_h(model, rows)
        label = f"{name}_seed{trial['seed']}"
        scores[label], values[label] = scores_for(rows, h, schemes[name]), h
        selected[label] = dict(
            recipe=name,
            seed=trial["seed"],
            epoch=trial["best"]["epoch"],
            dev_checkpoint=trial["best"]["checkpoint"],
            weight_file=trial["best"]["weight_file"],
            delta_sha256=sha256(output / trial["best"]["weight_file"]),
        )
    metrics, records = {}, []
    collect(
        rows,
        scores,
        values,
        data.weights,
        metadata["contrasts"]["confirm"],
        "confirm",
        records,
        metrics,
    )
    result = dict(
        runtime=runtime(device),
        selected=selected,
        metrics=metrics,
        lock=lock,
        recovered_v11=recovered,
        train_retrieval_h_max_error=parity,
        training_queries=len(data.train),
        confirm_queries=len(rows),
        val_case_weights=data.weights,
    )
    write_rows(output / "finetune_per_query.csv", records)
    write_json(output / "finetune.json", result)
    persist()
    return {k: result[k] for k in ("runtime", "selected")}


def summarize_finetune(output):
    result = json.loads((output / "finetune.json").read_text())
    with (output / "finetune_per_query.csv").open() as stream:
        records = list(csv.DictReader(stream))
    comparisons = []
    for name in result["lock"]["recipes"]:
        labels = [f"{name}_seed{seed}" for seed in SEEDS]
        comparisons.extend(
            [
                (f"{name}_mean", labels, f"{name}_frozen"),
                (f"{name}_mean", labels, "v11_bounded"),
            ]
        )
    paired_report(records, comparisons, result["val_case_weights"], output, "finetune")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--packs", type=Path, default=Path("runs/context-v12-l4"))
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--v11-run", type=Path)
    parser.add_argument("--data", type=Path, default=Path("dataset/data/final"))
    parser.add_argument("--summarize-finetune", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.summarize_finetune:
        summarize_finetune(args.output)
    else:
        if not args.prior or not args.v11_run:
            parser.error("replay requires --prior and --v11-run")
        replay(args.packs, args.prior, args.v11_run, args.data, args.output)
