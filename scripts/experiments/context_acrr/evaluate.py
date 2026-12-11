"""Calibrate on TRAIN and evaluate frozen shortlists with the RCR evaluator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rcr.common.data import load_rcr_data
from rcr.common.io import sha256_file, write_json
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import TopMSelectionEvaluator, selection_metrics
from rcr.proposed.ranking import rerank_topm
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    paired_ci,
    shortlist_masks,
)

READOUTS = ("residual", "selection", "role", "bound", "unbound")
GAINS = (0.0, 0.36, 0.72, 1.44, 2.88)


def from_scores(path, baseline, output):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if (
        payload["baseline_sha256"] != sha256_file(baseline)
        or payload["sample_ids"] != output["sample_ids"]
        or payload["scores"].shape[:2] != output["coarse_topm"].shape
    ):
        raise ValueError("ACRR readings do not match the ordered frozen shortlist")
    values = dict(zip(payload["columns"], payload["scores"].unbind(-1), strict=True))
    values["residual"] = values["bound"] - values["unbound"]
    return values, payload


def features(output):
    # Caption cosine belongs to the condition model exactly once.
    coarse_id, caption, coverage, matched = output["components"].unbind(-1)
    identity = torch.stack((coarse_id, coverage, matched, output["confidence"]), dim=-1)
    return identity, caption


def fit_logistic(values, labels):
    values, labels = values.double(), labels.double()
    center = values.mean(0)
    scale = values.std(0, unbiased=False).clamp_min(0.02)
    x = (values - center) / scale
    w = torch.zeros(x.shape[-1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    solver = torch.optim.LBFGS([w, bias], max_iter=45, line_search_fn="strong_wolfe")

    def closure():
        solver.zero_grad()
        loss = (
            F.binary_cross_entropy_with_logits(x @ w + bias, labels)
            + 0.003 * w.square().sum()
        )
        loss.backward()
        return loss

    solver.step(closure)
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "weights": w.detach().tolist(),
        "bias": float(bias.detach()),
    }


def logit(values, fitted):
    center, scale, weights = [
        values.new_tensor(fitted[key]) for key in ("center", "scale", "weights")
    ]
    return ((values - center) / scale) @ weights + fitted["bias"]


def role_observations(output, plan, same):
    """Observe role correctness on TRAIN when the selected person union is correct."""
    if plan["audit"]["split"] != "train" or output["provenance"]["split"] != "train":
        raise ValueError("role calibration requires TRAIN assignments")
    by_query = {row["qid"]: row for row in plan["queries"]}
    indices, labels = [], []
    for i, qid in enumerate(output["sample_ids"]):
        row = by_query[qid]
        if len(row["expected"]) < 2:
            continue
        owners = output["membership"][i, : len(row["expected"])].gt(0)
        if not owners.any(-1).all():
            continue
        known = {
            image: [set(part) - {-1} for part in slots]
            for image, _, slots in row["records"]
        }
        for j in same[i].nonzero().flatten().tolist():
            image = output["gallery_ids"][output["coarse_topm"][i, j]]
            truth = known.get(image)
            if truth is None or not all(truth):
                continue
            slots = output["matched_indices"][i, j]
            chosen = [set(slots[part].tolist()) - {-1} for part in owners]
            if not all(chosen) or set.union(*chosen) != set.union(*truth):
                continue
            indices.append((i, j))
            labels.append(chosen == truth)
    return torch.tensor(indices, dtype=torch.long).reshape(-1, 2), torch.tensor(
        labels, dtype=torch.bool
    )


def posterior_residual(readings, identity, fitted):
    probability = logit(identity, fitted).sigmoid()
    return readings["selection"] + probability * readings["role"]


def replace_native(output, readings, baseline, caption):
    weight = output["score_config"]["recipe"]["fine_weights"][1]
    return baseline + weight * (readings["native_z"] - caption)


def calibrate(samples, output, readings, full, same, train_plan=None):
    evaluator = TopMSelectionEvaluator(samples, output)
    x, caption = features(output)
    posterior = fit_logistic(x.flatten(0, 1), same.flatten())
    gated = logit(x, posterior).sigmoid()
    condition = torch.stack((caption, readings["residual"]), dim=-1)
    conditional = fit_logistic(condition[same], full[same])
    native_only = fit_logistic(caption[same][:, None], full[same])
    native = context_off(output)
    candidates = {name: readings[name] for name in READOUTS}
    role_posterior = None
    if train_plan is not None:
        observations, correct = role_observations(output, train_plan, same)
        if correct.numel() and bool(correct.any()) and bool((~correct).any()):
            qi, ci = observations.T
            role_posterior = fit_logistic(x[qi, ci], correct)
            role_posterior.update(
                {
                    "n": correct.numel(),
                    "correct": int(correct.sum()),
                    "queries": len(qi.unique()),
                }
            )
            candidates["posterior-residual"] = posterior_residual(
                readings, x, role_posterior
            )
    arms = {}
    for name, value in candidates.items():
        center = float(value.median()) if name in {"bound", "unbound"} else 0.0
        scale = max(float((value - center).abs().quantile(0.90)), 0.025)
        contribution = ((value - center) / scale).tanh()
        modes = [
            ("replace", native, torch.ones_like(gated)),
            ("gated", native, gated),
            ("add-a4", output["final_scores"], gated),
        ]
        if name in {"residual", "posterior-residual"} and "native_z" in readings:
            modes.append(
                (
                    "original-gated",
                    replace_native(output, readings, native, caption),
                    gated,
                )
            )
        for mode, base, gate in modes:
            trials = []
            for gain in GAINS:
                order = (base + gain * gate * contribution).argsort(
                    descending=True, stable=True
                )
                score = selection_metrics(evaluator.evaluate(order))["checkpoint_score"]
                trials.append({"gain": gain, "train_checkpoint_score": score})
            best = max(trials, key=lambda row: row["train_checkpoint_score"])
            arms[f"{name}/{mode}"] = {
                "center": center,
                "scale": scale,
                "gain": best["gain"],
                "train_grid": trials,
            }
    return {
        "identity_posterior": posterior,
        "conditional": conditional,
        "role_posterior": role_posterior,
        "native_conditional": native_only,
        "readouts": arms,
    }


def context_off(output):
    recipe = output["score_config"]["recipe"]
    return output["base_scores"] + recipe["identity_weight"] * output["confidence"]


def probabilities(values, labels):
    values, labels = values.float(), labels.float()
    if not len(values):
        return None
    buckets = torch.bucketize(values, torch.linspace(0.1, 0.9, 9))
    count = torch.bincount(buckets, minlength=10)
    bias = torch.bincount(buckets, weights=values - labels, minlength=10)
    return {
        "brier": float((values - labels).square().mean()),
        "nll": float(F.binary_cross_entropy(values.clamp(1e-6, 1 - 1e-6), labels)),
        "ece_10": float(bias.abs().sum() / len(values)),
        "bin_counts": count.tolist(),
    }


def channels(output, readings, recipe):
    native = context_off(output)
    x, caption = features(output)
    log_id = F.logsigmoid(logit(x, recipe["identity_posterior"]))
    cond = logit(
        torch.stack((caption, readings["residual"]), dim=-1), recipe["conditional"]
    )
    cond_native = logit(caption[..., None], recipe["native_conditional"])
    if recipe.get("role_posterior") is not None:
        readings = {
            **readings,
            "posterior-residual": posterior_residual(
                readings, x, recipe["role_posterior"]
            ),
        }
    outputs = {
        "D+A4": output["final_scores"],
        "D+confidence native": native,
        "probability native": log_id + F.logsigmoid(cond_native),
        "probability residual": log_id + F.logsigmoid(cond),
    }
    if "native_z" in readings:
        outputs["D+confidence original native"] = replace_native(
            output, readings, native, caption
        )
    for name, cfg in recipe["readouts"].items():
        field, mode = name.split("/")
        h = ((readings[field] - cfg["center"]) / cfg["scale"]).tanh()
        gate = 1 if mode == "replace" else log_id.exp()
        if mode == "add-a4":
            base = outputs["D+A4"]
        elif mode == "original-gated":
            base = outputs["D+confidence original native"]
        else:
            base = native
        outputs[name] = base + cfg["gain"] * gate * h
        if name == "residual/gated" and "native_z" in readings:
            outputs["original native + gated residual"] = (
                outputs["D+confidence original native"] + cfg["gain"] * gate * h
            )
    return outputs, (log_id, cond_native, cond)


def run_metrics(data, output, samples, values, label_cache):
    rankings = rerank_topm(
        output["coarse_rankings"], output["coarse_topm"], values
    ).int()
    result = measure(data, samples, {**output, "rankings": rankings}, label_cache)
    return result, rankings


def macro_paired_ci(differences, cases, groups, draws=8000):
    _, group_index = np.unique(groups, return_inverse=True)
    _, case_index = np.unique(cases, return_inverse=True)
    shape = (group_index.max() + 1, case_index.max() + 1)
    n_groups, n_cases = shape
    cells = group_index * n_cases + case_index
    count = np.bincount(cells, minlength=n_groups * n_cases).reshape(shape)
    values = np.bincount(cells, weights=differences, minlength=count.size).reshape(
        shape
    )
    resampled = np.random.default_rng(94).integers(n_groups, size=(draws, n_groups))
    draw_counts = count[resampled].sum(1)
    valid = (draw_counts > 0).all(1)
    means = (values[resampled[valid]].sum(1) / draw_counts[valid]).mean(1)
    return {
        "mean": float((values.sum(0) / count.sum(0)).mean()),
        "ci95": np.quantile(means, (0.025, 0.975)).tolist() if len(means) else None,
        "queries": len(differences),
        "album_components": int(n_groups),
        "draws": int(valid.sum()),
    }


def compare(candidate, base, samples, groups=None):
    if groups is None:
        groups = album_components(samples)
    result = {}
    for field in ("full_ap", "full_r1", "id_r1", "same_id_ap"):
        a = np.asarray([row[field] for row in candidate["per_query"]])
        b = np.asarray([row[field] for row in base["per_query"]])
        result[field] = paired_ci(a - b, groups)
        if field == "full_ap":
            cases = np.asarray([s["case_type"] for s in samples])
            result["macro_full_ap"] = macro_paired_ci(a - b, cases, groups)
            for case in np.unique(cases):
                v = cases == case
                result[case] = paired_ci((a - b)[v], groups[v])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "train-data",
        "train-baseline",
        "train-readings",
        "data",
        "baseline",
        "readings",
        "output",
    ):
        cli.add_argument(f"--{name}", type=Path, required=not name.startswith("train-"))
    cli.add_argument("--screen", action="store_true")
    cli.add_argument("--arm", action="append")
    cli.add_argument(
        "--save-arm",
        action="append",
        help="Keep full rankings for these arms and metrics for all evaluated arms",
    )
    cli.add_argument("--locked-recipe", type=Path)
    cli.add_argument(
        "--train-plan",
        type=Path,
        help="Fit calibrated uncertainty about the role allocation",
    )
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.locked_recipe:
        recipe = json.loads(args.locked_recipe.read_text())
    else:
        if not all((args.train_data, args.train_baseline, args.train_readings)):
            cli.error("supply either a locked recipe or all TRAIN calibration inputs")
        train_data = load_rcr_data(args.train_data)
        train, _, train_samples = load_artifact(args.train_baseline, train_data)
        if train["provenance"]["split"] != "train":
            raise ValueError("calibration must use TRAIN")
        train_readings, train_meta = from_scores(
            args.train_readings, args.train_baseline, train
        )
        labels = shortlist_masks(train, *label_sets(train_data, train, train_samples))
        plan = (
            torch.load(args.train_plan, weights_only=True) if args.train_plan else None
        )
        recipe = calibrate(
            train_samples, train, train_readings, *labels, train_plan=plan
        )
        recipe["source"] = {
            "train_baseline": sha256_file(args.train_baseline),
            "train_readings": sha256_file(args.train_readings),
            "model_sha256": train_meta["checkpoint_sha256"],
            **(
                {"training_plan": sha256_file(args.train_plan)}
                if args.train_plan
                else {}
            ),
        }
    data = load_rcr_data(args.data)
    output, saved, samples = load_artifact(args.baseline, data)
    if output["provenance"]["split"] != "val":
        raise ValueError(
            "this campaign evaluates only VAL or its archived pilot cohorts"
        )
    readings, meta = from_scores(args.readings, args.baseline, output)
    if recipe["source"]["model_sha256"] != meta["checkpoint_sha256"]:
        raise ValueError("locked TRAIN calibration belongs to another ACRR checkpoint")
    values, (log_id, cond_native, cond) = channels(output, readings, recipe)
    if args.arm:
        values = {name: values[name] for name in ("D+A4", *args.arm)}
    label_cache = label_sets(data, output, samples)
    full, same = shortlist_masks(output, *label_cache)
    metrics, rankings = {}, {}
    retained = set(args.save_arm or values)
    if retained - values.keys():
        cli.error("--save-arm includes an arm that will not be evaluated")
    if args.screen:
        evaluator = TopMSelectionEvaluator(samples, output)
        for key, values_ in values.items():
            order = values_.argsort(descending=True, stable=True)
            metrics[key] = selection_metrics(evaluator.evaluate(order))
    else:
        for key, values_ in values.items():
            metrics[key], rank = run_metrics(
                data, output, samples, values_, label_cache
            )
            if key == "D+A4" and not torch.equal(output["rankings"], rank):
                raise ValueError("D+A4 replay changed ranking")
            if key in retained:
                rankings[key] = rank
        if selection_metrics(metrics["D+A4"]) != selection_metrics(saved):
            raise ValueError("D+A4 replay changed the evaluator metrics")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "calibration.json", recipe)
    write_json(args.output / "metrics.json", metrics)
    write_json(
        args.output / "run.json",
        {
            "split": "val",
            "baseline": output["provenance"],
            "parameters": meta["parameters"],
            "readout_runtime": meta["runtime"],
            "sample_ids": output["sample_ids"],
            "baseline_sha256": sha256_file(args.baseline),
            "readings_sha256": sha256_file(args.readings),
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "evaluator_sha256": sha256_file(Path(__file__)),
            "probability_calibration": {
                "identity": probabilities(log_id.exp().flatten(), same.flatten()),
                "conditional_native": probabilities(
                    cond_native.sigmoid()[same], full[same]
                ),
                "conditional_residual": probabilities(cond.sigmoid()[same], full[same]),
                "full_native": probabilities(
                    (log_id + F.logsigmoid(cond_native)).exp().flatten(), full.flatten()
                ),
                "full_residual": probabilities(
                    (log_id + F.logsigmoid(cond)).exp().flatten(), full.flatten()
                ),
            },
        },
    )
    if rankings:
        save_torch(
            {
                "sample_ids": output["sample_ids"],
                "gallery_ids": output["gallery_ids"],
                "rankings": rankings,
            },
            args.output / "rankings.pt",
        )
    if not args.screen:
        write_json(
            args.output / "paired.json",
            {key: compare(m, metrics["D+A4"], samples) for key, m in metrics.items()},
        )
    for key, row in metrics.items():
        print(key, row if args.screen else selection_metrics(row), flush=True)


if __name__ == "__main__":
    main()
