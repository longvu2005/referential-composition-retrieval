"""Cross-fit the same ranker with two negative distributions and two inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

try:
    from . import e011_binding_control as experiment
except ImportError:
    import e011_binding_control as experiment


def balanced_pair_loss(scores, full, same):
    query, positive = full.nonzero(as_tuple=True)
    delta = scores[query, positive, None] - scores[query]
    loss = F.softplus(-delta)
    groups = torch.stack((same & ~full, ~same & ~full), dim=-1)
    totals = (loss[..., None] * groups[query]).sum(1)
    counts = groups.sum(1) * full.sum(1, keepdim=True)
    per_group = scores.new_zeros((len(scores), 2)).index_add(0, query, totals)
    active = (counts > 0).sum(-1)
    per_query = (per_group / counts.clamp_min(1)).sum(-1) / active.clamp_min(1)
    return per_query.sum() / (active > 0).sum().clamp_min(1)


@torch.no_grad()
def metrics(run, scores):
    order = scores.argsort(dim=-1, descending=True, stable=True)
    hit = run["full"].gather(1, order)
    same = run["same"].gather(1, order)
    cumulative = hit.cumsum(-1)
    rank = torch.arange(1, order.shape[-1] + 1, device=order.device)
    total = hit.sum(-1).clamp_min(1)
    return {
        "shortlist_full_ap": ((cumulative / rank * hit).sum(-1) / total).cpu().numpy(),
        "shortlist_same_id_ap": (
            (cumulative / same.cumsum(-1).clamp_min(1) * hit).sum(-1) / total
        )
        .cpu()
        .numpy(),
        "full_r1": hit[:, 0].cpu().numpy(),
        "id_r1": same[:, 0].cpu().numpy(),
    }


def fit(runs, fold, include_a4, balanced, steps, device):
    torch.manual_seed(0)
    rng = torch.Generator(device=device).manual_seed(0)
    model = experiment.evaluation.Fusion(len(experiment.person_fit.U14) + 1, 32, 2).to(
        device
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    keep = (~fold).nonzero().flatten()
    samples = torch.cat([r["x"][keep].flatten(0, 1) for r in runs])
    stdev, mean = torch.std_mean(samples, dim=0)
    del samples
    stdev = stdev.clamp_min(1e-6)

    def read(run, take):
        x = (run["x"][take] - mean) / stdev
        if not include_a4:
            x[..., -1] = 0
        return run["base"][take] + model(x)

    for _ in range(steps):
        loss = 0.0
        for run in runs:
            take = keep[
                torch.randperm(len(keep), device=device, generator=rng)[
                    : experiment.BATCH
                ]
            ]
            scores = read(run, take)
            full = run["full"][take]
            part = (
                balanced_pair_loss(scores, full, run["same"][take])
                if balanced
                else experiment.positive_pair_loss(scores, full)
            )
            loss = loss + part
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if not bool(torch.isfinite(loss)):
        raise ValueError("The ranking fit diverged")
    with torch.no_grad():
        held = fold.nonzero().flatten()
        return [
            torch.cat([read(run, take) for take in held.split(128)]) for run in runs
        ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("packs", "a4", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=1000)
    args = cli.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(3)
    packs = experiment.evaluation.load(args.packs, "trainpg3")
    runs = []
    for seed, pack in zip((0, 21), packs, strict=True):
        a4 = torch.load(args.a4 / f"a4-{seed}.pt", weights_only=True)
        index = [pack["names"].index(name) for name in experiment.person_fit.U14]
        if a4.shape != pack["base_d"].shape or (pack["full"] & ~pack["same"]).any():
            raise ValueError("Unexpected ranking order or inconsistent labels")
        runs.append(
            {
                "x": torch.cat((pack["x"][..., index], a4[..., None]), -1).to(device),
                "base": pack["base_d"].to(device),
                **{k: pack[k].to(device) for k in ("full", "same")},
            }
        )
    albums, cases = packs[0]["albums"], packs[0]["cases"]
    if not np.array_equal(albums, packs[1]["albums"]) or not np.array_equal(
        cases, packs[1]["cases"]
    ):
        raise ValueError("D seeds have different TRAIN cohort order")
    _, inverse = np.unique(albums, return_inverse=True)
    fold_id = torch.from_numpy(inverse % experiment.FOLDS).to(device)

    def average(seed_scores):
        rows = [metrics(run, s) for run, s in zip(runs, seed_scores, strict=True)]
        return {key: np.mean([r[key] for r in rows], axis=0) for key in rows[0]}

    arms = {"S_D": average([r["base"] for r in runs])}
    report = {
        "train_queries": len(albums),
        "steps": args.steps,
        "D_seeds": [0, 21],
        "fit_seed": 0,
        "device": str(device),
        "torch": torch.__version__,
        "arms": {},
    }
    masks = {
        "all": np.ones(len(albums), dtype=bool),
        **{k: cases == k for k in experiment.evaluation.CASES},
    }

    def summarize(values):
        return {
            c: {
                key: round(100 * float(value[mask].mean()), 3)
                for key, value in values.items()
            }
            for c, mask in masks.items()
        }

    def paired(delta):
        return {
            c: {
                key: experiment.evaluation.paired_ci(
                    value[mask].astype(np.float64), albums[mask]
                )
                for key, value in delta.items()
            }
            for c, mask in masks.items()
        }

    report["arms"]["S_D"] = summarize(arms["S_D"])
    for a4, balanced, name in (
        (False, False, "base"),
        (False, True, "balanced"),
        (True, False, "a4"),
        (True, True, "a4_and_balanced"),
    ):
        scores = [torch.empty_like(run["base"]) for run in runs]
        for fold in range(experiment.FOLDS):
            held = fold_id == fold
            for out, score in zip(
                scores, fit(runs, held, a4, balanced, args.steps, device), strict=True
            ):
                out[held] = score
            print(f"{name} TRAIN fold {fold + 1}/{experiment.FOLDS}", flush=True)
        arms[name] = average(scores)
        report["arms"][name] = summarize(arms[name])
        experiment.write_report(args.output, report)
    report["paired_pp"] = {}
    for a, b in (
        ("balanced", "base"),
        ("a4", "base"),
        ("a4_and_balanced", "base"),
        ("a4_and_balanced", "a4"),
        ("a4_and_balanced", "balanced"),
    ):
        report["paired_pp"][f"{a} - {b}"] = paired(
            {key: arms[a][key] - arms[b][key] for key in arms[a]}
        )
    report["paired_pp"]["factorial interaction"] = paired(
        {
            key: arms["a4_and_balanced"][key]
            - arms["a4"][key]
            - arms["balanced"][key]
            + arms["base"][key]
            for key in arms["base"]
        }
    )
    experiment.write_report(args.output, report)


if __name__ == "__main__":
    main()
