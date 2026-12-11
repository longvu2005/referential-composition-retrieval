"""E003: learned conjunction of identity and condition evidence.

The locked score adds identity and context terms. A Full Positive needs both the
right people and the condition, so the experiment learns a residual
    S = S_locked + f(x)
over frozen per-candidate evidence x (identity, caption, Single and pair context
readings, support flags) with a small MLP whose last layer starts at zero, so
training starts exactly at the locked baseline. The loss is the mean logistic
loss over (Full Positive, other) pairs of each Top-500.

Arms: fit on TRAIN 480 (album cross-fit reported) and read DEV and VAL; and a
diagnostic album-wise cross-validation inside canonical VAL that bounds what
these features allow (never used for selection).

Usage: python -m scripts.experiments.sigir.e003_fusion [hidden] [steps]
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scripts.experiments.sigir.base import (
    OUT,
    compare,
    seed_mean,
    single_recipe,
    summarize,
)
from scripts.experiments.sigir.e002_pair_sets import evidence
from scripts.experiments.sigir.setread import load

FOLDS = 5
NAMES = (
    "z_coarse",
    "z_caption",
    "coverage",
    "z_match",
    "matched",
    "minimum",
    "confidence",
    "a4_readout",
    "single_arg",
    "single_support",
    "single_fallback",
    "pair_arg",
    "pair_support",
    "pair_query",
    "people",
)


def features(run):
    out, sets, recipe = run.output, run.sets, single_recipe()
    comp = out["components"]
    r = run.readings
    bound = recipe["body_weight"] * r.bound + recipe["scene_weight"] * r.scene
    unbound = recipe["body_weight"] * r.unbound + recipe["scene_weight"] * r.scene
    center = (
        unbound.masked_fill(~r.support, float("nan")).nanmedian(1).values.nan_to_num(0)
    )
    single_query = r.support.any(1, keepdim=True)
    arg = ((bound - center[:, None]) / recipe["tau"]).masked_fill(~r.support, 0.0)
    fb = recipe["fallback"]
    free = ~r.support & single_query
    imputed = (fb["a"] + fb["b"] * r.mean_body - center[:, None]) / recipe["tau"]
    h, hu, support, pair = evidence(run)
    pcenter = hu.masked_fill(~support, float("nan")).nanmedian(1).values.nan_to_num(0)
    parg = ((h - pcenter[:, None]) / recipe["tau"]).masked_fill(~pair[:, None], 0.0)
    rows = (
        comp[..., 0],
        comp[..., 1],
        comp[..., 2],
        comp[..., 3],
        out["matched_identity"],
        out["minimum_similarity"].clamp(-1, 1),
        out["confidence"],
        out["context_readout"],
        arg,
        r.support.float(),
        imputed.masked_fill(~free, 0.0),
        parg,
        support.float(),
        pair[:, None].expand_as(arg).float(),
        sets["people"].float().log1p(),
    )
    return torch.stack(rows, -1).float()


MODES = {
    "full": (),
    "no_a4": ("a4_readout", "confidence"),
    "no_pair_sets": ("pair_arg", "pair_support"),
    "no_context": (
        "a4_readout",
        "single_arg",
        "single_support",
        "single_fallback",
        "pair_arg",
        "pair_support",
    ),
    "no_identity": (
        "z_coarse",
        "coverage",
        "z_match",
        "matched",
        "minimum",
        "confidence",
    ),
    "unified": ("a4_readout", "confidence", "pair_query"),
}


def select(x, mode):
    """Drop the columns of an ablation; "unified" also merges Single and pair readings."""
    keep = [k for k, name in enumerate(NAMES) if name not in MODES[mode]]
    if mode == "unified":
        x = x.clone()
        i, j = NAMES.index("single_arg"), NAMES.index("pair_arg")
        x[..., i] = x[..., i] + x[..., j]
        i2, j2 = NAMES.index("single_support"), NAMES.index("pair_support")
        x[..., i2] = x[..., i2] + x[..., j2]
        keep = [k for k in keep if k not in (j, j2)]
    return x[..., keep]


class Fusion(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(
                nn.Linear(width, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
            )
            self.out = nn.Linear(hidden, 1)
        else:
            self.net, self.out = nn.Identity(), nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.net(x))[..., 0]


def pair_loss(scores, full):
    """Mean logistic loss over (positive, other) pairs of each list."""
    total, count = 0.0, 0
    for s, y in zip(scores, full, strict=True):
        if y.any() and not y.all():
            total = total + F.softplus(-(s[y][:, None] - s[~y][None, :])).mean()
            count += 1
    return total / max(count, 1)


def fit(xs, bases, fulls, stats, hidden, steps, seed=0):
    torch.manual_seed(seed)
    model = Fusion(xs[0].shape[-1], hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    mean, std = stats
    for _ in range(steps):
        loss = 0.0
        for x, base, full in zip(xs, bases, fulls, strict=True):
            pick = torch.randperm(len(x))[:96]
            scores = base[pick] + model((x[pick] - mean) / std)
            loss = loss + pair_loss(scores, full[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def apply(model, x, base, stats):
    with torch.no_grad():
        return base + model((x - stats[0]) / stats[1])


def row(runs, scores, reference):
    per_query = seed_mean(runs, scores)
    out = {k: round(v, 3) for k, v in summarize(per_query, runs[0].cases).items()}
    out["delta_full"] = compare(runs, per_query, reference)
    out["delta_id_r1"] = compare(runs, per_query, reference, "id_r1")
    return out, per_query


def crossfit(runs, xs, hidden, steps, reference):
    albums = sorted(set(runs[0].albums.tolist()))
    fold = np.array([albums.index(a) % FOLDS for a in runs[0].albums])
    held = [r.research_base.clone() for r in runs]
    for k in range(FOLDS):
        keep, out = torch.tensor(fold != k), torch.tensor(fold == k)
        flat = torch.cat([x[keep].flatten(0, 1) for x in xs])
        stats = (flat.mean(0), flat.std(0).clamp_min(1e-6))
        model = fit(
            [x[keep] for x in xs],
            [r.research_base[keep] for r in runs],
            [r.full[keep] for r in runs],
            stats,
            hidden,
            steps,
        )
        for j, run in enumerate(runs):
            held[j][out] = apply(model, xs[j][out], run.research_base[out], stats)
    return row(runs, held, reference)[0]


def main():
    hidden = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    mode = sys.argv[3] if len(sys.argv) > 3 else "full"
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    cohorts = {name: load(name) for name in ("train", "dev", "val")}
    xs = {n: [select(features(r), mode) for r in runs] for n, runs in cohorts.items()}
    reference = {
        n: seed_mean(runs, [r.research_base for r in runs])
        for n, runs in cohorts.items()
    }
    report = {
        "hidden": hidden,
        "steps": steps,
        "mode": mode,
        "seed": seed,
        "features": NAMES,
    }
    tag = f"{mode}-h{hidden}-s{steps}-seed{seed}"

    def show(label, r):
        print(f"{tag} {label:22s}", json.dumps(r), flush=True)

    train = cohorts["train"]
    flat = torch.cat([x.flatten(0, 1) for x in xs["train"]])
    stats = (flat.mean(0), flat.std(0).clamp_min(1e-6))
    model = fit(
        xs["train"],
        [r.research_base for r in train],
        [r.full for r in train],
        stats,
        hidden,
        steps,
        seed,
    )
    for name, runs in cohorts.items():
        scores = [
            apply(model, x, r.research_base, stats)
            for x, r in zip(xs[name], runs, strict=True)
        ]
        report[name] = row(runs, scores, reference[name])[0]
        show(f"fit TRAIN -> {name}", report[name])
    if seed == 0:
        report["train_crossfit"] = crossfit(
            train, xs["train"], hidden, steps, reference["train"]
        )
        show("TRAIN album cross-fit", report["train_crossfit"])
    if mode == "full" and seed == 0:
        report["val_crossval_diagnostic"] = crossfit(
            cohorts["val"], xs["val"], hidden, steps, reference["val"]
        )
        show("VAL album CV (diag)", report["val_crossval_diagnostic"])
    (OUT / "e003").mkdir(exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "stats": stats, "mode": mode},
        OUT / f"e003/fusion-{tag}.pt",
    )
    (OUT / f"e003/results-{tag}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
