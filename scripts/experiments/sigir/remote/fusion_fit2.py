"""Fit conjunction residuals on unified packs, with a choice of fit cohorts (GPU).

    S = base + f(x[columns]),  f: MLP with a zero-initialized last layer.
Loss: mean logistic loss over (Full Positive, other) pairs of each Top-500.
An arm names its fit cohorts ("trainfull": all TRAIN queries through the frozen
D pipeline with annotated membership; "train": the 480-query pilot with predicted
grounding). Evaluation cohorts are train, dev and val; their reference is the
locked D+A4+Single score. Album cross-fitting on the fit cohorts reports the
change of the Top-500 AP against the arm's base and serves for selection.

Usage: python fusion_fit2.py <packs dir> <config.json> <out.json>
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")
EVAL = ("train", "dev", "val")
FOLDS = 5


def load(root, name):
    packs = []
    for seed in (0, 21):
        pack = torch.load(
            f"{root}/{name}-{seed}.pt", map_location="cpu", weights_only=False
        )
        pack["x"] = pack["x"].float()
        pack["cases"] = np.array(pack["cases"])
        pack["albums"] = np.array(pack["albums"])
        packs.append(pack)
    return packs


def masked_ap(order_keep, order_hit, tail_keep, tail_hit, total):
    keep = torch.cat((order_keep, tail_keep), 1).double()
    hit = torch.cat((order_hit, tail_hit), 1).double() * keep
    rank = keep.cumsum(1).clamp_min(1)
    return (hit.cumsum(1) / rank * hit).sum(1) / total.double().clamp_min(1)


def metrics(run, scores):
    order = scores.argsort(dim=1, descending=True, stable=True)
    full, same = run["full"].gather(1, order), run["same"].gather(1, order)
    ones, tail_ones = torch.ones_like(full), torch.ones_like(run["tail_full"])
    return {
        "full_ap": masked_ap(
            ones, full, tail_ones, run["tail_full"], run["total"]
        ).numpy(),
        "same_id_ap": masked_ap(
            same, full, run["tail_same"], run["tail_full"], run["total"]
        ).numpy(),
        "full_r1": full[:, 0].double().numpy(),
        "id_r1": same[:, 0].double().numpy(),
    }


def shortlist_ap(scores, full):
    """AP inside the Top-500 only (no tail): the selection metric on fit cohorts."""
    order = scores.argsort(dim=1, descending=True, stable=True)
    hit = full.gather(1, order).double()
    rank = torch.arange(1, hit.shape[1] + 1, dtype=torch.double)
    return ((hit.cumsum(1) / rank * hit).sum(1) / hit.sum(1).clamp_min(1)).numpy()


def seed_mean(runs, scores):
    rows = [metrics(r, s) for r, s in zip(runs, scores)]
    return {k: np.mean([row[k] for row in rows], 0) for k in rows[0]}


def summarize(per_query, cases):
    row = {
        "full_map": 100 * float(per_query["full_ap"].mean()),
        "same_id_ap": 100 * float(per_query["same_id_ap"].mean()),
        "full_r1": 100 * float(per_query["full_r1"].mean()),
        "id_r1": 100 * float(per_query["id_r1"].mean()),
    }
    for case in CASES:
        row[case] = 100 * float(per_query["full_ap"][cases == case].mean())
    row["macro_full_map"] = float(np.mean([row[c] for c in CASES]))
    return {k: round(v, 3) for k, v in row.items()}


def paired_ci(diff, groups, draws=8000):
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=diff)
    pick = np.random.default_rng(94).integers(0, len(counts), size=(draws, len(counts)))
    values = sums[pick].sum(1) / counts[pick].sum(1)
    low, high = np.quantile(values, (0.025, 0.975))
    return [
        round(100 * float(diff.mean()), 3),
        round(100 * float(low), 3),
        round(100 * float(high), 3),
    ]


class Fusion(nn.Module):
    def __init__(self, width, hidden, layers):
        super().__init__()
        blocks, size = [], width
        for _ in range(layers if hidden else 0):
            blocks += [nn.Linear(size, hidden), nn.GELU()]
            size = hidden
        self.net = nn.Sequential(*blocks)
        self.out = nn.Linear(size, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.net(x))[..., 0]


class Factorized(nn.Module):
    """log P(ID | identity evidence) + beta * log P(Cond | condition evidence).

    Two small towers, each read through a log-sigmoid: a factor saturates once
    its evidence is convincing, so the score is a soft conjunction of the two.
    """

    def __init__(self, id_cols, ctx_cols, hidden, layers):
        super().__init__()
        self.id_cols, self.ctx_cols = id_cols, ctx_cols

        def tower(width):
            blocks, size = [], width
            for _ in range(layers if hidden else 0):
                blocks += [nn.Linear(size, hidden), nn.GELU()]
                size = hidden
            return nn.Sequential(*blocks, nn.Linear(size, 1))

        self.identity, self.condition = tower(len(id_cols)), tower(len(ctx_cols))
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        a = self.identity(x[..., self.id_cols])[..., 0]
        c = self.condition(x[..., self.ctx_cols])[..., 0]
        return F.logsigmoid(a) + self.beta * F.logsigmoid(c)


def pair_loss(scores, full):
    diff = scores[:, :, None] - scores[:, None, :]
    weight = (full[:, :, None] & ~full[:, None, :]).float()
    per_list = (F.softplus(-diff) * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(
        1
    )
    use = weight.sum((1, 2)) > 0
    return per_list[use].mean()


def fit(parts, columns, cfg, seed):
    """parts: (x, base, full) on DEV, already restricted to the fit queries."""
    torch.manual_seed(seed)
    flat = torch.cat([x[..., columns].flatten(0, 1) for x, _, _ in parts])
    stats = (flat.mean(0), flat.std(0).clamp_min(1e-6))
    if cfg.get("model") == "factorized":
        local = {c: k for k, c in enumerate(columns)}
        model = Factorized(
            [local[c] for c in cfg["_id"]],
            [local[c] for c in cfg["_ctx"]],
            cfg.get("hidden", 32),
            cfg.get("layers", 2),
        ).to(DEV)
    else:
        model = Fusion(len(columns), cfg.get("hidden", 32), cfg.get("layers", 2)).to(
            DEV
        )
    weight = 1.0 if cfg.get("add_base", True) else 0.0
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.get("lr", 3e-3), weight_decay=cfg.get("decay", 1e-3)
    )
    for _ in range(cfg.get("steps", 300)):
        loss = 0.0
        for x, base, full in parts:
            pick = torch.randperm(len(x), device=DEV)[: cfg.get("batch", 96)]
            z = (x[pick][..., columns] - stats[0]) / stats[1]
            loss = loss + pair_loss(weight * base[pick] + model(z), full[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()

    @torch.no_grad()
    def scorer(x, base):
        return (weight * base + model((x[..., columns] - stats[0]) / stats[1])).cpu()

    return scorer


def main():
    root, config, output = sys.argv[1:4]
    arms = json.load(open(config))["arms"]
    wanted = {n for cfg in arms.values() for n in cfg.get("fit", ["trainfull"])}
    packs = {name: load(root, name) for name in sorted({*EVAL, *wanted})}
    names = packs["val"][0]["names"]
    gpu = {
        n: [
            {
                k: v.to(DEV)
                for k, v in p.items()
                if torch.is_tensor(v)
                and k in ("x", "base_d", "base_ctx", "base_locked", "full")
            }
            for p in runs
        ]
        for n, runs in packs.items()
    }
    reference = {
        n: seed_mean(packs[n], [p["base_locked"] for p in packs[n]]) for n in EVAL
    }
    report = {
        "baseline": {n: summarize(reference[n], packs[n][0]["cases"]) for n in EVAL}
    }
    for arm, cfg in arms.items():
        keep = cfg.get("keep") or [n for n in names if n not in cfg.get("drop", [])]
        if cfg.get("model") == "factorized":
            keep = list(dict.fromkeys([*cfg["id"], *cfg["ctx"]]))
            cfg["_id"] = [names.index(n) for n in cfg["id"]]
            cfg["_ctx"] = [names.index(n) for n in cfg["ctx"]]
        columns = [names.index(n) for n in keep]
        cohorts = [n for n in EVAL if n in cfg.get("eval", EVAL)]
        base = f"base_{cfg.get('base', 'ctx')}"
        fit_names = cfg.get("fit", ["trainfull"])
        parts = [(g["x"], g[base], g["full"]) for n in fit_names for g in gpu[n]]
        public = {k: v for k, v in cfg.items() if not k.startswith("_")}
        entry = {"config": public, "features": keep, "seeds": {}}
        pooled = {n: [] for n in cohorts}
        for seed in cfg.get("seeds", [0]):
            scorer = fit(parts, columns, cfg, seed)
            row = {}
            for n in cohorts:
                per_query = seed_mean(
                    packs[n], [scorer(g["x"], g[base]) for g in gpu[n]]
                )
                pooled[n].append(per_query)
                row[n] = summarize(per_query, packs[n][0]["cases"])
            entry["seeds"][str(seed)] = row
        for n in cohorts:
            mean = {k: np.mean([p[k] for p in pooled[n]], 0) for k in pooled[n][0]}
            cases, albums = packs[n][0]["cases"], packs[n][0]["albums"]
            entry[n] = summarize(mean, cases)
            for key, label in (
                ("full_ap", "delta_full"),
                ("id_r1", "delta_id_r1"),
                ("same_id_ap", "delta_same_id"),
            ):
                entry[n][label] = paired_ci(mean[key] - reference[n][key], albums)
            for case in CASES:
                use = cases == case
                entry[n][f"delta_{case}"] = paired_ci(
                    (mean["full_ap"] - reference[n]["full_ap"])[use], albums[use]
                )
        if cfg.get("crossfit", True):
            # Album folds over the first fit cohort; selection metric: Top-500 AP.
            first = fit_names[0]
            albums = packs[first][0]["albums"]
            unique = sorted(set(albums.tolist()))
            fold = np.array([unique.index(a) % FOLDS for a in albums])
            gains = np.zeros(len(albums))
            for k in range(FOLDS):
                keep_q = torch.tensor(fold != k, device=DEV)
                held = torch.tensor(fold == k)
                fold_parts = [
                    (g["x"][keep_q], g[base][keep_q], g["full"][keep_q])
                    for g in gpu[first]
                ]
                if len(fit_names) > 1:
                    fold_parts += [
                        (g["x"], g[base], g["full"])
                        for n in fit_names[1:]
                        for g in gpu[n]
                    ]
                scorer = fit(fold_parts, columns, cfg, cfg.get("seeds", [0])[0])
                for g, p in zip(gpu[first], packs[first]):
                    new = shortlist_ap(scorer(g["x"], g[base])[held], p["full"][held])
                    old = shortlist_ap(p[base][held], p["full"][held])
                    gains[fold == k] += (new - old) / len(gpu[first])
            cases = packs[first][0]["cases"]
            entry["fit_crossfit_top500_ap_delta"] = {
                "all": paired_ci(gains, albums),
                **{c: round(100 * float(gains[cases == c].mean()), 3) for c in CASES},
            }
        report[arm] = entry
        cf = entry.get("fit_crossfit_top500_ap_delta", {})
        line = f"{arm:44s} TRAIN cross-fit Top-500 AP {cf.get('all')} " + " ".join(
            f"{c[:3]} {cf.get(c)}" for c in CASES
        )
        if "val" in cohorts:
            v = entry["val"]
            line += (
                f" | VAL Full {v['full_map']:.2f} Mac {v['macro_full_map']:.2f} IND {v['INDIVIDUAL']:.2f}"
                f" GRP {v['GROUP']:.2f} DUAL {v['DUAL']:.2f} REL {v['RELATIONAL']:.2f} SID {v['same_id_ap']:.2f}"
                f" R1 {v['full_r1']:.2f} ID {v['id_r1']:.2f} d {v['delta_full']}"
            )
        print(line, flush=True)
        json.dump(report, open(output, "w"), indent=1)


if __name__ == "__main__":
    main()
