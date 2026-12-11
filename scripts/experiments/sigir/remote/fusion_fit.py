"""Fit and evaluate conjunction residuals on exported fusion packs (GPU, no repo).

    S = base + f(x[columns]),  f: MLP with a zero-initialized last layer.
Loss: mean logistic loss over (Full Positive, other) pairs of each Top-500.
Reports percent metrics per cohort (mean of the D seeds), the album cross-fit on
TRAIN and album-paired bootstrap intervals against the locked baseline.

Usage: python fusion_fit.py <packs dir> <config.json> <out.json>
Config: {"arms": {name: {"drop": [...], "keep": [...], "base": "locked"|"identity",
         "hidden": 32, "layers": 2, "steps": 300, "seeds": [0, 7, 21],
         "decay": 1e-3, "lr": 3e-3, "batch": 96, "crossfit": true}}}
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")
FOLDS = 5


def load(root, name):
    runs = []
    for seed in (0, 21):
        pack = torch.load(
            f"{root}/{name}-{seed}.pt", map_location="cpu", weights_only=False
        )
        pack["x"] = pack["x"].float()
        pack["cases"] = np.array(pack["cases"])
        pack["albums"] = np.array(pack["albums"])
        runs.append(pack)
    return runs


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
    """log P(ID | identity evidence) + beta * log P(Cond | context evidence).

    Each factor is a small MLP read through a log-sigmoid, so it saturates: once
    the identity is credible, more identity evidence stops changing the score.
    """

    def __init__(self, id_width, ctx_width, hidden, layers):
        super().__init__()

        def tower(width):
            blocks, size = [], width
            for _ in range(layers):
                blocks += [nn.Linear(size, hidden), nn.GELU()]
                size = hidden
            return nn.Sequential(*blocks, nn.Linear(size, 1))

        self.identity, self.condition = tower(id_width), tower(ctx_width)
        self.beta = nn.Parameter(torch.tensor(1.0))

    def logits(self, x_id, x_ctx):
        return self.identity(x_id)[..., 0], self.condition(x_ctx)[..., 0]

    def forward(self, x_id, x_ctx):
        a, c = self.logits(x_id, x_ctx)
        return F.logsigmoid(a) + self.beta * F.logsigmoid(c)


def fit_factorized(parts, id_cols, ctx_cols, cfg, seed):
    """parts: (x, full, same). The score replaces the base score entirely."""
    torch.manual_seed(seed)
    flat = torch.cat([x.flatten(0, 1) for x, _, _ in parts])
    stats = (flat.mean(0), flat.std(0).clamp_min(1e-6))
    model = Factorized(
        len(id_cols), len(ctx_cols), cfg.get("hidden", 32), cfg.get("layers", 2)
    ).to(DEV)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.get("lr", 3e-3), weight_decay=cfg.get("decay", 1e-3)
    )
    aux = cfg.get("aux", 1.0)
    for _ in range(cfg.get("steps", 300)):
        loss = 0.0
        for x, full, same in parts:
            pick = torch.randperm(len(x), device=DEV)[: cfg.get("batch", 96)]
            z = (x[pick] - stats[0]) / stats[1]
            a, c = model.logits(z[..., id_cols], z[..., ctx_cols])
            score = F.logsigmoid(a) + model.beta * F.logsigmoid(c)
            loss = loss + pair_loss(score, full[pick])
            if aux:
                within = same[pick]
                loss = loss + aux * F.binary_cross_entropy_with_logits(
                    a, within.float()
                )
                loss = loss + aux * F.binary_cross_entropy_with_logits(
                    c[within], full[pick][within].float()
                )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval(), stats


@torch.no_grad()
def apply_factorized(model, stats, x, id_cols, ctx_cols):
    z = (x - stats[0]) / stats[1]
    return model(z[..., id_cols], z[..., ctx_cols]).cpu()


def pair_loss(scores, full):
    """[B,500] scores and labels: mean logistic loss over (positive, other) pairs."""
    diff = scores[:, :, None] - scores[:, None, :]
    weight = (full[:, :, None] & ~full[:, None, :]).float()
    per_list = (F.softplus(-diff) * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(
        1
    )
    use = weight.sum((1, 2)) > 0
    return per_list[use].mean()


def fit(parts, columns, cfg, seed):
    """parts: list of (x, base, full) on DEV already restricted to the fit queries."""
    torch.manual_seed(seed)
    flat = torch.cat([x[..., columns].flatten(0, 1) for x, _, _ in parts])
    stats = (flat.mean(0), flat.std(0).clamp_min(1e-6))
    model = Fusion(len(columns), cfg.get("hidden", 32), cfg.get("layers", 2)).to(DEV)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.get("lr", 3e-3), weight_decay=cfg.get("decay", 1e-3)
    )
    for _ in range(cfg.get("steps", 300)):
        loss = 0.0
        for x, base, full in parts:
            pick = torch.randperm(len(x), device=DEV)[: cfg.get("batch", 96)]
            z = (x[pick][..., columns] - stats[0]) / stats[1]
            loss = loss + pair_loss(base[pick] + model(z), full[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval(), stats


@torch.no_grad()
def apply(model, stats, x, base, columns):
    return (base + model((x[..., columns] - stats[0]) / stats[1])).cpu()


def main():
    root, config, output = sys.argv[1:4]
    arms = json.load(open(config))["arms"]
    cohorts = {name: load(root, name) for name in ("train", "dev", "val")}
    names = cohorts["train"][0]["names"]
    reference = {
        n: seed_mean(runs, [r["base_locked"] for r in runs])
        for n, runs in cohorts.items()
    }
    gpu = {
        n: [
            {
                k: r[k].to(DEV)
                for k in ("x", "base_locked", "base_identity", "full", "same")
            }
            for r in runs
        ]
        for n, runs in cohorts.items()
    }
    report = {
        "baseline": {
            n: summarize(reference[n], cohorts[n][0]["cases"]) for n in cohorts
        }
    }

    def run_fit(cfg, columns, base, mask, seed):
        """Fit on the masked TRAIN queries; return a scorer of one gpu run dict."""

        def take(t):
            return t if mask is None else t[mask]

        if cfg.get("model") == "factorized":
            ids = [names.index(n) for n in cfg["id"]]
            ctx = [names.index(n) for n in cfg["ctx"]]
            model, stats = fit_factorized(
                [
                    (take(g["x"]), take(g["full"]), take(g["same"]))
                    for g in gpu["train"]
                ],
                ids,
                ctx,
                cfg,
                seed,
            )
            return lambda g: apply_factorized(model, stats, g["x"], ids, ctx)
        model, stats = fit(
            [(take(g["x"]), take(g[base]), take(g["full"])) for g in gpu["train"]],
            columns,
            cfg,
            seed,
        )
        return lambda g: apply(model, stats, g["x"], g[base], columns)

    for arm, cfg in arms.items():
        keep = cfg.get("keep") or [n for n in names if n not in cfg.get("drop", [])]
        columns = [names.index(n) for n in keep]
        base = f"base_{cfg.get('base', 'locked')}"
        entry = {"config": cfg, "features": keep, "seeds": {}}
        pooled = {n: [] for n in cohorts}
        for seed in cfg.get("seeds", [0]):
            scorer = run_fit(cfg, columns, base, None, seed)
            row = {}
            for n, runs in cohorts.items():
                scores = [scorer(g) for g in gpu[n]]
                per_query = seed_mean(runs, scores)
                pooled[n].append(per_query)
                row[n] = summarize(per_query, runs[0]["cases"])
            entry["seeds"][str(seed)] = row
        for n, runs in cohorts.items():
            mean = {k: np.mean([p[k] for p in pooled[n]], 0) for k in pooled[n][0]}
            cases, albums = runs[0]["cases"], runs[0]["albums"]
            entry[n] = summarize(mean, cases)
            entry[n]["delta_full"] = paired_ci(
                mean["full_ap"] - reference[n]["full_ap"], albums
            )
            entry[n]["delta_id_r1"] = paired_ci(
                mean["id_r1"] - reference[n]["id_r1"], albums
            )
            for case in ("DUAL", "RELATIONAL", "GROUP"):
                use = cases == case
                entry[n][f"delta_{case}"] = paired_ci(
                    (mean["full_ap"] - reference[n]["full_ap"])[use], albums[use]
                )
        if cfg.get("crossfit", True):
            train = cohorts["train"]
            albums = sorted(set(train[0]["albums"].tolist()))
            fold = np.array([albums.index(a) % FOLDS for a in train[0]["albums"]])
            held = [r[base].clone() for r in train]
            for k in range(FOLDS):
                keep_q = torch.tensor(fold != k, device=DEV)
                out_q = torch.tensor(fold == k)
                scorer = run_fit(cfg, columns, base, keep_q, cfg.get("seeds", [0])[0])
                for j, g in enumerate(gpu["train"]):
                    held[j][out_q] = scorer(g)[out_q]
            per_query = seed_mean(train, held)
            entry["train_crossfit"] = summarize(per_query, train[0]["cases"])
            entry["train_crossfit"]["delta_full"] = paired_ci(
                per_query["full_ap"] - reference["train"]["full_ap"], train[0]["albums"]
            )
        report[arm] = entry
        v, t = entry["val"], entry.get("train_crossfit", {})
        print(
            f"{arm:34s} VAL Full {v['full_map']:.2f} Mac {v['macro_full_map']:.2f} IND {v['INDIVIDUAL']:.2f}"
            f" GRP {v['GROUP']:.2f} DUAL {v['DUAL']:.2f} REL {v['RELATIONAL']:.2f} SID {v['same_id_ap']:.2f}"
            f" R1 {v['full_r1']:.2f} ID {v['id_r1']:.2f} d {v['delta_full']} | TRAINcf {t.get('full_map', 0):.2f}"
            f" {t.get('delta_full', '')} | DEV {entry['dev']['full_map']:.2f}",
            flush=True,
        )
        json.dump(report, open(output, "w"), indent=1)


if __name__ == "__main__":
    main()
