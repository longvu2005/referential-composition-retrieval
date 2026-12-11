"""E001: identity-conditioned context. Gate context boosts by P(ID | q, I).

The locked score adds the context readout to every supported candidate:
    S = S_D + 0.48 g + 1.44 g R_A4 + 2.88 R_S.
The label oracle shows that boosts given to wrong-identity candidates are the
main loss. This experiment replaces the boost by its expectation under a
calibrated identity posterior p(q, I) fitted on TRAIN 480 from frozen identity
evidence only (no caption, no context):
    S = S_D + 0.48 g + pair(p) + 2.88 (p^gamma R_S+ + R_S-)
with three pair forms: "locked" (1.44 g R_A4), "boost" (1.44 g (p^gamma R+ + R-))
and "replace" (1.44 (p^gamma R+ + g R-)).
gamma is chosen on TRAIN 480 by Full mAP with album cross-fitting; DEV 128 and
canonical VAL are then read once per form.

Usage: python -m scripts.experiments.sigir.identity_gate
"""

import json

import numpy as np
import torch
import torch.nn.functional as F

from scripts.experiments.sigir.base import (
    OUT,
    compare,
    deficit,
    pilot_runs,
    seed_mean,
    summarize,
    val_runs,
)
from scripts.experiments.sigir.ledger import record

FEATURES = (
    "z_coarse",
    "coverage",
    "z_match",
    "matched",
    "minimum",
    "rel_coarse",
    "rel_match",
    "people",
)
GAMMAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
FORMS = ("locked", "boost", "replace")
FOLDS = 5


def features(run):
    out = run.output
    comp = out["components"]
    linked = out["matched_indices"].ge(0).sum(-1).float()
    owned = out["membership"].gt(0).any(1).sum(-1).float()[:, None]
    rows = (
        comp[..., 0],
        comp[..., 2],
        comp[..., 3],
        out["matched_identity"],
        out["minimum_similarity"].clamp(-1, 1),
        comp[..., 0] - comp[..., 0].amax(1, keepdim=True),
        out["matched_identity"] - out["matched_identity"].amax(1, keepdim=True),
        linked / owned.clamp_min(1),
    )
    return torch.stack(rows, -1).float()


def auc(score, label):
    order = score.argsort()
    rank = torch.empty_like(order, dtype=torch.double)
    rank[order] = torch.arange(1, len(score) + 1, dtype=torch.double)
    pos = label.sum().double()
    return float((rank[label].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos)))


def fit_posterior(xs, ys, decay=1e-3):
    x, y = torch.cat(xs), torch.cat(ys).float()
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    z = torch.cat(((x - mean) / std, torch.ones(len(x), 1)), -1)
    w = torch.zeros(z.shape[1], requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = (
            F.binary_cross_entropy_with_logits(z @ w, y) + decay * w[:-1].square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return {"mean": mean, "std": std, "w": w.detach()}


def posterior(model, x):
    z = (x - model["mean"]) / model["std"]
    return torch.sigmoid(z @ model["w"][:-1] + model["w"][-1])


def scores(run, p, gamma, form):
    out = run.output
    recipe = out["score_config"]["recipe"]
    gate = p.pow(gamma) if gamma else torch.ones_like(p)
    g, r = out["confidence"], out["context_readout"]
    identity = out["base_scores"] + recipe["identity_weight"] * g
    weight = recipe["context_weight"]
    if form == "locked":
        pair = weight * g * r
    elif form == "boost":
        pair = weight * g * (gate * r.clamp_min(0) + r.clamp_max(0))
    else:
        pair = weight * (gate * r.clamp_min(0) + g * r.clamp_max(0))
    single = gate * run.single.clamp_min(0) + run.single.clamp_max(0)
    return identity + pair + single


def table(runs, ps, gamma, form, reference):
    per_query = seed_mean(
        runs, [scores(r, p, gamma, form) for r, p in zip(runs, ps, strict=True)]
    )
    row = summarize(per_query, runs[0].cases)
    row["delta_full"] = compare(runs, per_query, reference)
    row["delta_id_r1"] = compare(runs, per_query, reference, "id_r1")
    return row, per_query


def main():
    cohorts = {
        "train": pilot_runs("train"),
        "dev": pilot_runs("dev"),
        "val": val_runs(),
    }
    train = cohorts["train"]
    xs = {name: [features(r) for r in runs] for name, runs in cohorts.items()}
    model = fit_posterior(
        [x.flatten(0, 1) for x in xs["train"]], [r.same.flatten() for r in train]
    )
    report = {
        "posterior": {
            "features": FEATURES,
            "weights": [round(float(v), 4) for v in model["w"]],
            "auc": {},
        },
        "forms": {},
    }
    ps = {name: [posterior(model, x) for x in rows] for name, rows in xs.items()}
    for name, runs in cohorts.items():
        report["posterior"]["auc"][name] = round(
            float(
                np.mean(
                    [
                        auc(p.flatten().double(), r.same.flatten())
                        for p, r in zip(ps[name], runs, strict=True)
                    ]
                )
            ),
            4,
        )
    # Album cross-fit AUC of the posterior on TRAIN.
    albums = sorted(set(train[0].albums.tolist()))
    fold = np.array([albums.index(a) % FOLDS for a in train[0].albums])
    held = []
    for k in range(FOLDS):
        keep, out = torch.tensor(fold != k), torch.tensor(fold == k)
        part = fit_posterior(
            [x[keep].flatten(0, 1) for x in xs["train"]],
            [r.same[keep].flatten() for r in train],
        )
        held.append(
            np.mean(
                [
                    auc(
                        posterior(part, x[out]).flatten().double(),
                        r.same[out].flatten(),
                    )
                    for x, r in zip(xs["train"], train, strict=True)
                ]
            )
        )
    report["posterior"]["auc"]["train_crossfit"] = round(float(np.mean(held)), 4)
    print("posterior", json.dumps(report["posterior"]))
    base = {
        name: seed_mean(runs, [r.research_base for r in runs])
        for name, runs in cohorts.items()
    }
    for form in FORMS:
        grid = {}
        for gamma in GAMMAS:
            row, _ = table(train, ps["train"], gamma, form, base["train"])
            grid[gamma] = row
            print(
                f"train {form:8s} gamma {gamma:4.2f}",
                json.dumps(
                    {
                        k: (round(v, 2) if isinstance(v, float) else v)
                        for k, v in row.items()
                    }
                ),
            )
        best = max(GAMMAS, key=lambda g: grid[g]["full_map"])
        entry = {"train_grid": {str(g): grid[g] for g in GAMMAS}, "gamma": best}
        for name in ("dev", "val"):
            row, _ = table(cohorts[name], ps[name], best, form, base[name])
            entry[name] = row
            print(
                f"{name:5s} {form:8s} gamma {best:4.2f}",
                json.dumps(
                    {
                        k: (round(v, 2) if isinstance(v, float) else v)
                        for k, v in row.items()
                    }
                ),
            )
        entry["val_deficit"] = {
            k: round(v, 3) for k, v in deficit(entry["val"]).items()
        }
        report["forms"][form] = entry
    (OUT / "e001").mkdir(parents=True, exist_ok=True)
    torch.save(model, OUT / "e001/posterior.pt")
    (OUT / "e001/results.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    record(
        "E001",
        status="started",
        hypothesis=(
            "Context boosts on wrong-identity candidates cause the ID-R@1 loss and "
            "cap Full mAP; gating only the boosts by a calibrated identity posterior "
            "from frozen identity evidence recovers ID-R@1 and raises Full mAP."
        ),
        why=(
            "label oracle: gating boosts by true identity gives VAL Full 66.6 and "
            "ID-R@1 89.7; gating penalties changes nothing"
        ),
        prediction=(
            "posterior AUC about 0.88 on VAL; Full mAP +1 to +3, ID-R@1 at or "
            "above 79.8; Same-ID AP unchanged"
        ),
        control="gamma = 0 reproduces the locked baseline exactly",
        data=(
            "fit TRAIN 480 (both D seeds), select gamma on TRAIN 480, read DEV 128 "
            "and canonical VAL once"
        ),
        parameters="8 logistic weights + bias, 1 exponent",
    )
    main()
