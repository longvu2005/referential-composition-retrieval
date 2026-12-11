"""E002: Subject-view set compatibility for two-Subject queries.

Every Subject is read like the locked Single reader reads its one Subject, with
the Subject's own view of the sentence:

    e_s = mean_{j in P_s} cos(t_s, body_j)      (every-person mean if P_s is empty)
    H   = k_b * agg_s e_s + k_g * cos(t_full, scene)
    R   = tanh((H - median_q H_unbound) / tau),   S = S_identity + lambda * R

k_b, k_g are the locked Single coefficients. "transfer" keeps the locked Single
lambda and tau too (no new fit). "calibrated" searches lambda and tau on TRAIN
480 by Full AP with album cross-fitting. Controls: "unbound" reads every person
for both Subjects (context without binding); "swapped" exchanges the two views.
``base`` is what the term is added to: "identity" (S_D + 0.48 g, A4 replaced) or
"a4" (the locked D+A4 score).

Usage: python -m scripts.experiments.sigir.e002_pair_sets
"""

import json

import numpy as np
import torch

from scripts.experiments.sigir.base import (
    OUT,
    compare,
    seed_mean,
    single_recipe,
    summarize,
)
from scripts.experiments.sigir.ledger import record
from scripts.experiments.sigir.setread import load

FOLDS = 5
STEPS = (0.5, 0.7, 1.4, 2.0)


def evidence(run, binding="bound", aggregate="sum"):
    """H and H_unbound [Q,500] of two-Subject queries, and their support."""
    sets, recipe = run.sets, single_recipe()
    has = sets["has"]
    if binding == "bound":
        e = torch.where(has, sets["bound"], sets["every"])
    elif binding == "swapped":
        e = torch.where(has, sets["cross"], sets["every"])
    else:
        e = sets["every"]
    unbound = torch.where(has, sets["rest"], sets["every"])
    fold = (lambda x: x.sum(-1)) if aggregate == "sum" else (lambda x: x.mean(-1))
    scene = recipe["scene_weight"] * sets["scene"]
    pair = torch.tensor([len(s["subjects"]) == 2 for s in run.samples]) & sets["known"]
    support = pair[:, None] & has.any(-1)
    return (
        recipe["body_weight"] * fold(e) + scene,
        recipe["body_weight"] * fold(unbound) + scene,
        support,
        pair,
    )


def term(run, lam, tau, binding="bound", aggregate="sum", fallback=True):
    h, unbound, support, pair = evidence(run, binding, aggregate)
    grid = unbound.masked_fill(~support, float("nan"))
    center = grid.nanmedian(1).values.nan_to_num(0)
    use = pair[:, None].expand_as(h) if fallback else support
    return lam * torch.tanh((h - center[:, None]) / tau).masked_fill(~use, 0.0)


def base_scores(run, base):
    out = run.output
    if base == "a4":
        return run.research_base
    identity = out["base_scores"] + (
        out["score_config"]["recipe"]["identity_weight"] * out["confidence"]
    )
    pair = torch.tensor([len(s["subjects"]) == 2 for s in run.samples])
    return torch.where(pair[:, None], identity, run.research_base)


def scores(run, lam, tau, base="identity", **kw):
    return base_scores(run, base) + term(run, lam, tau, **kw)


def objective(runs, lam, tau, mask, **kw):
    rows = seed_mean(runs, [scores(r, lam, tau, **kw) for r in runs])
    return float(rows["full_ap"][mask].mean())


def ascend(runs, start, mask, **kw):
    lam, tau = start
    best = objective(runs, lam, tau, mask, **kw)
    for _ in range(6):
        moved = False
        for axis in (0, 1):
            for step in STEPS:
                trial = (lam * step, tau) if axis == 0 else (lam, tau * step)
                value = objective(runs, *trial, mask, **kw)
                if value > best + 1e-7:
                    best, (lam, tau), moved = value, trial, True
        if not moved:
            break
    return round(lam, 4), round(tau, 4)


def main():
    cohorts = {name: load(name) for name in ("train", "dev", "val")}
    recipe = single_recipe()
    locked = (recipe["lambda"], recipe["tau"])
    reference = {
        n: seed_mean(runs, [r.research_base for r in runs])
        for n, runs in cohorts.items()
    }
    report = {}

    def show(label, lam, tau, **kw):
        row = {"lambda": lam, "tau": tau, "options": kw}
        for name, runs in cohorts.items():
            per_query = seed_mean(runs, [scores(r, lam, tau, **kw) for r in runs])
            cases = runs[0].cases
            pair = np.isin(cases, ("DUAL", "RELATIONAL"))
            row[name] = {
                **{k: round(v, 3) for k, v in summarize(per_query, cases).items()},
                "delta_full": compare(runs, per_query, reference[name]),
                "delta_pair": compare(runs, per_query, reference[name], mask=pair),
                "delta_dual": compare(
                    runs, per_query, reference[name], mask=cases == "DUAL"
                ),
                "delta_rel": compare(
                    runs, per_query, reference[name], mask=cases == "RELATIONAL"
                ),
                "delta_id_r1": compare(runs, per_query, reference[name], "id_r1"),
            }
            r = row[name]
            print(
                f"{label:34s} {name:5s} DUAL {r['DUAL']:.2f} {r['delta_dual']} REL {r['RELATIONAL']:.2f}"
                f" {r['delta_rel']} | Full {r['full_map']:.2f} ID-R@1 {r['id_r1']:.2f} SameID {r['same_id_ap']:.2f}",
                flush=True,
            )
        report[label] = row

    show("locked baseline (A4)", 0.0, 1.0, base="a4")
    show("no pair context", 0.0, 1.0, base="identity")
    for aggregate in ("sum", "mean"):
        show(f"transfer, {aggregate}", *locked, aggregate=aggregate)
    show("transfer, sum, no fallback", *locked, fallback=False)
    show("transfer, sum, unbound control", *locked, binding="unbound")
    show("transfer, sum, swapped control", *locked, binding="swapped")
    show("transfer, sum, added to A4", *locked, base="a4")
    train = cohorts["train"]
    pair = np.isin(train[0].cases, ("DUAL", "RELATIONAL"))
    albums = sorted(set(train[0].albums.tolist()))
    fold = np.array([albums.index(a) % FOLDS for a in train[0].albums])
    for label, kw in (
        ("calibrated, sum", {}),
        ("calibrated, added to A4", {"base": "a4"}),
    ):
        held = np.zeros(len(fold))
        for k in range(FOLDS):
            lam, tau = ascend(train, locked, pair & (fold != k), **kw)
            rows = seed_mean(train, [scores(r, lam, tau, **kw) for r in train])
            held[fold == k] = (rows["full_ap"] - reference["train"]["full_ap"])[
                fold == k
            ]
        lam, tau = ascend(train, locked, pair, **kw)
        show(label, lam, tau, **kw)
        report[label]["train_crossfit_delta_pair"] = round(
            100 * float(held[pair].mean()), 3
        )
        print(
            "   TRAIN cross-fit pair delta", report[label]["train_crossfit_delta_pair"]
        )
    (OUT / "e002").mkdir(exist_ok=True)
    (OUT / "e002/results.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    record(
        "E002",
        status="started",
        hypothesis=(
            "Reading every Subject of a two-Subject query like the locked Single "
            "reader, with a Subject view of the sentence from the frozen text tower, "
            "improves DUAL and RELATIONAL over the parser-based A4 without new "
            "parameters."
        ),
        why=(
            "Single gave +5.6 INDIVIDUAL on canonical VAL; Subject views reach 90% "
            "DUAL binding on held TRAIN albums; A4 uses parsed role prompts"
        ),
        prediction=(
            "DUAL improves by several points; RELATIONAL about level with A4; the "
            "unbound and swapped controls lose the gain"
        ),
        control="unbound, swapped, no-fallback and added-to-A4 arms",
        data="transfer arms use no fit; calibrated arms search 2 scalars on TRAIN 480",
    )
    main()
