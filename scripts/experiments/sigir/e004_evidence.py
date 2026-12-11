"""E004: parser-free evidence for the learned conjunction.

Same residual model and loss as E003. The context side no longer uses the A4
readout or the selector confidence; every case is read by the Subject-view set
reader, with these additions (all from frozen vectors, boxes and Subject views):
  per-Subject evidence   weakest and strongest Subject, centred per query
  role contrast          bound minus role-swapped reading (two Subjects)
  binding contrast       bound minus every-person reading
  text-geometry          directed and undirected terms of the frozen light head
Modes: "unified_plus" (no A4 anywhere, base score has no A4 term either),
"unified_keep_a4_base" (same features, residual on the locked score) and
"full_plus" (E003 features plus the additions).

Usage: python -m scripts.experiments.sigir.e004_evidence <mode> [hidden] [steps] [seed]
"""

import json
import sys

import torch

from scripts.experiments.sigir.base import OUT, seed_mean, single_recipe
from scripts.experiments.sigir.e002_pair_sets import base_scores
from scripts.experiments.sigir.e003_fusion import (
    NAMES,
    apply,
    crossfit,
    features,
    fit,
    row,
    select,
)
from scripts.experiments.sigir.ledger import record
from scripts.experiments.sigir.setread import load

EXTRA = (
    "weak",
    "strong",
    "role_contrast",
    "binding_contrast",
    "directed",
    "undirected",
    "geometry",
    "head",
    "head_role_contrast",
    "view_scene",
)


def extras(run):
    sets, recipe = run.sets, single_recipe()
    scale = recipe["body_weight"] / recipe["tau"]
    has = sets["has"]
    pair = torch.tensor([len(s["subjects"]) == 2 for s in run.samples])[:, None]
    e = torch.where(has, sets["bound"], sets["every"])
    centre = (
        sets["rest"].masked_fill(~has, float("nan")).nanmedian(1).values.nan_to_num(0)
    )
    centred = scale * (e - centre[:, None])
    one = centred[..., 0]
    weak = torch.where(pair, centred.amin(-1), one)
    strong = torch.where(pair, centred.amax(-1), one)
    both = has.all(-1) & pair
    role = scale * (sets["bound"] - sets["cross"]).sum(-1).masked_fill(~both, 0.0)
    known = sets["known"][:, None]
    binding = scale * ((sets["bound"] - sets["every"]) * has).sum(-1)
    e_head = torch.where(has, sets["bound_head"], sets["every_head"])
    centre_head = (
        sets["rest_head"]
        .masked_fill(~has, float("nan"))
        .nanmedian(1)
        .values.nan_to_num(0)
    )
    head = scale * (e_head - centre_head[:, None]).sum(-1)
    head_role = scale * (sets["bound_head"] - sets["cross_head"]).sum(-1)
    head_role = head_role.masked_fill(~both, 0.0)
    scene_centre = sets["scene_view"].median(1).values
    view_scene = scale * (sets["scene_view"] - scene_centre[:, None]).sum(-1)
    geo = run.geo
    rows = (
        weak,
        strong,
        role,
        binding,
        geo["directed"],
        geo["undirected"],
        geo["both"].float(),
        head,
        head_role,
        view_scene,
    )
    return torch.stack(rows, -1).float() * known[..., None]


def build(run, mode):
    base = features(run)
    if mode == "full_plus":
        return torch.cat((base, extras(run)), -1)
    return torch.cat((select(base, "unified"), extras(run)), -1)


def main():
    mode = sys.argv[1]
    hidden = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    cohorts = {name: load(name) for name in ("train", "dev", "val")}
    for name, runs in cohorts.items():
        for run in runs:
            run.geo = torch.load(
                OUT / f"readings/geo-{name}-{run.seed}.pt", weights_only=True
            )
            if mode == "unified_plus":
                # The residual sits on a base without any A4 term.
                run.research_base = base_scores(run, "identity")
    xs = {n: [build(r, mode) for r in runs] for n, runs in cohorts.items()}
    locked = {n: load(n) for n in cohorts}
    reference = {
        n: seed_mean(runs, [r.research_base for r in runs])
        for n, runs in locked.items()
    }
    tag = f"{mode}-h{hidden}-s{steps}-seed{seed}"
    report = {
        "mode": mode,
        "hidden": hidden,
        "steps": steps,
        "seed": seed,
        "features": [*NAMES, *EXTRA],
    }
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
        print(f"{tag} fit TRAIN -> {name:5s}", json.dumps(report[name]), flush=True)
    if seed == 0:
        report["train_crossfit"] = crossfit(
            train, xs["train"], hidden, steps, reference["train"]
        )
        print(
            f"{tag} TRAIN album cross-fit",
            json.dumps(report["train_crossfit"]),
            flush=True,
        )
    (OUT / "e004").mkdir(exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "stats": stats, "mode": mode},
        OUT / f"e004/fusion-{tag}.pt",
    )
    (OUT / f"e004/results-{tag}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and (len(sys.argv) < 5 or sys.argv[4] == "0"):
        record(
            "E004",
            status="started",
            mode=sys.argv[1],
            hypothesis=(
                "Parser-free evidence (per-Subject readings, role and binding "
                "contrasts, learned text-geometry) lets the conjunction drop the "
                "A4 readout and the selector confidence without losing RELATIONAL."
            ),
            prediction="unified_plus within 1 point of the E003 full model on DUAL and RELATIONAL; full_plus above it",
            control="E003 unified and full arms with the same loss, steps and seeds",
        )
    main()
