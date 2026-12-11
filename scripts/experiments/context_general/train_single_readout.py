"""Fit the single-Subject reasoner through its deployed readout on the TRAIN cohort.

For INDIVIDUAL and GROUP queries every supported candidate receives

    S = S_frozen + lambda * tanh(H_bound - median_q H_unbound) + beta * image term
    H(person) = w . [tight, wide, upper, scene]

with at most six scalars. ``image`` selects the within-image term:
  none   no term
  mean   tanh(H_bound - mean H_others): the bound person against the others
  centered  the same, minus its query median over multi-person candidates
  veto   -tanh(relu(max H_others - H_bound)): only a better-matching other
         person lowers the score
The head fitted on canonical TRAIN groups gives the starting point. Album-wise
cross-fitting on TRAIN estimates the effect before DEV is read; CONFIRM and VAL
are diagnostics.

Usage: python -m scripts.experiments.context_general.train_single_readout <name>
       [--image none|mean|centered|veto] [--init HEAD] [--steps N] [--prior X]
"""

import argparse
import json

import numpy as np
import torch
from torch import nn

from rcr.proposed.ranking import rerank_topm
from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_general.train_single import (
    COMPONENTS,
    Evidence,
    load_bank,
)
from scripts.experiments.context_optim.common import Cohort, paired_ci, per_query

COHORTS = ("train", "dev", "confirm", "extra")
FOLDS = 5


class Data:
    """Evidence components, frozen scores and labels of one cohort run."""

    def __init__(self, cohort, evidence):
        plan = torch.load(PLAN / f"single-{cohort.key}.pt", weights_only=False)
        ints = plan["ints"]
        self.b, self.o, self.ov, _ = evidence.read(ints, 2, 3, 4)
        self.q, self.m = ints[:, 0], ints[:, 1]
        self.cohort = cohort
        self.scores = cohort.output["final_scores"].float()
        self.full = cohort.full.float()
        self.base = per_query(cohort.measure())
        self.single = np.isin(cohort.cases, ("INDIVIDUAL", "GROUP"))
        some = cohort.full.any(1) & ~cohort.full.all(1)
        self.use = torch.tensor(self.single) & some

    def delta(self, value):
        out = self.cohort.output
        scores = out["final_scores"].clone()
        scores[self.q, self.m] += value.detach()
        ranks = rerank_topm(out["coarse_rankings"], out["coarse_topm"], scores)
        return per_query(self.cohort.measure({**out, "rankings": ranks})) - self.base


class Readout(nn.Module):
    def __init__(self, weights, image, lam=0.36):
        super().__init__()
        self.image = image
        self.w = nn.Parameter(weights.clone())
        self.lam = nn.Parameter(torch.tensor(lam))
        self.beta = nn.Parameter(torch.tensor(0.0), requires_grad=image != "none")
        self.gamma = nn.Parameter(torch.tensor(1.0), requires_grad=image != "none")

    def evidence(self, d):
        """H_bound - median_q H_unbound, with the pieces of the image term."""
        hb, ho = d.b @ self.w, d.o @ self.w
        count = d.ov.float().sum(-1)
        total = (ho * d.ov).sum(-1)
        grid = torch.full(d.scores.shape, float("nan"))
        grid[d.q, d.m] = (hb + total) / (1 + count)
        center = grid.nanmedian(1).values.nan_to_num(0)
        return hb - center[d.q], hb, ho, count, total

    def forward(self, d):
        query, hb, ho, count, total = self.evidence(d)
        value = self.lam * torch.tanh(query)
        some = count > 0
        if self.image == "none":
            return value
        if self.image == "veto":
            best = ho.masked_fill(~d.ov, -1e4).amax(-1)
            term = -torch.tanh(self.gamma * torch.relu(best - hb))
        else:
            contrast = hb - total / count.clamp_min(1)
            if self.image == "centered":
                # Remove the query's typical contrast among multi-person images.
                grid = torch.full(d.scores.shape, float("nan"))
                grid[d.q[some], d.m[some]] = contrast[some]
                contrast = contrast - grid.nanmedian(1).values.nan_to_num(0)[d.q]
            term = torch.tanh(self.gamma * contrast)
        return value + self.beta * torch.where(some, term, torch.zeros_like(term))


def fit(runs, masks, init, args):
    model = Readout(init, args.image)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    for _ in range(args.steps):
        loss = 0.0
        for d, mask in zip(runs, masks, strict=True):
            scores = d.scores.clone()
            scores[d.q, d.m] = scores[d.q, d.m] + model(d)
            use = d.use & mask
            log_p = (scores[use] / args.temperature).log_softmax(-1)
            y = d.full[use]
            loss = loss - ((log_p * y).sum(-1) / y.sum(-1)).mean() / len(runs)
        if args.prior:
            loss = loss + args.prior * ((model.w - init) / init.norm()).square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def describe(model):
    row = dict(zip(COMPONENTS, [round(float(x), 3) for x in model.w], strict=True))
    for key in ("lam", "beta", "gamma"):
        row[key] = round(float(getattr(model, key)), 3)
    return row


def effect(runs, deltas, keep=None):
    """Seed-mean percent-point Full AP change with album-paired CI."""
    cohort = runs[0].cohort
    mean = np.mean(deltas, 0)
    rows = {}
    for tag in ("single", "INDIVIDUAL", "GROUP", "all"):
        if tag == "single":
            use = runs[0].single
        elif tag == "all":
            use = np.ones(len(mean), bool)
        else:
            use = cohort.cases == tag
        if keep is not None:
            use = use & keep
        if use.any():
            ci = paired_ci(mean[use], cohort.albums[use])
            rows[tag] = [round(100 * ci["mean"], 3)] + [
                round(100 * x, 3) for x in ci["ci95"]
            ]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument(
        "--image", default="none", choices=("none", "mean", "centered", "veto")
    )
    parser.add_argument("--init", default="single-nogeo")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--prior", type=float, default=0.0)
    args = parser.parse_args()
    torch.manual_seed(0)
    state = torch.load(RUN / f"heads/{args.init}.pt", weights_only=False)["head"]
    texts = torch.load(PLAN / "single-text-vectors.pt", weights_only=False)["vectors"]
    evidence = Evidence(load_bank(), texts)
    runs = {n: [Data(Cohort(n, s), evidence) for s in (0, 21)] for n in COHORTS}
    train = runs["train"]
    raw = (state["weights"] * state["scale"]).detach()
    # Unit spread of H_bound - median_q H_unbound on TRAIN at the starting point.
    with torch.no_grad():
        probe = Readout(raw, "none")
        spread = float(torch.cat([probe.evidence(d)[0] for d in train]).std())
    init = raw / spread
    print(f"TRAIN spread {spread:.4f}; start {describe(Readout(init, args.image))}")
    report = {"args": vars(args), "spread": spread}

    albums = sorted(set(train[0].cohort.albums.tolist()))
    fold_of = {a: k % FOLDS for k, a in enumerate(albums)}
    fold = np.array([fold_of[a] for a in train[0].cohort.albums])
    crossfit = [np.zeros(len(fold)) for _ in train]
    start = [d.delta(Readout(init, "none")(d)) for d in train]
    for k in range(FOLDS):
        masks = [torch.tensor(fold != k) for _ in train]
        model = fit(train, masks, init, args)
        for j, d in enumerate(train):
            with torch.no_grad():
                delta = d.delta(model(d))
            crossfit[j][fold == k] = delta[fold == k]
        print(f"fold {k}: {describe(model)}", flush=True)
    report["train_start"] = effect(train, start)
    report["train_crossfit"] = effect(train, crossfit)
    print("TRAIN start   ", json.dumps(report["train_start"]))
    print("TRAIN crossfit", json.dumps(report["train_crossfit"]), flush=True)

    model = fit(
        train, [torch.ones(len(fold), dtype=torch.bool) for _ in train], init, args
    )
    report["model"] = describe(model)
    print("final", report["model"], flush=True)
    for name, pair in runs.items():
        with torch.no_grad():
            deltas = [d.delta(model(d)) for d in pair]
        report[name] = effect(pair, deltas)
        print(f"{name:8s}", json.dumps(report[name]), flush=True)
    (RUN / "heads").mkdir(exist_ok=True)
    torch.save(
        {
            "w": model.w.detach(),
            "lam": float(model.lam),
            "beta": float(model.beta),
            "gamma": float(model.gamma),
            "image": args.image,
            "report": report,
        },
        RUN / f"heads/{args.name}.pt",
    )
    (RUN / f"heads/{args.name}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
