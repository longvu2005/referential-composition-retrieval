"""Compare identity-conditioned calibration against equal-budget frozen readouts."""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from scripts.experiments.context_binding.eval_new import EnergyReplay
from scripts.experiments.context_binding.replay import (
    CASES,
    COHORTS,
    RUN,
    SEEDS,
    Replay,
    center,
    evaluate,
    write,
)
from scripts.experiments.context_optim.common import Cohort, load_torch, per_query

COEFFICIENTS = (0.72, 1.44, 2.88, 5.76)
GAINS = (0.25, 0.5, 1.0, 2.0)


def identity_inputs(r):
    out = r.cohort.output
    d = out["components"][..., (0, 2, 3)]
    stats = torch.stack(
        (out["matched_identity"], out["coverage"], out["minimum_similarity"], r.g), -1
    )
    return (
        torch.cat((d, stats, d[..., :1] * stats[..., :1]), -1)
        .nan_to_num()
        .clamp(-15, 15)
    )


def posterior(train):
    x = torch.cat([identity_inputs(r).flatten(0, 1) for r in train])
    y = torch.cat([r.cohort.same.flatten() for r in train]).float()
    mu, sd = x.mean(0), x.std(0).clamp_min(0.02)
    w = torch.zeros(x.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=35, line_search_fn="strong_wolfe")
    z = (x - mu) / sd

    def loss():
        opt.zero_grad(set_to_none=True)
        value = (
            F.binary_cross_entropy_with_logits(z @ w[:-1] + w[-1], y)
            + 0.001 * w[:-1].square().sum()
        )
        value.backward()
        return value

    opt.step(loss)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "weights": w.detach().tolist()}


class Data:
    def __init__(self, replay, model, p, posterior_v1):
        self.r = replay
        self.c = c = replay.cohort
        self.pair = torch.tensor([len(q["subjects"]) == 2 for q in c.public])[:, None]
        w = torch.tensor(p["weights"])
        z = (identity_inputs(replay) - torch.tensor(p["mu"])) / torch.tensor(p["sd"])
        self.prob = (z @ w[:-1] + w[-1]).sigmoid()
        if isinstance(model, str):
            self.even, self.odd = center(replay.h[model], c.context)
            self.support = c.context
        else:
            energy = EnergyReplay(replay, model, posterior_v1)
            self.even, self.odd, self.support = energy.even, energy.odd, energy.support
        # These variants use the same underlying prediction, assignment and support.
        a = (self.support * self.prob) / (self.support * self.prob).sum(
            1, keepdim=True
        ).clamp_min(1e-8)
        self.conditional_center = (a * self.even).sum(1, keepdim=True)
        self.g = torch.where(self.pair, replay.g, 1.0)

    def prepared(self, form, role_scale):
        if form.startswith("assignment_"):
            evidence = self.even
            if form == "assignment_conditioned":
                evidence = evidence - self.conditional_center
            return evidence.masked_fill(~self.support, 0)
        evidence = self.even + role_scale * self.odd
        if form.startswith("conditional"):
            evidence = evidence - self.conditional_center
        if form.startswith("orthogonal"):
            # Estimate the association of H with the background caption score on
            # low-identity-probability images. Retain the assignment margin explicitly.
            x = self.c.output["components"][..., 1]
            weight = self.support * (1 - self.prob)
            weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-8)
            x = x - (weight * x).sum(1, keepdim=True)
            covariance = (weight * x * self.even).sum(1, keepdim=True)
            variance = (weight * x.square()).sum(1, keepdim=True)
            evidence = evidence - covariance * x / (variance + 0.25)
            central = evidence.masked_fill(~self.support, torch.nan).nanmedian(1).values
            evidence = evidence - central.nan_to_num()[:, None]
        return evidence.masked_fill(~self.support, 0)

    def score(self, normal, mode, weight, k, role_scale=0.0, odd_rms=1.0):
        evidence = (k * normal).tanh()
        if mode == "bound":
            correction = self.g * evidence
        elif mode in ("conditional", "orthogonal"):
            correction = self.prob.sqrt() * evidence
        elif mode in ("conditional_veto", "orthogonal_veto"):
            correction = self.prob.sqrt() * ((1 + evidence) / 2).clamp_min(0.05).log()
            correction = correction.masked_fill(~self.support, 0)
        elif mode.startswith("assignment_"):
            # Exact ordered-vs-uniform log density ratio on the two permutations.
            b = self.odd / max(odd_rms, 1e-5)
            ordered = F.logsigmoid(2 * k * b) + np.log(2)
            correction = self.prob.sqrt() * (
                evidence + role_scale * ordered.clamp_min(-2)
            )
            correction = correction.masked_fill(~self.support, 0)
        else:
            correction = (self.prob * evidence).clamp_max(0)
        return self.r.base + weight * correction


def calibrate(data, mode, legacy_single):
    case = data[0].c.cases
    active = np.isin(case, CASES[:2]) if legacy_single else np.ones(len(case), bool)
    scored = []
    odd_rms = float(torch.cat([d.odd[d.support] for d in data]).square().mean().sqrt())
    for odd in (0.0, 0.5, 1.0):
        xs = [d.prepared(mode, odd) for d in data]
        rms = float(
            torch.cat([x[d.support] for x, d in zip(xs, data, strict=True)])
            .square()
            .mean()
            .sqrt()
        )
        xs = [x / max(rms, 1e-5) for x in xs]
        for weight in COEFFICIENTS:
            for k in GAINS:
                loss, hits = [], []
                for d, x in zip(data, xs, strict=True):
                    score = d.score(x, mode, weight, k, odd, odd_rms)
                    if legacy_single:
                        score += d.r.h["single"]
                    loss.append(d.r.ap(score))
                    hit = (
                        d.c.same.gather(1, score.argmax(1, keepdim=True))[:, 0]
                        .float()
                        .numpy()
                    )
                    hits.append((hit - per_query(d.r.metric, "id_r1"))[active].mean())
                avg = np.mean(loss, axis=0)
                macro = np.mean(
                    [avg[case == c].mean() for c in np.unique(case[active])]
                )
                scored.append(
                    {
                        "mode": mode,
                        "weight": weight,
                        "gain": k,
                        "role_scale": odd,
                        "rms": rms,
                        "odd_rms": odd_rms,
                        "score": float((avg[active].mean() + macro) / 2),
                        "id_r1_change": float(np.mean(hits)),
                    }
                )
    safe = [r for r in scored if r["id_r1_change"] >= -0.01]
    return {"selected": max(safe or scored, key=lambda r: r["score"]), "grid": scored}


def run(names, arm_tags, locked, modes, tag):
    replays = {
        name: [
            Replay(c, load_torch(RUN / "phase1/raw" / f"h-{c.key}.pt"))
            for c in (Cohort(name, seed) for seed in SEEDS)
        ]
        for name in names
    }
    post, gate1 = (
        locked["identity_only_posterior"] if locked else posterior(replays["train"]),
        json.loads((RUN / "screen/eval-dev/results.json").read_text())[
            "identity_posterior"
        ],
    )
    out = RUN / (f"{tag}-diagnostics" if locked else tag)
    out.mkdir(exist_ok=True)
    report = {"identity_only_posterior": post, "arms": {}}
    for name_arm in arm_tags:
        arm = name_arm.removesuffix("+single")
        archive = arm in ("a4", "s3h", "sgts")
        legacy_single = archive or name_arm.endswith("+single")

        def make(r, arm=arm, archive=archive, legacy_single=legacy_single):
            folder = (
                "role-evidence" if arm.startswith(("roles", "mirrors")) else "screen"
            )
            if (
                not archive
                and not (RUN / folder / f"{arm}-{r.cohort.key}.pt").is_file()
            ):
                folder = "seed-replicates"
            h = (
                arm
                if archive
                else load_torch(RUN / folder / f"{arm}-{r.cohort.key}.pt")
            )
            if legacy_single and not archive:
                h["single_rows"], h["single"] = h["single_rows"][:0], h["single"][:0]
            return Data(r, h, post, gate1)

        datasets = {name: [make(r) for r in rs] for name, rs in replays.items()}
        report["arms"][name_arm] = arm_report = {}
        for mode in modes:
            cal = (
                locked["arms"][name_arm][mode]["calibration"]
                if locked
                else calibrate(datasets["train"], mode, legacy_single)
            )
            recipe = cal["selected"]
            arm_report[mode] = row = {"calibration": cal, "result": {}}
            for name, data in datasets.items():
                out_dir = out / name
                out_dir.mkdir(exist_ok=True)
                vals = []
                for d in data:
                    normalized = d.prepared(mode, recipe["role_scale"]) / max(
                        recipe["rms"], 1e-5
                    )
                    s = d.score(
                        normalized,
                        mode,
                        recipe["weight"],
                        recipe["gain"],
                        recipe["role_scale"],
                        recipe.get("odd_rms", 1.0),
                    )
                    vals.append(s + d.r.h["single"] if legacy_single else s)
                row["result"][name] = evaluate(
                    vals, replays[name], out_dir, f"{name_arm}-{mode}"
                )
            write(out / "results.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--cohorts", nargs="+", choices=COHORTS, default=["train", "dev"])
    p.add_argument("--locked", action="store_true")
    p.add_argument("--tag", default="identity-conditioning")
    p.add_argument(
        "--modes",
        nargs="+",
        default=("bound", "conditional", "conditional_veto", "one_sided"),
        choices=(
            "bound",
            "conditional",
            "conditional_veto",
            "one_sided",
            "orthogonal",
            "orthogonal_veto",
            "assignment_mean",
            "assignment_conditioned",
        ),
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    locked = (
        json.loads((RUN / args.tag / "results.json").read_text())
        if args.locked
        else None
    )
    run(args.cohorts, args.arms, locked, args.modes, args.tag)


if __name__ == "__main__":
    main()
