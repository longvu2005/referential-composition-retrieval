"""Calibrate on TRAIN and replay each learned arm with the repository evaluator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.experiments.context_binding.replay import (
    CASES,
    COHORTS,
    RUN,
    SEEDS,
    Replay,
    evaluate,
    pair_concordance,
    swap_stats,
    write,
)
from scripts.experiments.context_optim.common import Cohort, load_torch

WEIGHTS = (0.0, 0.72, 1.44, 2.88, 5.76)
GAINS = (0.25, 0.5, 1.0)
ROLE_SCALES = (0.0, 0.35, 0.7, 1.0)


def ctx_input(r):
    # The regression uses locked D scores and same-ID labels on the TRAIN shortlist.
    out = r.cohort.output
    s = r.d.masked_fill(~r.d.isfinite(), 0)
    pair = torch.tensor([len(q["subjects"]) == 2 for q in r.cohort.public])[:, None]
    return torch.stack(
        (
            s,
            r.g,
            s + 0.48 * r.g,
            torch.ones_like(s) * pair,
            out["complete_support"].float(),
        ),
        -1,
    )


def fit_identity_posterior(train):
    x = torch.cat([ctx_input(r).flatten(0, 1) for r in train], 0)
    label = torch.cat([r.cohort.same.reshape(-1) for r in train]).float()
    valid = torch.cat([r.d.isfinite().reshape(-1) for r in train])
    x, label = x[valid], label[valid]
    mu, sd = x.mean(0), x.std(0).clamp_min(0.01)
    x = (x - mu) / sd
    w = torch.zeros(x.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=30, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad(set_to_none=True)
        value = F.binary_cross_entropy_with_logits(x @ w[:-1] + w[-1], label)
        value = value + 0.001 * w[:-1].square().sum()
        value.backward()
        return value

    opt.step(loss)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "weights": w.detach().tolist()}


class EnergyReplay:
    def __init__(self, replay, pred, calibrator):
        self.r, self.pred = replay, pred
        c = replay.cohort
        self.even, self.odd = torch.zeros_like(replay.d), torch.zeros_like(replay.d)
        self.support = torch.zeros_like(c.context)
        for kind in ("pair", "single"):
            q, m = pred[f"{kind}_rows"].T
            self.even[q, m], self.odd[q, m] = pred[kind].T
            self.support[q, m] = True
            if kind == "pair":
                assert torch.equal(self.support, c.context)
        center = self.even.masked_fill(~self.support, torch.nan).nanmedian(1).values
        self.even = (self.even - center.nan_to_num(0)[:, None]).masked_fill(
            ~self.support, 0
        )
        pair = torch.tensor([len(q["subjects"]) == 2 for q in c.public])[:, None]
        mu, sd, weights = [torch.tensor(calibrator[k]) for k in ("mu", "sd", "weights")]
        prob = (
            (((ctx_input(replay) - mu) / sd) @ weights[:-1]) + weights[-1]
        ).sigmoid()
        self.gates = {
            "free": 1.0,
            "confidence": torch.where(pair, replay.g, 1.0),
            "posterior": prob,
        }

    def score(self, recipe):
        c = recipe["gain"] * self.even / recipe["even_rms"]
        b = recipe["gain"] * self.odd / recipe["odd_rms"]
        if recipe["form"] == "split":
            correction = c.tanh() + recipe["role_scale"] * b.tanh()
        else:
            correction = (c + recipe["role_scale"] * b).tanh()
        return self.r.base + recipe["weight"] * self.gates[recipe["gate"]] * correction

    def checks(self):
        pred = self.pred
        p, n = pred["positive"], pred["negative"]
        rows = pred["pair_checks"]
        kinds = self.r.cohort.cases[rows[:, 0]]
        positive = rows[:, 8].bool()
        report = {
            "runtime": {k: pred[k] for k in ("inference_seconds", "inference_rows")},
            "invariance": pred["controls"],
            "raw": {},
        }
        for case in CASES[:2]:
            mask = torch.from_numpy(kinds == case)
            report["raw"][case] = {
                "pure": swap_stats((2 * p[:, 1])[positive & mask]),
                "verified_sentence": swap_stats((p.sum(1) - n.sum(1))[mask]),
                "rewrite": swap_stats((p.sum(1) - n.sum(1))[~positive & mask]),
            }
        ranked = pair_concordance(self.even + self.odd, self.r.cohort)
        for k in CASES[:2]:
            report["raw"][k]["same_id"] = ranked[k]
        return report


def calibrate(runs, form, gate):
    def rms(key):
        raw = torch.cat([getattr(e, key)[e.support] for e in runs])
        return max(float(raw.square().mean().sqrt()), 1e-3)

    c = runs[0].r.cohort
    rows = []
    scales = {"even_rms": rms("even"), "odd_rms": rms("odd")}
    ref_id = float(np.mean([r.r.metric["overall"]["id_r1"] for r in runs]))
    for weight in WEIGHTS:
        for gain in GAINS:
            for role in ROLE_SCALES:
                recipe = {
                    **scales,
                    "weight": weight,
                    "gain": gain,
                    "form": form,
                    "role_scale": role,
                    "gate": gate,
                }
                ap, hits = [], []
                for e in runs:
                    score = e.score(recipe)
                    ap.append(e.r.ap(score))
                    top = score.argmax(1, keepdim=True)
                    hits.append(float(e.r.cohort.same.gather(1, top).float().mean()))
                avg = np.mean(ap, 0)
                macro = float(np.mean([avg[c.cases == name].mean() for name in CASES]))
                delta = float(np.mean(hits)) - ref_id
                rows.append(
                    {
                        "recipe": recipe,
                        "train_score": (float(avg.mean()) + macro) / 2,
                        "train_id_r1_delta": delta,
                        "train_full_ap": float(avg.mean()),
                    }
                )
    # One percentage point is the archived identity budget. Confidence and nonlinearity
    # must be selected on TRAIN. There is no predicate- or case-level calibration.
    valid = [r for r in rows if r["train_id_r1_delta"] >= -0.01]
    winner = max(
        valid or rows, key=lambda r: (r["train_score"], -r["recipe"]["weight"])
    )
    return {"selected": winner, "grid": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="screen")
    p.add_argument("--cohorts", nargs="+", choices=COHORTS, default=["train", "dev"])
    p.add_argument("--arms", nargs="+")
    p.add_argument("--locked", type=Path)
    p.add_argument("--round", default="dev")
    cfg = p.parse_args()
    torch.set_num_threads(4)
    root = RUN / cfg.tag
    paths = sorted(p for p in root.glob("*-train-0.pt") if not p.name.startswith("."))
    arms = cfg.arms or [p.name.removesuffix("-train-0.pt") for p in paths]
    order = [name for name in COHORTS if name in set(cfg.cohorts) | {"train"}]
    loaded = {name: [Cohort(name, s) for s in SEEDS] for name in order}
    replays = {
        name: [Replay(c, load_torch(RUN / "phase1/raw" / f"h-{c.key}.pt")) for c in cs]
        for name, cs in loaded.items()
    }
    frozen = json.loads(cfg.locked.read_text()) if cfg.locked else None
    posterior = (
        frozen["identity_posterior"]
        if frozen
        else fit_identity_posterior(replays["train"])
    )
    result = {"identity_posterior": posterior, "arms": {}, "cohorts": cfg.cohorts}
    out = root / f"eval-{cfg.round}"
    out.mkdir(exist_ok=True)
    for tag in arms:
        head = load_torch(root / f"{tag}.pt")
        scores = {
            name: [
                EnergyReplay(
                    r, load_torch(root / f"{tag}-{r.cohort.key}.pt"), posterior
                )
                for r in replays[name]
            ]
            for name in order
        }
        if frozen:
            calibration = frozen["arms"][tag]["calibration"]
            recipe = frozen["arms"][tag]["recipe"]
        else:
            calibration = {
                f"{form}_{gate}": calibrate(scores["train"], form, gate)
                for form in ("sum", "split")
                for gate in ("free", "confidence", "posterior")
            }
            recipe = max(
                [c["selected"] for c in calibration.values()],
                key=lambda r: r["train_score"],
            )["recipe"]
        item = {
            "calibration": calibration,
            "recipe": recipe,
            "checkpoint": {
                k: v for k, v in head.items() if k not in ("weights", "basis", "mu")
            },
            "result": {},
            "diagnostics": {},
        }
        for name in cfg.cohorts:
            directory = out / name
            directory.mkdir(exist_ok=True)
            e = scores[name]
            result_rows = [x.score(recipe) for x in e]
            item["result"][name] = evaluate(result_rows, replays[name], directory, tag)
            item["diagnostics"][name] = {x.r.cohort.key: x.checks() for x in e}
        result["arms"][tag] = item
        write(out / "results.json", result)


if __name__ == "__main__":
    main()
