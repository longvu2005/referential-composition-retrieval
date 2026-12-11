"""E009: referential conjunction at the person level.

A Full Positive needs, for every reference person of every Subject, one person
in the image who both is that reference person and satisfies the Subject's
condition. The scorer reads raw pair evidence (reference person i, image person
j): identity similarity, the Subject view against j's body and head crop, and
the frozen assignment flag. A small MLP gives u_ij; a log-mean-exp over the
image people and a NULL option pools it (soft "there exists such a person"),
and the reference people are averaged:

    S = S_D + mean_i log( (1 + sum_j exp u_ij) / (1 + n) )

Permutation-invariant in the image people, any number of reference people and
Subjects, zero at initialization. Fitted on TRAIN 480 with the pair loss;
selection by album cross-fit on TRAIN 480. Controls drop the identity or the
condition inputs; the binding test exchanges the condition evidence between the
people of each image at test time.

Usage: python -m scripts.experiments.sigir.e009_person [steps] [--val VARIANT]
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
    pilot_runs,
    seed_mean,
    summarize,
    val_runs,
)
from scripts.experiments.sigir.ledger import record

FOLDS = 5
VARIANTS = {
    "full": (0, 1, 2, 3),
    "no assignment flag": (0, 1, 2),
    "no identity": (1, 2),
    "no condition": (0, 3),
}


def load(name):
    runs = val_runs(False) if name == "val" else pilot_runs(name, False)
    for run in runs:
        data = torch.load(OUT / f"person/{name}-{run.seed}.pt", weights_only=True)
        valid = data["valid"]
        pair = valid[:, :, None, :] & data["reference"][:, None, :, None]
        rows = []
        for key in ("body", "head"):
            value = data[key].float()
            centre = (
                value.masked_fill(~pair, float("nan")).flatten(1).nanmedian(1).values
            )
            rows.append(30.0 * (value - centre.nan_to_num(0)[:, None, None, None]))
        run.pairs = torch.stack(
            (data["identity"].float(), rows[0], rows[1], data["assigned"].float()), -1
        ).masked_fill(~pair[..., None], 0.0)
        run.valid, run.reference = valid, data["reference"]
        run.base = run.output["base_scores"].float()
    return runs


class PersonConjunction(nn.Module):
    def __init__(self, columns, hidden=16):
        super().__init__()
        self.columns = list(columns)
        self.net = nn.Sequential(
            nn.Linear(len(columns), hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, pairs, valid, reference, stats):
        x = (pairs[..., self.columns] - stats[0]) / stats[1]
        u = self.out(self.net(x))[..., 0].masked_fill(
            ~valid[:, :, None, :], float("-inf")
        )
        null = torch.zeros_like(u[..., :1])
        count = valid.sum(-1, keepdim=True)[:, :, None, 0].float()
        pooled = torch.logsumexp(torch.cat((u, null), -1), -1) - torch.log1p(count)
        weight = reference[:, None, :].float()
        return (pooled * weight).sum(-1) / weight.sum(-1).clamp_min(1)


def pair_loss(scores, full):
    diff = scores[:, :, None] - scores[:, None, :]
    weight = (full[:, :, None] & ~full[:, None, :]).float()
    per_list = (F.softplus(-diff) * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(
        1
    )
    use = weight.sum((1, 2)) > 0
    return per_list[use].mean()


def fit(runs, masks, columns, steps, seed=0):
    torch.manual_seed(seed)
    parts = []
    for run, mask in zip(runs, masks, strict=True):
        pair = run.valid[mask][:, :, None, :] & run.reference[mask][:, None, :, None]
        parts.append(run.pairs[mask][pair][:, list(columns)])
    flat = torch.cat(parts)
    stats = (flat.mean(0), flat.std(0).clamp_min(1e-6))
    model = PersonConjunction(columns)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    pools = [m.nonzero().flatten() for m in masks]
    for _ in range(steps):
        loss = 0.0
        for run, pool in zip(runs, pools, strict=True):
            pick = pool[torch.randperm(len(pool))[:48]]
            term = model(run.pairs[pick], run.valid[pick], run.reference[pick], stats)
            loss = loss + pair_loss(run.base[pick] + term, run.full[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval(), stats


@torch.no_grad()
def score(model, stats, run, shuffle=False):
    pairs = run.pairs
    if shuffle:  # give every person the condition evidence of the next person
        pairs = pairs.clone()
        pairs[..., 1:3] = pairs[..., 1:3].roll(1, dims=3)
    out = torch.zeros_like(run.base)
    for start in range(0, len(out), 64):
        s = slice(start, start + 64)
        out[s] = model(pairs[s], run.valid[s], run.reference[s], stats)
    return run.base + out


def row(runs, scores, reference):
    per_query = seed_mean(runs, scores)
    out = {k: round(v, 3) for k, v in summarize(per_query, runs[0].cases).items()}
    out["delta_full_vs_locked"] = compare(runs, per_query, reference)
    return out


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 300
    read_val = sys.argv[sys.argv.index("--val") + 1] if "--val" in sys.argv else None
    train = load("train")
    everything = [torch.ones(len(r.base), dtype=torch.bool) for r in train]
    locked = seed_mean(train, [r.research_base for r in train])
    report = {"steps": steps, "variants": {}}
    plain = row(train, [r.base for r in train], locked)
    print("S_D only on TRAIN 480", json.dumps(plain), flush=True)
    albums = sorted(set(train[0].albums.tolist()))
    fold = np.array([albums.index(a) % FOLDS for a in train[0].albums])
    for name, columns in VARIANTS.items():
        held = [r.base.clone() for r in train]
        mixed = [r.base.clone() for r in train]
        for k in range(FOLDS):
            keep, out = torch.tensor(fold != k), torch.tensor(fold == k)
            model, stats = fit(train, [keep, keep], columns, steps)
            for j, run in enumerate(train):
                held[j][out] = score(model, stats, run)[out]
                mixed[j][out] = score(model, stats, run, shuffle=True)[out]
        entry = {"train_crossfit": row(train, held, locked)}
        if 1 in columns and 0 in columns:
            entry["train_crossfit_exchanged_condition"] = row(train, mixed, locked)
        report["variants"][name] = entry
        print(name, json.dumps(entry), flush=True)
        (OUT / "e009").mkdir(exist_ok=True)
        (OUT / "e009/results.json").write_text(json.dumps(report, indent=1))
    if read_val:
        model, stats = fit(train, everything, VARIANTS[read_val], steps)
        torch.save(
            {"model": model.state_dict(), "stats": stats, "variant": read_val},
            OUT / "e009/model.pt",
        )
        for cohort in ("dev", "val"):
            runs = load(cohort)
            reference = seed_mean(runs, [r.research_base for r in runs])
            entry = {
                "bound": row(runs, [score(model, stats, r) for r in runs], reference),
                "exchanged_condition": row(
                    runs,
                    [score(model, stats, r, shuffle=True) for r in runs],
                    reference,
                ),
                "S_D only": row(runs, [r.base for r in runs], reference),
            }
            report[cohort] = entry
            print(cohort, read_val, json.dumps(entry), flush=True)
        (OUT / "e009/results.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    record(
        "E009",
        status="started",
        hypothesis=(
            "The conjunction belongs at the person level: one image person must carry "
            "both the identity of a reference person and the Subject's condition. A "
            "permutation-invariant scorer over raw pair similarities learns it without "
            "hand-made aggregate columns."
        ),
        why="E008: identity and condition evidence are not separable at the image level",
        prediction=(
            "TRAIN 480 cross-fit close to the 14-column residual; dropping identity or "
            "condition inputs, or exchanging condition evidence between people, loses the gain"
        ),
        control="no identity, no condition, no assignment flag; exchanged-condition test",
        data="fit and album cross-fit on TRAIN 480 (2 D seeds); canonical VAL only with --val",
        args=sys.argv[1:],
    )
    main()
