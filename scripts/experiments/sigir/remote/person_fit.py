"""E009 on the GPU: person-level referential conjunction, cross-fitted on TRAIN 480.

    S = S_D + mean_i log( (1 + sum_j exp u_ij) / (1 + n) ),  u_ij = MLP(pair evidence)
Reads slim person packs and the unified packs (S_D, labels, ranking tail).
Reports the album cross-fit on TRAIN 480 for each input variant, with the
exchanged-condition test, and saves the model of every variant fitted on all
TRAIN 480 queries.

Usage: python person_fit.py <person dir> <packs dir> <out prefix> [steps]
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fusion_fit2 import load, paired_ci, seed_mean, summarize  # noqa: E402

DEV = "cuda"
FOLDS = 5
VARIANTS = {
    "sets + image, mean over reference people": ((0, 1, 2), "sets"),
    "sets + image, mean and min over reference people": ((0, 1, 2), "sets-low"),
}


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
        count = valid.sum(-1)[:, :, None].float()
        pooled = torch.logsumexp(
            torch.cat((u, torch.zeros_like(u[..., :1])), -1), -1
        ) - torch.log1p(count)
        weight = reference[:, None, :].float()
        return (pooled * weight).sum(-1) / weight.sum(-1).clamp_min(1)


IMAGE = ("z_coarse", "z_caption", "coverage", "z_match", "people")
U14 = (
    "z_coarse",
    "z_caption",
    "coverage",
    "z_match",
    "matched",
    "people",
    "ctx_arg",
    "ctx_support",
    "ctx_complete",
    "pair_query",
    "weak",
    "strong",
    "head",
    "view_scene",
)


class SetConjunction(nn.Module):
    """Deep-set scorer: pair evidence -> pooled over people -> joined with image evidence.

    phi embeds each (reference person, image person) pair; the embeddings are
    pooled over the image people (mean with an all-zero NULL person, and max) and
    averaged over the reference people; rho reads the pooled vector together
    with the raw image-level evidence and returns the residual on S_D.
    """

    def __init__(self, columns, image, width=8, hidden=32, use_people=True, low=False):
        super().__init__()
        self.columns, self.use_people, self.low = list(columns), use_people, low
        self.phi = nn.Sequential(
            nn.Linear(len(columns), 16), nn.GELU(), nn.Linear(16, width), nn.GELU()
        )
        size = ((4 if low else 2) * width if use_people else 0) + image
        self.rho = nn.Sequential(
            nn.Linear(size, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, pairs, valid, reference, stats, image):
        parts = [image]
        if self.use_people:
            x = (pairs[..., self.columns] - stats[0]) / stats[1]
            keep = valid[:, :, None, :, None]
            e = self.phi(x) * keep
            count = valid.sum(-1)[:, :, None, None].float()
            pooled = torch.cat((e.sum(3) / (count + 1), e.amax(3)), -1)
            weight = reference[:, None, :, None].float()
            mean = (pooled * weight).sum(2) / weight.sum(2).clamp_min(1)
            parts.append(mean)
            if self.low:
                # Weakest reference person: a conjunction across Subjects and members.
                least = pooled.masked_fill(weight == 0, float("inf")).amin(2)
                parts.append(torch.where(torch.isinf(least), mean, least))
        return self.out(self.rho(torch.cat(parts, -1)))[..., 0]


def pair_loss(scores, full):
    diff = scores[:, :, None] - scores[:, None, :]
    weight = (full[:, :, None] & ~full[:, None, :]).float()
    per_list = (F.softplus(-diff) * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(
        1
    )
    use = weight.sum((1, 2)) > 0
    return per_list[use].mean()


def fit(runs, masks, columns, steps, seed=0, kind="person"):
    torch.manual_seed(seed)
    parts = []
    for run, mask in zip(runs, masks):
        pair = (
            run["valid"][mask][:, :, None, :] & run["reference"][mask][:, None, :, None]
        )
        parts.append(run["pairs"][mask][pair][:, list(columns)])
    flat = torch.cat(parts)
    stats = (flat.mean(0), flat.std(0).clamp_min(1e-6))
    key = {
        "person": None,
        "sets": "image",
        "sets-low": "image",
        "image": "image",
        "columns": "u14",
    }[kind]
    if kind == "person":
        model = PersonConjunction(columns).to(DEV)
    else:
        model = SetConjunction(
            columns,
            runs[0][key].shape[-1],
            use_people=kind in ("sets", "sets-low"),
            low=kind == "sets-low",
        ).to(DEV)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    pools = [m.nonzero().flatten() for m in masks]
    for _ in range(steps):
        loss = 0.0
        for run, pool in zip(runs, pools):
            pick = pool[torch.randperm(len(pool), device=DEV)[:96]]
            args = (
                run["pairs"][pick],
                run["valid"][pick],
                run["reference"][pick],
                stats,
            )
            term = model(*args) if kind == "person" else model(*args, run[key][pick])
            loss = loss + pair_loss(run["base"][pick] + term, run["full"][pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.kind, model.key = kind, key
    return model.eval(), stats


@torch.no_grad()
def score(model, stats, run, exchange=False):
    pairs = run["pairs"]
    if exchange:  # every person gets the condition evidence of the next person
        pairs = pairs.clone()
        pairs[..., 1:3] = pairs[..., 1:3].roll(1, dims=3)
    out = torch.zeros_like(run["base"])
    for start in range(0, len(out), 64):
        s = slice(start, start + 64)
        args = (pairs[s], run["valid"][s], run["reference"][s], stats)
        if model.kind == "person":
            out[s] = model(*args)
        else:
            out[s] = model(*args, run[model.key][s])
    return (run["base"] + out).cpu()


def main():
    person, packs_dir, prefix = sys.argv[1:4]
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    packs = load(packs_dir, "train")
    runs = []
    for seed, pack in zip((0, 21), packs):
        slim = torch.load(f"{person}/train-{seed}.pt", map_location="cpu")
        runs.append(
            {
                "pairs": slim["pairs"].float().to(DEV),
                "valid": slim["valid"].to(DEV),
                "reference": slim["reference"].to(DEV),
                "base": pack["base_d"].to(DEV),
                "full": pack["full"].to(DEV),
                "image": pack["x"][..., [pack["names"].index(n) for n in IMAGE]].to(
                    DEV
                ),
                "u14": pack["x"][..., [pack["names"].index(n) for n in U14]].to(DEV),
            }
        )
    for key in ("image", "u14"):
        flat = torch.cat([r[key].flatten(0, 1) for r in runs])
        mean, std = flat.mean(0), flat.std(0).clamp_min(1e-6)
        for r in runs:
            r[key] = (r[key] - mean) / std
    cases, albums = packs[0]["cases"], packs[0]["albums"]
    locked = seed_mean(packs, [p["base_locked"] for p in packs])
    plain = seed_mean(packs, [p["base_d"] for p in packs])
    unique = sorted(set(albums.tolist()))
    fold = np.array([unique.index(a) % FOLDS for a in albums])
    report = {
        "steps": steps,
        "S_D only": summarize(plain, cases),
        "locked": summarize(locked, cases),
        "variants": {},
    }
    everything = [
        torch.ones(len(r["base"]), dtype=torch.bool, device=DEV) for r in runs
    ]
    models = {}
    for name, (columns, kind) in VARIANTS.items():
        held = [r["base"].clone().cpu() for r in runs]
        mixed = [r["base"].clone().cpu() for r in runs]
        for k in range(FOLDS):
            keep = torch.tensor(fold != k, device=DEV)
            out = torch.tensor(fold == k)
            model, stats = fit(runs, [keep, keep], columns, steps, kind=kind)
            for j, run in enumerate(runs):
                held[j][out] = score(model, stats, run)[out]
                mixed[j][out] = score(model, stats, run, exchange=True)[out]
        entry = {}
        for tag, values in (
            ("crossfit", held),
            ("crossfit, condition exchanged between people", mixed),
        ):
            per_query = seed_mean(packs, values)
            row = summarize(per_query, cases)
            row["delta_full_vs_S_D"] = paired_ci(
                per_query["full_ap"] - plain["full_ap"], albums
            )
            row["delta_full_vs_locked"] = paired_ci(
                per_query["full_ap"] - locked["full_ap"], albums
            )
            entry[tag] = row
        report["variants"][name] = entry
        r = entry["crossfit"]
        x = entry["crossfit, condition exchanged between people"]
        print(
            f"{name:20s} TRAIN 480 cross-fit Full {r['full_map']:.2f} vs S_D {r['delta_full_vs_S_D']} vs locked {r['delta_full_vs_locked']}"
            f" | IND {r['INDIVIDUAL']:.2f} GRP {r['GROUP']:.2f} DUAL {r['DUAL']:.2f} REL {r['RELATIONAL']:.2f} ID {r['id_r1']:.2f}"
            f" | exchanged: Full {x['full_map']:.2f} DUAL {x['DUAL']:.2f}",
            flush=True,
        )
        model, stats = fit(runs, everything, columns, steps, kind=kind)
        models[name] = {
            "state": {k: v.cpu() for k, v in model.state_dict().items()},
            "stats": [s.cpu() for s in stats],
            "columns": list(columns),
            "kind": kind,
        }
        json.dump(report, open(prefix + ".json", "w"), indent=1)
        torch.save(models, prefix + ".pt")


if __name__ == "__main__":
    main()
