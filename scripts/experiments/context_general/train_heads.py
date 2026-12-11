"""Fit the light head on TRAIN-large and score it as the context H on every cohort.

Usage: python -m scripts.experiments.context_general.train_heads <views arm> <name>
       [--no-geometry] [--steps N] [--decay X] [--skip-cohorts]
Writes runs/rcr-context-general-20261207/heads/<name>.{pt,json}.
"""

import argparse
import json

import torch
import torch.nn.functional as F

from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_general.evaluate import Runs, line, pair_counts
from scripts.experiments.context_general.heads import (
    COMPONENTS,
    Evidence,
    Head,
    geometry_features,
    group_ap,
    group_zscore,
    listwise,
)
from scripts.experiments.context_optim.common import OUT as OPTIM

SCALES = (0.5, 1.0, 2.0)


def load_bank():
    saved = torch.load(
        OPTIM / "regions/views-768.pt", map_location="cpu", weights_only=True
    )
    return F.normalize(saved["vectors"].float(), dim=-1)


def inputs(evidence, ints, geometry, text, first):
    bound, swapped, role, sentence = evidence.components(
        ints[:, text],
        ints[:, first],
        ints[:, first + 1],
        ints[:, first + 2],
        ints[:, first + 3],
    )
    anti, sym = geometry_features(geometry)
    return {
        "bound": bound,
        "swapped": swapped,
        "role": role,
        "sentence": sentence,
        "anti": anti,
        "sym": sym,
    }


GAIN = 1.0


def predict(head, x, order="bound"):
    sign = 1.0 if order == "bound" else -1.0
    return head(x[order], x["role"], x["sentence"], sign * x["anti"], x["sym"], GAIN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("views")
    parser.add_argument("name")
    parser.add_argument("--no-geometry", action="store_true")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--decay", type=float, default=1e-2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--bind", type=float, default=0.0)
    parser.add_argument("--split-gradients", action="store_true")
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--gate", type=float, default=None)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--pca", type=int, default=0)
    parser.add_argument("--l1", type=float, default=0.0)
    parser.add_argument("--skip-cohorts", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    (RUN / "heads").mkdir(exist_ok=True)
    saved = torch.load(
        RUN / f"arms/{args.views}.pt", map_location="cpu", weights_only=False
    )
    bank = load_bank()
    evidence = Evidence(saved["vectors"], bank)
    train = torch.load(PLAN / "trainlarge.pt", weights_only=False)
    col = {n: k for k, n in enumerate(train["columns"])}
    ints, geometry = train["ints"], train["geometry"]
    x = inputs(evidence, ints, geometry, col["text"], col["person_a"])
    group, labels = ints[:, col["group"]], ints[:, col["label"]].float()
    groups = len(train["groups"])
    albums = sorted({g["album"] for g in train["groups"]})
    held_groups = torch.tensor(
        [g["album"] in set(albums[::5]) for g in train["groups"]]
    )
    held = held_groups[group]
    dual = torch.tensor([g["case"] == "DUAL" for g in train["groups"]])[group]
    cosine = (
        bank[ints[:, col["image"]], 0] * evidence.views[ints[:, col["text"]], 2]
    ).sum(-1)
    offset = group_zscore(cosine, group, groups)

    def fit(mask, steps):
        head = Head(
            rank=args.rank,
            geometry=not args.no_geometry,
            gated=args.gate is not None,
            mixed=args.mixed,
            pca=args.pca,
        )
        unique = ints[:, col["text"]].unique()
        views = evidence.views[unique]
        head.set_bases(views[:, 0] - views[:, 1], views[:, 2])
        free = ("weights", "scale", "directed_gain")
        decay = [p for n, p in head.named_parameters() if n not in free]
        optimizer = torch.optim.Adam(
            [
                {"params": [head.weights, head.scale, head.directed_gain]},
                {"params": decay, "weight_decay": args.decay},
            ],
            lr=0.02,
        )
        sub = {k: v[mask] for k, v in x.items()}
        g = torch.unique(group[mask], return_inverse=True)[1]
        count = int(g.max()) + 1
        head.train()
        for _ in range(steps):
            h = predict(head, sub)
            if args.split_gradients and head.geometry:
                # Ranking trains the appearance mix; the directed geometry learns
                # only from the binding contrast of Full Positives.
                directed = head.directed(sub["role"], sub["anti"])
                _, gain = head.mix(sub["sentence"])
                ranked = h - gain * directed + gain * directed.detach()
                loss = listwise(offset[mask] + ranked, g, labels[mask], count)
                positive = labels[mask] > 0
                loss = loss + args.bind * F.softplus(-2 * directed[positive]).mean()
                loss = loss + args.l1 * directed.abs().mean()
                if args.gate is not None:
                    loss = loss + args.gate * head.gate_value(sub["role"]).mean()
            else:
                loss = listwise(offset[mask] + h, g, labels[mask], count)
                if args.bind:
                    margin = (h - predict(head, sub, "swapped"))[labels[mask] > 0]
                    loss = loss + args.bind * F.softplus(-margin).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return head.eval()

    def metrics(head, mask):
        with torch.no_grad():
            h, hs = predict(head, x), predict(head, x, "swapped")
        out = {}
        for tag, use in (("DUAL", dual & mask), ("REL", ~dual & mask)):
            pos = use & (labels > 0)
            out[tag] = {
                "cosine": group_ap(offset[use], group[use], labels[use]),
                "h": group_ap(h[use], group[use], labels[use]),
                "cosine+h": group_ap((offset + h)[use], group[use], labels[use]),
                "binding": round(float(((h - hs)[pos] > 0).float().mean()), 4),
            }
        return out

    split = fit(~held, args.steps)
    global GAIN
    GAIN = args.gain
    result = {
        "views": args.views,
        "args": vars(args),
        "held": metrics(split, held),
        "fit": metrics(split, ~held),
    }
    print("held", json.dumps(result["held"]))
    print("fit ", json.dumps(result["fit"]))
    head = fit(torch.ones_like(held), args.steps)
    result["weights"] = dict(
        zip(COMPONENTS, [round(float(w), 3) for w in head.weights], strict=True)
    )
    result["scale"] = round(float(head.scale), 3)
    print("weights", result["weights"], "scale", result["scale"])
    torch.save(
        {"head": head.state_dict(), "result": result}, RUN / f"heads/{args.name}.pt"
    )
    if not args.skip_cohorts:
        runs = Runs()
        result["retrieval"], result["pairs"] = {}, {}

        def provider(cohort):
            cands = runs.cands[cohort.key]
            xc = inputs(evidence, cands["ints"], cands["geometry"], 2, 3)
            with torch.no_grad():
                return runs.scatter(
                    cohort, predict(head, xc), predict(head, xc, "swapped")
                )

        for scale in SCALES:
            rows = runs.effects(provider, scale, raw=True)
            result["retrieval"][f"raw x{scale}"] = rows
            print(line(f"{args.name} raw x{scale}", rows), flush=True)
        rows = runs.effects(provider, 1.0)
        result["retrieval"]["z w1.0"] = rows
        print(line(f"{args.name} z w1.0", rows), flush=True)
        result["hard_pairs"] = runs.hard_pairs(provider)
        print("   hard pairs", result["hard_pairs"], flush=True)
        for key, pairs in runs.pairs.items():
            if not len(pairs["ints"]):
                continue
            pure = pairs["ints"][:, 8].bool()
            with torch.no_grad():
                positive = predict(
                    head, inputs(evidence, pairs["ints"], pairs["geometry"], 2, 4)
                )
                negative = predict(
                    head, inputs(evidence, pairs["ints"], pairs["geometry"], 3, 4)
                )
            checks = pair_counts(positive - negative, pure)
            result["pairs"][key] = checks
            print(
                f"   pairs {key}: all {checks['all']['correct']}/{checks['all']['n']}"
                f" pure {checks['pure']['correct']}/{checks['pure']['n']}"
                f" rewrite {checks['rewrite']['correct']}/{checks['rewrite']['n']}",
                flush=True,
            )
    (RUN / f"heads/{args.name}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
