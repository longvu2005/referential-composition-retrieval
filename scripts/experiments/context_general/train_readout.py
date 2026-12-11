"""Fit the light head through the locked readout on the TRAIN cohort Top-500.

The head is trained where it is deployed: for every two-Subject TRAIN query the
final score of all 500 candidates is

    S = S_base + 0.48 g + 1.44 g tanh((H_bound - median_q H_unbound) / sigma)

with H from the head on context-supported candidates, and a listwise loss ranks
the Full Positives of the query. The directed geometry also keeps its binding
contrast on TRAIN-large Full Positives. DEV selects; CONFIRM and VAL are scored
as diagnostics.

Usage: python -m scripts.experiments.context_general.train_readout <views> <name>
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
)
from scripts.experiments.context_general.train_heads import inputs, load_bank


def forward(head, x, order="bound"):
    sign = 1.0 if order == "bound" else -1.0
    return head(x[order], x["role"], x["sentence"], sign * x["anti"], x["sym"])


def readout(h_bound, h_swapped, query, queries, sigma):
    """tanh((H_bound - median_q H_unbound)/sigma) for flat candidate rows."""
    unbound = (h_bound + h_swapped) / 2
    center = torch.zeros(queries)
    for q in query.unique().tolist():
        center[q] = unbound[query == q].median()
    return torch.tanh((h_bound - center[query]) / sigma)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("views")
    parser.add_argument("name")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--bind", type=float, default=0.5)
    parser.add_argument("--decay", type=float, default=0.003)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--no-geometry", action="store_true")
    parser.add_argument("--init")
    parser.add_argument("--scalars-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    saved = torch.load(
        RUN / f"arms/{args.views}.pt", map_location="cpu", weights_only=False
    )
    evidence = Evidence(saved["vectors"], load_bank())
    runs = Runs()
    head = Head(rank=args.rank, geometry=not args.no_geometry, mixed=args.mixed)
    if args.init:
        state = torch.load(RUN / f"heads/{args.init}.pt", weights_only=False)["head"]
        head.load_state_dict(state, strict=False)
    train = []
    for cohort in runs.cohorts["train"]:
        cands = runs.cands[cohort.key]
        ints = cands["ints"]
        out = cohort.output
        train.append(
            {
                "x": inputs(evidence, ints, cands["geometry"], 2, 3),
                "q": ints[:, 0],
                "m": ints[:, 1],
                "base": out["base_scores"] + 0.48 * out["confidence"],
                "g": out["confidence"],
                "full": cohort.full.float(),
                "sigma": cohort.sigma,
                "use": torch.tensor([c in ("RELATIONAL", "DUAL") for c in cohort.cases])
                & cohort.full.any(1),
            }
        )
    large = torch.load(PLAN / "trainlarge.pt", weights_only=False)
    col = {n: k for k, n in enumerate(large["columns"])}
    xl = inputs(
        evidence, large["ints"], large["geometry"], col["text"], col["person_a"]
    )
    positive = large["ints"][:, col["label"]] > 0
    free = ("weights", "scale", "directed_gain")
    scalars = [head.weights, head.scale, head.directed_gain]
    if args.scalars_only:
        # Projections stay as fitted on TRAIN-large; only ten scalars see the readout.
        optimizer = torch.optim.Adam(scalars, lr=0.01)
    else:
        decay = [p for n, p in head.named_parameters() if n not in free]
        optimizer = torch.optim.Adam(
            [{"params": scalars}, {"params": decay, "weight_decay": args.decay}],
            lr=0.01,
        )
    head.train(not args.scalars_only)
    for step in range(args.steps):
        loss = 0.0
        for run in train:
            hb, hs = forward(head, run["x"]), forward(head, run["x"], "swapped")
            r = readout(hb, hs, run["q"], len(run["base"]), run["sigma"])
            scores = run["base"].clone()
            scores[run["q"], run["m"]] = (
                scores[run["q"], run["m"]] + 1.44 * run["g"][run["q"], run["m"]] * r
            )
            log_p = (scores[run["use"]] / args.temperature).log_softmax(-1)
            y = run["full"][run["use"]]
            loss = loss - ((log_p * y).sum(-1) / y.sum(-1)).mean() / len(train)
        if args.bind and head.geometry and not args.scalars_only:
            directed = head.directed(xl["role"], xl["anti"])[positive]
            loss = loss + args.bind * F.softplus(-2 * directed).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            print(f"step {step + 1} loss {float(loss):.4f}", flush=True)
    head.eval()
    result = {
        "views": args.views,
        "args": vars(args),
        "retrieval": {},
        "pairs": {},
        "weights": dict(
            zip(COMPONENTS, [round(float(w), 3) for w in head.weights], strict=True)
        ),
        "scale": round(float(head.scale), 3),
        "directed_gain": round(float(head.directed_gain), 3),
    }
    print(
        "weights",
        result["weights"],
        "scale",
        result["scale"],
        "directed gain",
        result["directed_gain"],
        flush=True,
    )
    torch.save(
        {"head": head.state_dict(), "result": result}, RUN / f"heads/{args.name}.pt"
    )

    def provider(cohort):
        cands = runs.cands[cohort.key]
        x = inputs(evidence, cands["ints"], cands["geometry"], 2, 3)
        with torch.no_grad():
            return runs.scatter(cohort, forward(head, x), forward(head, x, "swapped"))

    rows = runs.effects(provider, 1.0, raw=True)
    result["retrieval"]["raw x1.0"] = rows
    print(line(f"{args.name} locked readout", rows), flush=True)
    result["hard_pairs"] = runs.hard_pairs(provider)
    print("   hard pairs", result["hard_pairs"], flush=True)
    for key, pairs in runs.pairs.items():
        if not len(pairs["ints"]):
            continue
        pure = pairs["ints"][:, 8].bool()
        with torch.no_grad():
            pos = forward(
                head, inputs(evidence, pairs["ints"], pairs["geometry"], 2, 4)
            )
            neg = forward(
                head, inputs(evidence, pairs["ints"], pairs["geometry"], 3, 4)
            )
        checks = pair_counts(pos - neg, pure)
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
