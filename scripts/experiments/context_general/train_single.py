"""Single-Subject reasoner (INDIVIDUAL and GROUP): bound evidence versus other people.

The sentence (one anonymized Subject) is compared with the crops of the Subject's
member people; other people of the same image give counterfactual bindings.

    H(binding) = scale * w . [tight, wide, upper, scene] + U(box)^T Q(sentence)

One head serves the bound members and every counterfactual person. Fit on
canonical TRAIN groups with a listwise loss and a binding contrast (the members
of a Full Positive must beat the other people of the same image).

Usage: python -m scripts.experiments.context_general.train_single <name>
       [--skip-cohorts]
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rcr.proposed.ranking import rerank_topm
from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_general.build_plan_all import MEMBERS, OTHERS
from scripts.experiments.context_general.heads import group_ap, group_zscore, listwise
from scripts.experiments.context_optim.common import OUT as OPTIM
from scripts.experiments.context_optim.common import Cohort, summary

COMPONENTS = ("tight", "wide", "upper", "scene")


def load_bank():
    base = torch.load(
        OPTIM / "regions/views-768.pt", map_location="cpu", weights_only=True
    )
    more = torch.load(RUN / "people-views.pt", map_location="cpu", weights_only=True)
    return F.normalize(torch.cat((base["vectors"], more["vectors"])).float(), dim=-1)


def unary(boxes):
    """[N,4] normalized box -> centre, size and area features."""
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    return torch.stack((cx - 0.5, cy - 0.5, w, h, (w * h).sqrt()), -1)


class Single(nn.Module):
    def __init__(self, rank=4, geometry=True):
        super().__init__()
        self.weights = nn.Parameter(torch.tensor([0.2, 1.0, 0.7, -1.5]))
        self.scale = nn.Parameter(torch.tensor(10.0))
        self.geometry = geometry
        if geometry:
            self.box = nn.Linear(5, rank)
            self.sentence = nn.Linear(768, rank, bias=False)
            nn.init.normal_(self.box.weight, std=0.5)
            nn.init.normal_(self.sentence.weight, std=0.02)

    def forward(self, components, sentence=None, boxes=None):
        h = self.scale * (components * self.weights).sum(-1)
        if self.geometry and boxes is not None:
            h = h + (torch.tanh(self.box(unary(boxes))) * self.sentence(sentence)).sum(
                -1
            )
        return h


class Evidence:
    def __init__(self, bank, texts):
        self.bank, self.texts = bank, F.normalize(texts.float(), dim=-1)

    def read(self, ints, text, image, first):
        """Bound components [N,4], counterfactual ones [N,OTHERS,4] and their mask."""
        t = self.texts[ints[:, text]]
        members = ints[:, first : first + MEMBERS]
        rest = ints[:, first + MEMBERS : first + MEMBERS + OTHERS]
        scene = (self.bank[ints[:, image], 0] * t).sum(-1)

        def cosines(rows):
            valid = rows.ge(0)
            views = self.bank[rows.clamp_min(0)]  # [N,K,3,768]
            cos = torch.einsum("nkvd,nd->nkv", views, t)
            return cos, valid

        cos, valid = cosines(members)
        weight = valid.float() / valid.float().sum(-1, keepdim=True).clamp_min(1)
        bound = torch.cat(((cos * weight[..., None]).sum(1), scene[:, None]), -1)
        other, other_valid = cosines(rest)
        other = torch.cat((other, scene[:, None, None].expand(-1, OTHERS, 1)), -1)
        return bound, other, other_valid, t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--bind", type=float, default=1.0)
    parser.add_argument("--decay", type=float, default=0.003)
    parser.add_argument("--no-geometry", action="store_true")
    parser.add_argument("--skip-cohorts", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    (RUN / "heads").mkdir(exist_ok=True)
    texts = torch.load(PLAN / "single-text-vectors.pt", weights_only=False)["vectors"]
    evidence = Evidence(load_bank(), texts)
    train = torch.load(PLAN / "single-train.pt", weights_only=False)
    ints, geometry = train["ints"], train["geometry"]
    group, labels = ints[:, 0], ints[:, -1].float()
    bound, other, other_valid, sentence = evidence.read(ints, 1, 2, 3)
    groups = len(train["groups"])
    albums = sorted({g["album"] for g in train["groups"]})
    held_groups = torch.tensor(
        [g["album"] in set(albums[::5]) for g in train["groups"]]
    )
    held = held_groups[group]
    is_group = torch.tensor([g["case"] == "GROUP" for g in train["groups"]])[group]
    offset = group_zscore(bound[:, 3], group, groups)  # sentence vs full image

    def fit(mask):
        head = Single(geometry=not args.no_geometry)
        decay = [p for n, p in head.named_parameters() if n not in ("weights", "scale")]
        optimizer = torch.optim.Adam(
            [
                {"params": [head.weights, head.scale]},
                {"params": decay, "weight_decay": args.decay},
            ],
            lr=0.02,
        )
        g = torch.unique(group[mask], return_inverse=True)[1]
        count = int(g.max()) + 1
        b, o, ov, s, geo, y = (
            x[mask] for x in (bound, other, other_valid, sentence, geometry, labels)
        )
        for _ in range(args.steps):
            h = head(b, s, geo)
            loss = listwise(offset[mask] + h, g, y, count)
            if args.bind:
                # Counterfactual people carry no box term: appearance decides.
                margin = head(b)[:, None] - head(o)
                use = ov & (y > 0)[:, None]
                loss = loss + args.bind * F.softplus(-margin[use]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return head

    def metrics(head, mask):
        with torch.no_grad():
            h = head(bound, sentence, geometry)
            margin = head(bound)[:, None] - head(other)
        out = {}
        for tag, use in (("INDIVIDUAL", ~is_group & mask), ("GROUP", is_group & mask)):
            pos = (use & (labels > 0))[:, None] & other_valid
            out[tag] = {
                "cosine": group_ap(offset[use], group[use], labels[use]),
                "h": group_ap(h[use], group[use], labels[use]),
                "cosine+h": group_ap((offset + h)[use], group[use], labels[use]),
                "binding_vs_others": round(float((margin[pos] > 0).float().mean()), 4),
            }
        return out

    split = fit(~held)
    result = {
        "args": vars(args),
        "held": metrics(split, held),
        "fit": metrics(split, ~held),
    }
    print("held", json.dumps(result["held"]))
    print("fit ", json.dumps(result["fit"]))
    head = fit(torch.ones_like(held))
    result["weights"] = dict(
        zip(COMPONENTS, [round(float(w), 3) for w in head.weights], strict=True)
    )
    result["scale"] = round(float(head.scale), 3)
    print("weights", result["weights"], "scale", result["scale"])
    torch.save(
        {"head": head.state_dict(), "result": result}, RUN / f"heads/{args.name}.pt"
    )
    if not args.skip_cohorts:
        result["retrieval"] = cohorts(head, evidence)
    (RUN / f"heads/{args.name}.json").write_text(json.dumps(result, indent=1))


def gate_features(cohort, q, m):
    """Frozen identity evidence of supported candidates: match, identity z, coverage."""
    out = cohort.output
    return torch.stack(
        (
            out["matched_identity"][q, m],
            out["components"][q, m, 0],
            out["coverage"][q, m],
        ),
        -1,
    ).float()


def fit_gate(plans):
    """Logistic identity gate on TRAIN: P(candidate shows the Subject's identity)."""
    xs, ys = [], []
    for cohort, plan in plans:
        q, m = plan["ints"][:, 0], plan["ints"][:, 1]
        xs.append(gate_features(cohort, q, m))
        ys.append(cohort.same[q, m].float())
    x, y = torch.cat(xs), torch.cat(ys)
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    w = torch.zeros(4, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=200)
    z = torch.cat(((x - mean) / std, torch.ones(len(x), 1)), -1)

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z @ w, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return {"mean": mean, "std": std, "w": w.detach()}


def apply_gate(gate, cohort, q, m):
    x = (gate_features(cohort, q, m) - gate["mean"]) / gate["std"]
    return torch.sigmoid(torch.cat((x, torch.ones(len(x), 1)), -1) @ gate["w"])


def cohorts(head, evidence, lambdas=(0.72, 1.44, 2.88)):
    """Add lambda * g * tanh((H_bound - median_q H_unbound) / sigma) to these queries.

    g is the identity gate calibrated on TRAIN; H_unbound averages the bound
    members and the counterfactual people of the same image.
    """
    report = {}
    loaded = {
        name: [
            (c, torch.load(PLAN / f"single-{c.key}.pt", weights_only=False))
            for c in (Cohort(name, s) for s in (0, 21))
        ]
        for name in ("train", "dev", "confirm", "extra")
    }
    gate = fit_gate(loaded["train"])
    report["gate"] = {k: [round(float(v), 4) for v in t] for k, t in gate.items()}
    print("identity gate", report["gate"], flush=True)
    for name, pairs in loaded.items():
        runs = [c for c, _ in pairs]
        base = [c.measure() for c in runs]
        readouts = []
        for c, plan in pairs:
            ints = plan["ints"]
            b, o, ov, s = evidence.read(ints, 2, 3, 4)
            with torch.no_grad():
                hb = head(b, s, plan["geometry"])
                ho = head(o)
            unbound = (hb + (ho * ov).sum(-1)) / (1 + ov.float().sum(-1))
            q, m = ints[:, 0], ints[:, 1]
            shape = c.output["base_scores"].shape
            bound_map = torch.zeros(shape)
            unbound_map = torch.full(shape, float("nan"))
            bound_map[q, m], unbound_map[q, m] = hb, unbound
            center = unbound_map.nanmedian(1).values.nan_to_num(0)
            readout = torch.zeros(shape)
            readout[q, m] = ((hb - center[q]) / c.sigma).tanh() * apply_gate(
                gate, c, q, m
            )
            readouts.append(readout)
        for lam in lambdas:
            metrics = []
            for c, readout in zip(runs, readouts, strict=True):
                scores = c.output["final_scores"] + lam * readout
                ranks = rerank_topm(
                    c.output["coarse_rankings"], c.output["coarse_topm"], scores
                )
                metrics.append(c.measure({**c.output, "rankings": ranks}))
            effects = summary(runs, metrics, base)["full_ap"]
            row = {
                case: {
                    "mean": round(100 * effects[case]["mean"], 3),
                    "ci95": [round(100 * x, 3) for x in effects[case]["ci95"]],
                    "seeds": [round(100 * x, 3) for x in effects[case]["seed_means"]],
                }
                for case in ("all", "INDIVIDUAL", "GROUP")
                if case in effects
            }
            report[f"{name} lambda {lam}"] = row
            print(
                f"{name} lambda {lam}: "
                + " ".join(f"{k} {v['mean']:+.2f} {v['ci95']}" for k, v in row.items()),
                flush=True,
            )
    return report


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
