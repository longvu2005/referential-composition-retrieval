"""Paired context-only replay on the production D+A4 pilot exports."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rcr.proposed.ranking import rerank_topm
from scripts.experiments.context_general.build_plan import PLAN
from scripts.experiments.context_general.build_plan import RUN as GENERAL
from scripts.experiments.context_general.evaluate_all import pair_h, single_readout
from scripts.experiments.context_general.heads import Evidence, load_head
from scripts.experiments.context_general.search_single import FastAP
from scripts.experiments.context_general.train_heads import load_bank
from scripts.experiments.context_general.train_single import Evidence as SingleEvidence
from scripts.experiments.context_general.train_single import Single
from scripts.experiments.context_general.train_single import load_bank as single_bank
from scripts.experiments.context_optim.common import OUT as OPTIM
from scripts.experiments.context_optim.common import (
    ROOT,
    Cohort,
    load_torch,
    per_query,
    summary,
)
from scripts.experiments.context_optim.pool import Banks, gfpr_pool
from scripts.experiments.context_optim.recipe import compose
from scripts.experiments.context_reasoner.diagnose import paired_ci

RUN = ROOT / "runs/rcr-context-binding-20261207"
COHORTS = ("train", "dev", "confirm", "extra")
SEEDS = (0, 21)
CASES = ("RELATIONAL", "DUAL", "INDIVIDUAL", "GROUP")
LAMBDAS = (0.0, 0.72, 1.44, 2.88, 5.76)
GAINS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def archive(cohorts, out_dir):
    """Independently replay the archived H and the frozen single-Subject addend."""
    args = json.loads((GENERAL / "unified-configs-final.json").read_text())
    single = args["A4 + single final"]
    sgts = args["SGTS pair only, unified readout"]
    views = load_torch(GENERAL / f"arms/{sgts['views']}.pt")["vectors"]
    pair_state = load_torch(GENERAL / f"heads/{sgts['head']}.pt")["head"]
    evidence, head = Evidence(views, load_bank()), load_head(pair_state)
    person_text = load_torch(PLAN / "single-text-vectors.pt")["vectors"]
    person_evidence = SingleEvidence(single_bank(), person_text)
    person = Single(geometry=False).eval()
    person.load_state_dict(load_torch(GENERAL / f"heads/{single['single']}.pt")["head"])
    banks = Banks()
    recipe = json.loads((OPTIM / "recipe-lock.json").read_text())["recipe"]
    for cohort in cohorts:
        path = out_dir / f"h-{cohort.key}.pt"
        if path.exists():
            continue
        pool = gfpr_pool(cohort, SEEDS.index(cohort.seed), banks)
        hs3 = compose(pool, recipe, cohort.sigma)
        hsgts = pair_h(cohort, evidence, head, "raw")
        plan = load_torch(PLAN / f"cands-{cohort.key}.pt")
        q, m = plan["ints"][:, :2].T
        support = torch.zeros_like(cohort.context)
        support[q, m] = True
        if not torch.equal(support, cohort.context):
            raise ValueError(f"{cohort.key}: SGTS and A4 candidate support differ")
        add = single["lambda"] * single_readout(
            cohort,
            load_torch(PLAN / f"single-{cohort.key}.pt"),
            person_evidence,
            person,
            None,
            tau=single["tau"],
            fallback=single["fallback"],
        )
        h = {
            "a4": cohort.a4,
            "s3h": hs3,
            "sgts": hsgts,
            "sgts_archive_z": pair_h(cohort, evidence, head, "total"),
            "single": add,
            "support": support,
            "sample_ids": cohort.output["sample_ids"],
        }
        torch.save(h, path)
        print(
            f"{cohort.key}: {int(support.sum())} candidates with identical support",
            flush=True,
        )


def center(h, support):
    unbound = h.mean(-1)
    median = unbound.masked_fill(~support, torch.nan).nanmedian(1).values.nan_to_num()
    even = (unbound - median[:, None]).masked_fill(~support, 0)
    odd = ((h[..., 0] - h[..., 1]) / 2).masked_fill(~support, 0)
    return even, odd


def normalize(even, odd, support, mode, train_scale):
    if mode == "raw":
        return (even + odd) / train_scale
    mass = support.sum(1).clamp_min(1)
    # The same deviation over both assignments is applied to both parities.
    mean = even.sum(1) / mass
    variance = (even.square() + odd.square()).sum(1) / mass - mean.square()
    return (even + odd) / variance.clamp_min((0.15 * train_scale) ** 2).sqrt()[:, None]


def pair_concordance(values, cohort):
    """Image-level diagnostic on benchmark labels conditional on complete support."""
    results = {}
    for case in CASES[:2]:
        accuracy, ap, counts, query_ids = [], [], [], []
        for i in np.flatnonzero(cohort.cases == case):
            full = cohort.full[i] & cohort.context[i]
            diff = cohort.same[i] & ~cohort.full[i] & cohort.context[i]
            if not full.any() or not diff.any():
                continue
            pairs = values[i, full][:, None] - values[i, diff]
            accuracy.append(
                float((pairs.gt(1e-7).float() + 0.5 * pairs.abs().le(1e-7)).mean())
            )
            mask = full | diff
            rank = values[i, mask].argsort(descending=True, stable=True)
            label = full[mask][rank]
            ap.append(
                float((label.cumsum(0) / torch.arange(1, len(label) + 1))[label].mean())
            )
            counts.append(pairs.numel())
            query_ids.append(cohort.output["sample_ids"][i])
        results[case] = {
            "queries": len(accuracy),
            "comparisons": sum(counts),
            "auc": float(np.mean(accuracy)) if accuracy else None,
            "support_ap": float(np.mean(ap)) if ap else None,
            "per_query": dict(zip(query_ids, accuracy, strict=True)),
        }
    return results


def swap_stats(margins):
    wins, losses = margins.gt(1e-6), margins.lt(-1e-6)
    total = len(margins)
    return {
        "n": total,
        "wins": int(wins.sum()),
        "losses": int(losses.sum()),
        "ties": total - int(wins.sum() + losses.sum()),
        "accuracy_half_ties": (total + int(wins.sum()) - int(losses.sum()))
        / (2 * total)
        if total
        else None,
    }


class Replay:
    def __init__(self, cohort, h):
        self.cohort = cohort
        self.h = h
        output = cohort.output
        self.d, self.g = output["base_scores"], output["confidence"]
        self.base = (
            self.d + output["score_config"]["recipe"]["identity_weight"] * self.g
        )
        self.metric = cohort.measure()
        self.ap = FastAP(cohort)
        np.testing.assert_allclose(
            self.ap(output["final_scores"]), per_query(self.metric), atol=1e-7
        )

    def score(self, signal, gate, weight, gain, single=False):
        confidence = self.g if gate else 1.0
        scores = self.base + (weight * confidence) * (gain * signal).tanh()
        return scores + self.h["single"] if single else scores

    def exact(self, h):
        return self.base + (1.44 * self.g) * self.cohort.readout(h)

    def evaluate(self, scores):
        c = self.cohort
        ranks = rerank_topm(
            c.output["coarse_rankings"], c.output["coarse_topm"], scores
        )
        return c.measure({**c.output, "rankings": ranks}), ranks


def compact(metrics):
    rows = metrics["per_query"]
    keys = ("full_ap", "same_id_ap", "id_r1", "full_r1")
    metric = {key: float(np.mean([r[key] for r in rows])) for key in keys}
    metric["by_case"] = {
        case: {
            key: float(np.mean([r[key] for r in rows if r["case_type"] == case]))
            for key in keys
        }
        for case in CASES
        if any(r["case_type"] == case for r in rows)
    }
    metric["macro_full_ap"] = float(
        np.mean([r["full_ap"] for r in metric["by_case"].values()])
    )
    return metric


def evaluate(scores, replays, out_dir, label):
    metrics, absolute, rows = [], {}, {}
    for replay, score in zip(replays, scores, strict=True):
        c = replay.cohort
        metric, ranks = replay.evaluate(score)
        metrics.append(metric)
        absolute[c.key] = compact(metric)
        rows[c.key] = {
            "sample_ids": c.output["sample_ids"],
            "gallery_ids": c.output["gallery_ids"],
            "rankings": ranks.to(torch.int32),
            "scores": score,
            "per_query": metric["per_query"],
            "baseline": str(c.path),
            "provenance": c.output["provenance"],
        }
    torch.save(rows, out_dir / f"{label}.pt")
    cohorts = [r.cohort for r in replays]
    references = [r.metric for r in replays]
    effect = summary(cohorts, metrics, references)
    row = {"absolute": absolute, "paired_vs_a4": effect}
    delta = effect["full_ap"]
    print(
        f"{cohorts[0].name:7s} {label:32s} Δ Full {100 * delta['all']['mean']:+.2f} "
        f"REL {100 * delta['RELATIONAL']['mean']:+.2f} "
        f"DUAL {100 * delta['DUAL']['mean']:+.2f}",
        flush=True,
    )
    return row


def training_scale(replays, h_name):
    chunks = []
    for r in replays:
        mask = r.cohort.context
        even, odd = center(r.h[h_name], mask)
        chunks.append(even[mask].square() + odd[mask].square())
    return max(float(torch.cat(chunks).mean().sqrt()), 1e-5)


def factorial(cohorts, destination):
    destination.mkdir(parents=True, exist_ok=True)
    raw = destination / "raw"
    raw.mkdir(exist_ok=True)
    archive([c for runs in cohorts.values() for c in runs], raw)
    runs = {
        name: [Replay(c, load_torch(raw / f"h-{c.key}.pt")) for c in cs]
        for name, cs in cohorts.items()
    }
    train = runs["train"]
    pair = np.isin(train[0].cohort.cases, CASES[:2])
    report = {"calibration": {}, "anchors": {}, "raw_rank": {}, "factorial": {}}
    for name, replays in runs.items():
        out = destination / name
        out.mkdir(exist_ok=True)
        for arm in (
            "d",
            "d_with_confidence",
            "a4",
            "a4_single",
            "s3h_single",
            "sgts_single",
        ):
            scores = []
            for r in replays:
                if arm == "d":
                    score = r.d
                elif arm == "d_with_confidence":
                    score = r.base
                elif arm.startswith("sgts"):
                    score = r.base + 5.6448 * r.cohort.readout(0.0426 * r.h["sgts"])
                else:
                    score = r.exact(r.h[arm.split("_")[0]])
                if arm == "a4":
                    archived = r.cohort.output["final_scores"]
                    torch.testing.assert_close(score, archived, rtol=1e-6, atol=1e-6)
                    _, ranks = r.evaluate(score)
                    if not torch.equal(ranks, r.cohort.output["rankings"]):
                        raise ValueError(
                            f"{r.cohort.key}: locked rankings fail to replay exactly"
                        )
                    score = archived
                scores.append(
                    score + r.h["single"] if arm.endswith("_single") else score
                )
            report["anchors"].setdefault(name, {})[arm] = evaluate(
                scores, replays, out, arm
            )
        for r in replays:
            c = r.cohort
            plan = load_torch(PLAN / f"pairs-{c.key}.pt")["ints"]
            q, m = plan[plan[:, 8].bool(), :2].T
            row = report["raw_rank"][c.key] = {}
            for label in ("a4", "s3h", "sgts"):
                even, odd = center(r.h[label], c.context)
                row[label] = {
                    "pure_swap": {
                        case: swap_stats(2 * odd[q, m][np.isin(c.cases[q], case)])
                        for case in CASES[:2]
                    },
                    "same_id": {
                        k: pair_concordance(v, c)
                        for k, v in (("full", even + odd), ("even", even), ("odd", odd))
                    },
                    "even_rms": float(even[c.context].square().mean().sqrt()),
                    "odd_rms": float(odd[c.context].square().mean().sqrt()),
                }
    for source in ("a4", "s3h", "sgts"):
        scale = training_scale(train, source)
        for norm in ("raw", "row"):
            signals = {
                name: [
                    normalize(
                        *center(r.h[source], r.cohort.context),
                        r.cohort.context,
                        norm,
                        scale,
                    )
                    for r in replays
                ]
                for name, replays in runs.items()
            }
            for gate in (True, False):
                key = f"{source}_{norm}_{'gate' if gate else 'no_gate'}"
                tries = []
                for lam in LAMBDAS:
                    for gain in GAINS:
                        ap = np.mean(
                            [
                                r.ap(r.score(v, gate, lam, gain))
                                for r, v in zip(train, signals["train"], strict=True)
                            ],
                            0,
                        )
                        tries.append(
                            {
                                "lambda": lam,
                                "gain": gain,
                                "full_pair_ap": float(ap[pair].mean()),
                            }
                        )
                winner = max(tries, key=lambda t: t["full_pair_ap"])
                report["calibration"][key] = {
                    "train_rms": scale,
                    "grid": tries,
                    "selected": winner,
                }
                for name, replays in runs.items():
                    values = signals[name]
                    locked = {}
                    # Fixed readout coefficients isolate normalization, scale and gate.
                    for gain in (0.25, 1.0, 4.0):
                        aps = np.mean(
                            [
                                r.ap(r.score(v, gate, 1.44, gain)) - per_query(r.metric)
                                for r, v in zip(replays, values, strict=True)
                            ],
                            0,
                        )
                        c = replays[0].cohort
                        locked[str(gain)] = {
                            case: paired_ci(
                                aps[c.cases == case], c.albums[c.cases == case]
                            )
                            for case in CASES[:2]
                        }
                    selected = [
                        r.score(v, gate, winner["lambda"], winner["gain"], single=True)
                        for r, v in zip(replays, values, strict=True)
                    ]
                    row = evaluate(selected, replays, destination / name, key)
                    report["factorial"].setdefault(name, {})[key] = {
                        "fixed": locked,
                        "calibrated": row,
                    }
                write(destination / "factorial.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RUN / "phase1")
    p.add_argument("--cohorts", nargs="+", choices=COHORTS, default=COHORTS)
    args = p.parse_args()
    torch.set_num_threads(4)
    cohorts = {name: [Cohort(name, seed) for seed in SEEDS] for name in args.cohorts}
    factorial(cohorts, args.out)


if __name__ == "__main__":
    main()
