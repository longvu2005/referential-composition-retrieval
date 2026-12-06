"""Calibrate target assignment reliability on TRAIN identity labels."""

import argparse
import hashlib
from collections import Counter
from itertools import product
from statistics import fmean

import numpy as np
import torch
from audit_labels import read_canonical
from audit_ladder import Archive, Matcher, Truth, arguments
from cohorts import load_cohort
from evaluate_context import SEEDS, per_query_metric
from inputs import load, read
from ladder_ranking import estimate
from prepare_unary import album, album_components
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from summarize_unary import Components

from rcr.common.data import split_fingerprint
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import TopMSelectionEvaluator, selection_metrics
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.sampling import identity_candidate_pools


@torch.no_grad()
def features(archive, candidate, matcher, row, truth=None):
    reference = archive.det.by_id[row["query_image_id"]]
    member = candidate["membership"].gt(0)
    active = candidate["complete"][:500]
    if not active.any() or not member.sum(1).eq(1).all():
        return None
    sources = member.long().argmax(1)
    assigned = candidate["target_slots"][:500][active].long()
    targets = candidate["targets"][:500][active].long()
    similarity, valid = matcher.similarity(reference, targets)
    values = similarity[:, sources]
    diag = values.gather(2, assigned[..., None]).squeeze(-1)
    off = values.gather(2, assigned.flip(1)[..., None]).squeeze(-1)
    alternative = torch.arange(values.shape[-1])[None, None] == assigned[..., None]
    alternative |= ~valid[:, None]
    competitors = values.masked_fill(alternative, -torch.inf).amax(-1)
    head = archive.det.head_valid[archive.det.offsets[targets, None] + assigned]
    x = torch.stack(
        (
            diag.amin(-1),
            diag.mean(-1),
            (diag - competitors).amin(-1),
            (diag - off).mean(-1),
            torch.full_like(diag[:, 0], candidate["selector_confidence"] or 0.0),
            head.all(1).float(),
        ),
        dim=-1,
    )
    assert torch.isfinite(x).all()
    labels = torch.full((len(x),), -1, dtype=torch.int8)
    if truth is not None:
        groups, labels_source, _ = truth.query(row, reference)
        if all(len(group) == 1 for group in groups):
            expected = torch.cat(groups)
            owners = labels_source[sources]
            ids = truth.labels[targets[:, None], assigned]
            known = ids.gt(0).all(1) & owners.gt(0).all()
            same = ids.eq(expected).all(1) & owners.eq(expected).all()
            labels[known] = same[known].to(labels.dtype)
    return active, x, labels


def prepare(args):
    archive = Archive(args)
    canonical = (
        read_canonical(args.root / "dataset/data/final")
        if "train" in args.cohorts
        else None
    )
    truth = Truth(archive.det, canonical) if canonical else None
    folder = args.output / "round3"
    folder.mkdir(exist_ok=True)
    for family, seed in product(args.families, args.seeds):
        matcher = Matcher(archive, family, seed)
        for cohort in args.cohorts:
            data, rows, split = load_cohort(archive.pilot, archive.extra, cohort)
            ground_path = args.output / f"grounding-{family}-{cohort}-{seed}.pt"
            p = load(ground_path)
            assert p["provenance"]["fingerprint"] == split_fingerprint(data, split)
            audited = {}
            summary = Counter()
            for i, row in enumerate(rows):
                candidate = p["arms"]["residual"].get(row["sample_id"])
                if candidate is None:
                    continue
                evidence = features(
                    archive,
                    candidate,
                    matcher,
                    row,
                    truth if cohort == "train" else None,
                )
                if evidence is None:
                    continue
                support, x, y = evidence
                audited[i] = {
                    "support": support,
                    "x": x,
                    "label": y,
                    "album": album(row["query_image_id"]),
                }
                summary["positive"] += int((y == 1).sum())
                summary["wrong"] += int((y == 0).sum())
                summary["covered"] += len(y)
            name = f"trust-{family}-{cohort}-{seed}"
            save_torch(
                {
                    "rows": audited,
                    "counts": dict(summary),
                    "fingerprint": p["provenance"]["fingerprint"],
                    "source_sha256": sha256_file(ground_path),
                    "coarse_archive_sha256": p["provenance"][
                        "frozen_candidates_sha256"
                    ],
                },
                folder / f"{name}.pt",
            )
            print(name, dict(summary), flush=True)


def batch(rows):
    x, y, weight, diagnostic = [], [], [], []
    for row in rows.values():
        known = row["label"] >= 0
        if not known.any():
            continue
        w = torch.ones(int(known.sum())) / int(known.sum())
        include = int(hashlib.sha256(row["album"].encode()).hexdigest(), 16) % 5 == 0
        x.append(row["x"][known].double())
        y.append(row["label"][known].double())
        weight.append(w.double())
        diagnostic.append(torch.full_like(w, include, dtype=torch.bool))
    return tuple(torch.cat(z).detach().numpy() for z in (x, y, weight, diagnostic))


def fit(rows, penalty):
    x, y, weight, diagnostic = batch(rows)
    fit_mask = ~diagnostic
    train_x, train_y, w = x[fit_mask], y[fit_mask], weight[fit_mask]
    center, scale = train_x.mean(0), train_x.std(0).clip(0.02)
    train_x = np.c_[(train_x - center) / scale, np.ones(len(train_x))]
    class_mass = np.where(train_y == 1, w[train_y == 1].sum(), w[train_y == 0].sum())
    w = w / class_mass
    w = w / w.sum()
    reg = np.r_[[penalty] * (train_x.shape[1] - 1), 0.0]

    def loss(beta):
        logit = train_x @ beta
        objective = (
            w @ (np.logaddexp(0, logit) - train_y * logit) + 0.5 * (reg * beta) @ beta
        )
        grad = train_x.T @ (w * (expit(logit) - train_y)) + reg * beta
        return objective, grad

    solved = minimize(loss, np.zeros(train_x.shape[1]), jac=True, method="L-BFGS-B")
    if not solved.success:
        raise RuntimeError(solved.message)
    coef, bias = solved.x[:-1], solved.x[-1]
    target = y[diagnostic] == 1
    if not target.any() or target.all():
        raise ValueError(
            "TRAIN album holdout must contain correct and incorrect matches"
        )
    likelihood = expit(((x[diagnostic] - center) / scale) @ coef + bias)
    pos, neg = int(target.sum()), int((~target).sum())
    auc = (rankdata(likelihood)[target].sum() - pos * (pos + 1) / 2) / (pos * neg)
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coef": coef.tolist(),
        "bias": float(bias),
        "train_known": int(fit_mask.sum()),
        "calibration_known": int(diagnostic.sum()),
        "calibration_positive": pos,
        "calibration_auc": float(auc),
    }


def replay_inputs(args, archive, cohort, family, seed, setup, fit_rule=None):
    data, rows, split = load_cohort(archive.pilot, archive.extra, cohort)
    fixed, fingerprint = archive.fixed(family, cohort, seed)
    assert fixed["fingerprint"] == split_fingerprint(data, split)
    start = args.output
    source = load(start / "round3" / f"trust-{family}-{cohort}-{seed}.pt")
    assert source["coarse_archive_sha256"] == fingerprint["frozen_candidates_sha256"]
    r1 = load(start / "round1" / f"rankings-{family}-{cohort}-{seed}.pt")
    r2 = load(start / "round2" / f"rankings-{family}-{cohort}-{seed}.pt")
    assert torch.equal(r1["base"], r2["scores"]["base"])
    assert torch.equal(r1["base"], fixed["base"])
    base, width = fixed["base"], fixed["base"].shape[1]
    threshold = setup["calibration"][f"{family}/{seed}"]["identity_margin"]
    ground = load(start / f"grounding-{family}-{cohort}-{seed}.pt")["arms"]["residual"]
    context_path = (
        "context-inputs.json" if cohort == "dev" else "context-held-inputs.json"
    )
    parsed = read(start / context_path)["cohorts"][cohort]
    old_gate, new_gate = torch.zeros_like(base), torch.zeros_like(base)
    learned = torch.zeros_like(base, dtype=torch.bool)
    for i, row in enumerate(rows):
        qid = row["sample_id"]
        ref = ground.get(qid)
        if ref is None or qid not in parsed:
            continue
        valid = ref["complete"][:width]
        identity = (
            ref["min_similarity"][:width] - ref["similarity_threshold"]
        ) / threshold
        old_gate[i] = identity.clamp(0, 1).masked_fill(~valid, 0.0)
        new_gate[i] = old_gate[i]
        if i in source["rows"]:
            item = source["rows"][i]
            assert torch.equal(item["support"], valid)
            x = (item["x"] - base.new_tensor(fit_rule["center"])) / base.new_tensor(
                fit_rule["scale"]
            )
            trust = (x @ base.new_tensor(fit_rule["coef"]) + fit_rule["bias"]).sigmoid()
            new_gate[i, valid] = trust
            learned[i, valid] = True
    return {
        "fixed": fixed,
        "cohort": (data, rows, split),
        "old": old_gate,
        "new": new_gate,
        "learned": learned,
        "round1": r1["scores"],
        "round2": r2["scores"]["bound"],
        "weight": setup["choice"]["recipe"]["weight"],
    }


def corrected_scores(table, recipe, field="bound"):
    base = table["fixed"]["base"]
    weight = table["weight"]
    signal = table["round1"][field] - base
    old, new = table["old"], table["new"]
    if recipe["arm"] == "interpolated":
        new = (old + new) * 0.5
    elif recipe["arm"] == "safe_intersection":
        new = torch.minimum(old, new)
    context = (signal / (weight * old).clamp_min(1e-4)).clamp(-1, 1)
    if field == "gate_only":
        context = torch.ones_like(signal)
    return base + (recipe["strength"] * weight) * new * context


def compact_screen(table, recipes):
    fixed = table["fixed"]
    data, rows, _ = table["cohort"]
    evaluator = TopMSelectionEvaluator(rows, fixed)
    images = {im: i for i, im in enumerate(fixed["gallery_ids"])}
    identity = {
        q: {images[im] for im in ids}
        for q, ids in identity_candidate_pools(data, rows, fixed["gallery_ids"]).items()
    }
    ids = torch.tensor(
        [
            [i in identity[row["sample_id"]] for i in top]
            for row, top in zip(rows, fixed["coarse_topm"].tolist(), strict=True)
        ]
    )

    def record(scores):
        order = scores.argsort(dim=1, descending=True, stable=True)
        return {
            **selection_metrics(evaluator.evaluate(order)),
            "id_r1": float(ids.gather(1, order[:, :1]).double().mean()),
        }

    return {
        "base": record(fixed["base"]),
        "round1": record(table["round1"]["bound"]),
        "round2": record(table["round2"]),
        "trials": [record(corrected_scores(table, recipe)) for recipe in recipes],
    }


def report(table, recipe, output, tag):
    fixed = table["fixed"]
    data, rows, split = table["cohort"]
    scores = {
        "base": fixed["base"],
        "round1": table["round1"]["bound"],
        "round2": table["round2"],
        "bound": corrected_scores(table, recipe),
        "unbound": corrected_scores(table, recipe, "unbound"),
        "gate_only": corrected_scores(table, recipe, "gate_only"),
    }
    values, reports, rankings = {}, {}, {}
    for arm, score in scores.items():
        ranks = rerank_topm(fixed["coarse_rankings"], fixed["coarse_topm"], score)
        assert torch.equal(ranks[:, 500:], fixed["coarse_rankings"][:, 500:])
        if arm == "base":
            assert torch.equal(ranks, fixed["context_off_rankings"])
        reports[arm], values[arm] = per_query_metric(data, rows, split, fixed, ranks)
        rankings[arm] = ranks.int()
    write_json(
        output / f"metrics-{tag}.json",
        {
            "scores": reports,
            "recipe": recipe,
            "uses_learned_gate": int(table["learned"].sum()),
        },
    )
    save_torch(
        {
            "sample_ids": fixed["sample_ids"],
            "gallery_ids": fixed["gallery_ids"],
            "coarse_topm": fixed["coarse_topm"],
            "coarse_rankings": fixed["coarse_rankings"],
            "fingerprint": fixed["fingerprint"],
            "rankings": rankings,
            "scores": scores,
        },
        output / f"rankings-{tag}.pt",
    )
    return values


def run(args):
    archive = Archive(args)
    folder = args.output / "round3"
    cfg_path = args.output / "context-round3.json"
    r1_path = args.output / "round1/selection-lock.json"
    r2_path = args.output / "round2/selection-lock.json"
    config, base = read(cfg_path), read(r1_path)
    lock_path = folder / "selection-lock.json"
    hashes = {p.parent.name: sha256_file(p) for p in (cfg_path, r1_path, r2_path)}
    if args.stage == "screen":
        assert args.cohorts == ["dev"]
        models, results, trials = {}, {}, []
        candidates = [
            {"arm": arm, "strength": strength}
            for arm, strength in product(config["arms"], config["strengths"])
        ]
        for family, seed in product(args.families, SEEDS):
            key = f"{family}/{seed}"
            example_path = folder / f"trust-{family}-train-{seed}.pt"
            models[key] = fit(load(example_path)["rows"], config["regularization"])
            models[key]["training_input_sha256"] = sha256_file(example_path)
            table = replay_inputs(args, archive, "dev", family, seed, base, models[key])
            results[key] = compact_screen(table, candidates)
            print("Trust calibration", key, models[key]["calibration_auc"], flush=True)
        for i, recipe in enumerate(candidates):
            sets = [results[f"FAFA/{seed}"] for seed in SEEDS]
            reps = [s["trials"][i] for s in sets]
            aps = [
                p["full_map"] - s["base"]["full_map"]
                for p, s in zip(reps, sets, strict=True)
            ]
            id_r1 = fmean(
                p["id_r1"] - s["base"]["id_r1"] for p, s in zip(reps, sets, strict=True)
            )
            trials.append(
                {
                    "recipe": recipe,
                    "gains": aps,
                    "id_r1_gain": id_r1,
                    "score": fmean(p["checkpoint_score"] for p in reps),
                    "eligible": min(aps) > 0 and id_r1 >= -0.005,
                }
            )
        trials.sort(key=lambda x: x["score"], reverse=True)
        choice = next((row for row in trials if row["eligible"]), trials[0])
        lock = {"choice": choice, "models": models, "hashes": hashes}
        write_json(folder / "dev-grid.json", {"trials": trials, "results": results})
        write_json(lock_path, lock)
        print("Locked round 3", choice, flush=True)
    else:
        lock = read(lock_path)
        assert lock["hashes"] == hashes
    for name, family in product(args.cohorts, args.families):
        changes = {}
        for seed in SEEDS:
            table = replay_inputs(
                args,
                archive,
                name,
                family,
                seed,
                base,
                lock["models"][f"{family}/{seed}"],
            )
            changes[seed] = report(
                table, lock["choice"]["recipe"], folder, f"{family}-{name}-{seed}"
            )
        _, rows, _ = table["cohort"]
        group = album_components(rows)
        paired = Components([group[album(row["query_image_id"])] for row in rows])
        case = np.asarray([row["case_type"] for row in rows])
        bound = {seed: changes[seed]["bound"] for seed in SEEDS}
        write_json(
            folder / f"paired-{family}-{name}.json",
            {
                control: estimate(
                    paired,
                    case,
                    bound,
                    {seed: changes[seed][control] for seed in SEEDS},
                )
                for control in ("base", "round1", "round2", "unbound", "gate_only")
            },
        )
        print("Round 3 scored", family, name, flush=True)


if __name__ == "__main__":
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("stage", choices=["prepare", "screen", "replay"])
    cli.add_argument("--cohorts", nargs="+", default=["dev"])
    cli.add_argument("--families", nargs="+", default=["FAFA", "D"])
    cli.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    (prepare if args.stage == "prepare" else run)(args)
