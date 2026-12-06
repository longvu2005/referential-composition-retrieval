"""Pilot selector-confidence and explicitly grounded third-person relations."""

import argparse
from itertools import product
from statistics import fmean, median

import numpy as np
import torch
from audit_ladder import Archive, arguments
from cohorts import load_cohort
from diagnose import native_text
from evaluate_context import SEEDS, per_query_metric
from inputs import load, read
from ladder_ranking import estimate
from prepare_unary import album, album_components
from reasoner import PairVisuals
from spatial_anchors import anchor_scores, anchors
from summarize_unary import Components

from rcr.common.data import inference_sample, split_fingerprint
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import TopMSelectionEvaluator, selection_metrics
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.sampling import identity_candidate_pools


def prepare(args):
    archive = Archive(args)
    queries, text, fingerprints = {}, {}, {}
    for name in ("train", "dev", "confirm", "extra"):
        data, rows, split = load_cohort(archive.pilot, archive.extra, name)
        fingerprints[name] = split_fingerprint(data, split)
        queries[name] = {}
        for row in rows:
            parsed = anchors(inference_sample(row))
            if not parsed:
                continue
            for g in parsed:
                g["text"] = text.setdefault(g["text"], len(text))
            queries[name][row["sample_id"]] = parsed
    write_json(
        args.output / "anchor-prompts.json",
        {
            "texts": list(text),
            "queries": queries,
            "fingerprints": fingerprints,
        },
    )
    print(
        "Third-person anchor queries",
        {k: len(v) for k, v in queries.items()},
        flush=True,
    )


def encode(args):
    path = args.output / "anchor-prompts.json"
    text, _ = native_text(read(path)["texts"])
    save_torch(
        {
            "text": text,
            "input_sha256": sha256_file(path),
            "gpu": torch.cuda.get_device_name(),
        },
        args.output / "anchor-features.pt",
    )
    print("Encoded", len(text), "external person descriptions", flush=True)


def calibration(folder):
    out = {}
    pred = read(folder / "selector-predictions.json")["arms"]
    for seed in SEEDS:
        truth = read(folder / f"grounding-FAFA-train-{seed}.json")["per_query"][
            "residual"
        ]
        rows = pred[f"residual/{seed}"]["train"]
        correct = [
            row["confidence"]
            for qid, row in rows.items()
            if truth[qid]["exact_reference"]
        ]
        wrong = [
            row["confidence"]
            for qid, row in rows.items()
            if not truth[qid]["exact_reference"]
        ]
        low, high = median(wrong), median(correct)
        assert high > low
        out[str(seed)] = {
            "low": low,
            "high": high,
            "wrong_count": len(wrong),
            "exact_count": len(correct),
        }
    return out


@torch.no_grad()
def capture(args, archive, visuals, bank, schema, fit, name, family, seed):
    data, rows, split = load_cohort(archive.pilot, archive.extra, name)
    fixed, manifest = archive.fixed(family, name, seed)
    fingerprint = split_fingerprint(data, split)
    assert schema["fingerprints"][name] == fixed["fingerprint"] == fingerprint
    saved = load(args.output / "round1" / f"rankings-{family}-{name}-{seed}.pt")
    assert saved["fingerprint"] == fingerprint
    assert torch.equal(saved["base"], fixed["base"])
    assert torch.equal(saved["coarse_rankings"], fixed["coarse_rankings"])
    assert torch.equal(saved["coarse_topm"], fixed["coarse_topm"])
    ground = load(args.output / f"grounding-{family}-{name}-{seed}.pt")
    assert (
        ground["provenance"]["frozen_candidates_sha256"]
        == manifest["frozen_candidates_sha256"]
    )
    sh = fixed["base"].shape
    compiled = schema["queries"][name]
    reliability = fixed["base"].new_ones((sh[0], 1))
    anchor_raw, anchor_unbound, identity = (
        fixed["base"].new_zeros(sh) for _ in range(3)
    )
    supported_anchor = torch.zeros(sh, dtype=torch.bool)
    anchor_query = torch.zeros((sh[0], 1), dtype=torch.bool)
    params = read(args.output / "context-round2.json")["anchor"]
    old = read(args.output / "round1/selection-lock.json")
    gate_scale = old["calibration"][f"{family}/{seed}"]["identity_margin"]
    old_weight = old["choice"]["recipe"]["weight"]
    match = ground["arms"]["residual"]
    for i, row in enumerate(rows):
        qid = row["sample_id"]
        record = match.get(qid)
        if record is None:
            continue
        conf = record["selector_confidence"]
        if conf is not None:
            reliability[i, 0] = min(
                1, max(0, (conf - fit["low"]) / (fit["high"] - fit["low"]))
            )
        selected = record["complete"][:500].clone()
        identified = (
            record["min_similarity"][:500] - record["similarity_threshold"]
        ).clamp_min(0)
        identity[i, selected] = (identified[selected] / gate_scale).clamp(
            0, 1
        ) * old_weight
        if qid not in compiled:
            continue
        anchor_query[i] = True
        if selected.any():
            targets = record["targets"][:500][selected].long()
            slots = record["target_slots"][:500][selected].long()
            above_two = visuals.offsets.diff()[targets] > 2
            selected[selected.clone()] = above_two
            if not selected.any():
                continue
            targets, slots = targets[above_two], slots[above_two]
            usual = anchor_scores(
                visuals, targets, slots, compiled[qid], bank["text"], params
            )
            flipped = anchor_scores(
                visuals, targets, slots.flip(1), compiled[qid], bank["text"], params
            )
            anchor_raw[i, selected] = usual
            anchor_unbound[i, selected] = (usual + flipped) * 0.5
            supported_anchor[i, selected] = True
    return {
        "saved": saved,
        "fixed": fixed,
        "cohort": (data, rows, split),
        "reliability": reliability,
        "anchors": anchor_query,
        "anchor_raw": anchor_raw,
        "anchor_unbound": anchor_unbound,
        "anchor_support": supported_anchor,
        "identity": identity,
        "config": params,
    }


def score(table, recipe, *, field="bound"):
    arm = recipe["arm"]
    base = table["fixed"]["base"]
    h = table["saved"]["scores"][field] - base
    trust = table["reliability"] if arm.startswith("confidence") else 1.0
    if arm == "confidence_penalty":
        h = h.clamp_max(0.0)
    if arm.endswith("abstain"):
        h = h.masked_fill(table["anchors"], 0.0)
    if arm.endswith("anchor"):
        share = table["config"]["scene_clause_share"]
        local = table["anchor_raw" if field == "bound" else "anchor_unbound"]
        subtotal = share * h + (1 - share) * (table["identity"] * local)
        h = torch.where(table["anchors"], subtotal, h)
    return base + recipe["strength"] * trust * h


def screen(table, recipes):
    fixed = table["fixed"]
    data, rows, _ = table["cohort"]
    select = TopMSelectionEvaluator(rows, fixed)
    gallery = {image: i for i, image in enumerate(fixed["gallery_ids"])}
    id_sets = {
        key: {gallery[im] for im in values}
        for key, values in identity_candidate_pools(
            data, rows, fixed["gallery_ids"]
        ).items()
    }
    ids = torch.tensor(
        [
            [n in id_sets[row["sample_id"]] for n in top]
            for row, top in zip(rows, fixed["coarse_topm"].tolist(), strict=True)
        ]
    )

    def peak_scores(s):
        order = s.argsort(dim=1, descending=True, stable=True)
        return {
            **selection_metrics(select.evaluate(order)),
            "id_r1": float(ids.gather(1, order[:, :1]).double().mean()),
        }

    baseline = peak_scores(fixed["base"])
    return {
        "base": baseline,
        "round1": peak_scores(table["saved"]["scores"]["bound"]),
        "trial": [peak_scores(score(table, recipe)) for recipe in recipes],
    }


def measure(table, recipe, folder, tag):
    fixed = table["fixed"]
    data, rows, split = table["cohort"]
    rank_path = folder / f"rankings-{tag}.pt"
    scores = {
        "base": fixed["base"],
        "round1": table["saved"]["scores"]["bound"],
        "bound": score(table, recipe),
        "unbound": score(table, recipe, field="unbound"),
        "confidence_only": score(table, {**recipe, "arm": "confidence"}),
        "anchor_diagnostic": score(table, {**recipe, "arm": "confidence_anchor"}),
        "anchor_abstain": score(table, {**recipe, "arm": "confidence_abstain"}),
    }
    reports, values, rankings = {}, {}, {}
    for name, values_for_rank in scores.items():
        rank = rerank_topm(
            fixed["coarse_rankings"], fixed["coarse_topm"], values_for_rank
        )
        assert torch.equal(rank[:, 500:], fixed["coarse_rankings"][:, 500:])
        if name == "base":
            assert torch.equal(rank, fixed["context_off_rankings"])
        rankings[name] = rank.int()
        report, values[name] = per_query_metric(data, rows, split, fixed, rank)
        reports[name] = report
    cohort_support = table["anchor_support"].any(1).tolist()
    write_json(
        folder / f"metrics-{tag}.json",
        {
            "scores": reports,
            "recipe": recipe,
            "anchor_types": {
                row["sample_id"]: {
                    "observed": observed,
                    "selector_gate": float(table["reliability"][i]),
                }
                for i, (row, observed) in enumerate(
                    zip(rows, cohort_support, strict=True)
                )
                if table["anchors"][i]
            },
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
        rank_path,
    )
    return values


def run(args):
    folder = args.output / "round2"
    folder.mkdir(exist_ok=True)
    path = args.output / "anchor-prompts.json"
    bank_path = args.output / "anchor-features.pt"
    schema, bank = read(path), load(bank_path)
    assert bank["input_sha256"] == sha256_file(path)
    archive = Archive(args)
    visuals = PairVisuals(archive, load(args.output / "context-features.pt")["scene"])
    round2_config = args.output / "context-round2.json"
    first_lock = args.output / "round1/selection-lock.json"
    lock_path = folder / "selection-lock.json"
    provenance = {p.name: sha256_file(p) for p in (path, bank_path, round2_config)}
    provenance["round1_lock_sha256"] = sha256_file(first_lock)
    setup = read(round2_config)
    data = {}
    if args.stage == "screen":
        assert args.cohorts == ["dev"]
        fit = calibration(args.output)
        recipes = [
            {"arm": arm, "strength": scale}
            for arm, scale in product(setup["arms"], setup["strengths"])
            if schema["queries"]["dev"] or arm in ("confidence", "confidence_penalty")
        ]
        for seed in SEEDS:
            data[seed] = capture(
                args,
                archive,
                visuals,
                bank,
                schema,
                fit[str(seed)],
                "dev",
                "FAFA",
                seed,
            )
        trials = {str(seed): screen(data[seed], recipes) for seed in SEEDS}
        grid = []
        for i, recipe in enumerate(recipes):
            metrics = [entry["trial"][i] for entry in trials.values()]
            base = [entry["base"] for entry in trials.values()]
            gains = [
                row["full_map"] - orig["full_map"]
                for row, orig in zip(metrics, base, strict=True)
            ]
            id_loss = fmean(
                row["id_r1"] - orig["id_r1"]
                for row, orig in zip(metrics, base, strict=True)
            )
            grid.append(
                {
                    "recipe": recipe,
                    "gains": gains,
                    "id_r1_gain": id_loss,
                    "score": fmean(m["checkpoint_score"] for m in metrics),
                    "eligible": min(gains) > 0 and id_loss >= -0.005,
                }
            )
        grid.sort(key=lambda x: x["score"], reverse=True)
        choice = next((row for row in grid if row["eligible"]), grid[0])
        lock = {
            "choice": choice,
            "calibration": fit,
            "provenance": provenance,
            "dev_anchor_queries": len(schema["queries"]["dev"]),
            "round1_baseline_metrics": {k: v["round1"] for k, v in trials.items()},
        }
        write_json(
            folder / "dev-grid.json", {"grid": grid, "raw": trials, "recipes": recipes}
        )
        write_json(lock_path, lock)
        print("Locked round 2", choice, flush=True)
    else:
        lock = read(lock_path)
        assert lock["provenance"] == provenance
    selected = lock["choice"]["recipe"]
    for cohort, family in product(args.cohorts, args.families):
        results = {}
        for seed in SEEDS:
            fit = lock["calibration"][str(seed)]
            table = data.get(seed) if cohort == "dev" and family == "FAFA" else None
            if table is None:
                table = capture(
                    args, archive, visuals, bank, schema, fit, cohort, family, seed
                )
            tag = f"{family}-{cohort}-{seed}"
            results[seed] = measure(table, selected, folder, tag)
            print("Round 2 scored", tag, flush=True)
        _, rows, _ = table["cohort"]
        groups = album_components(rows)
        estimates = Components([groups[album(row["query_image_id"])] for row in rows])
        cases = np.asarray([row["case_type"] for row in rows])
        bound = {seed: results[seed]["bound"] for seed in SEEDS}
        paired = {
            control: estimate(
                estimates,
                cases,
                bound,
                {seed: results[seed][control] for seed in SEEDS},
            )
            for control in ("base", "round1", "unbound", "confidence_only")
        }
        paired["anchor_diagnostic_vs_confidence_only"] = estimate(
            estimates,
            cases,
            {seed: results[seed]["anchor_diagnostic"] for seed in SEEDS},
            {seed: results[seed]["confidence_only"] for seed in SEEDS},
        )
        write_json(
            folder / f"paired-{family}-{cohort}.json",
            {
                **paired,
                "anchor_query_count": sum(
                    row["sample_id"] in schema["queries"][cohort] for row in rows
                ),
            },
        )


if __name__ == "__main__":
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("stage", choices=["prepare", "encode", "screen", "replay"])
    cli.add_argument("--cohorts", nargs="+", default=["dev"])
    cli.add_argument("--families", nargs="+", default=["FAFA", "D"])
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    {"prepare": prepare, "encode": encode, "screen": run, "replay": run}[args.stage](
        args
    )
