"""Decompose an interaction score into shared evidence and a signed role margin."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rcr.common.data import inference_sample, load_rcr_data
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import derived_generator, seed_everything
from rcr.evaluation.evaluate import TopMSelectionEvaluator
from rcr.proposed.conditions import condition
from rcr.proposed.scores import context_readout
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    paired_ci,
    re_rank,
    shortlist_masks,
    subsets,
)
from scripts.experiments.context_reasoner.evaluate import choice_scores, paired
from scripts.experiments.context_reasoner.fit import split_albums
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_reasoner.scorer import INDEX
from scripts.experiments.context_repair.conjunction import (
    compress_spatial,
)


def symmetric(values):
    return values.mean(-1, keepdim=True)


def directions(values):
    return values - symmetric(values)


def ordered_predicate(row):
    parsed = condition(row)
    return bool(
        any(edge.directed for edge in relations(row))
        or (
            parsed
            and any(
                edge.kind
                in {
                    "horizontal",
                    "front",
                    "behind",
                    "above",
                    "below",
                    "lap",
                    "shoulder",
                }
                for edge in parsed.edges
            )
        )
    )


def directed_role_bonus(rows, support, feature):
    """Limit a role margin to explicitly directed nonspatial predicates."""
    directed = (
        torch.tensor(
            [
                any(edge.directed for edge in relations(inference_sample(row)))
                for row in rows
            ]
        )[:, None]
        & support
    )
    return (0.45 * feature[..., INDEX["role_native_margin"]]).masked_fill(
        ~directed[..., None],
        0,
    )


def directional_visual(values):
    """Every channel reverses sign if the assigned slots are exchanged."""

    def read(key):
        return values[..., INDEX[key]]

    anchors = [read("a4") - read("geometry"), read("unary_margin")]
    for source in ("native", "patch", "parts"):
        key = "role_" + source
        anchors.append(0.6 * read(key) + 0.4 * read(key + "_margin"))
    stacked = torch.stack(anchors, -1)
    margin = 0.5 * (stacked[..., 0, :] - stacked[..., 1, :])
    return torch.stack((margin, -margin), -2)


def training_input(args):
    source = torch.load(args.verified, weights_only=True, map_location="cpu")
    audit = json.loads(args.supervision.read_text())
    text = {row["sample_id"]: row for row in audit["examples"]}
    records = []
    for row in source["fit"]:
        if not row["pure_swap"]:
            continue
        review = text[row["sample_id"]]
        parsed = condition(review["positive"])
        if parsed and any(edge.kind == "horizontal" for edge in parsed.edges):
            continue
        features = directional_visual(row["visual"])
        records.append(
            {
                "album_component": row["album_component"],
                "sample_id": row["sample_id"],
                "feature": features[:, 0],
            }
        )
    torch.save(
        {
            "records": records,
            "verified_sha256": sha256_file(args.verified),
            "supervision_sha256": sha256_file(args.supervision),
        },
        args.out,
    )
    print(len(records), "verified role swaps without a horizontal edge", flush=True)


def fit(args):
    source = torch.load(args.input, weights_only=True, map_location="cpu")
    training, held = split_albums(source["records"])
    device = torch.device(args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    fit_x, cal_x = [
        torch.stack([r["feature"] for r in rows]).to(device)
        for rows in (training, held)
    ]
    anchor = fit_x.new_tensor([0.6, 0, 0.4, 0, 0])
    weights, stats = {}, {}
    for seed in args.seed:
        seed_everything(seed)
        model = torch.nn.Linear(len(anchor), 1, bias=False, device=device)
        torch.nn.init.zeros_(model.weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.02)
        grads = 0.0
        steps = 160
        for step in range(steps):
            rng = derived_generator(seed, "role-direction", step)
            use = torch.randperm(len(fit_x), generator=rng)[:48].to(device)
            examples = fit_x[use]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                fitted = model(examples).squeeze(-1).float()
                scores = fitted + examples @ anchor
                margin = (scores[:, 0] - scores[:, 1]) / 0.25
                loss = F.softplus(-margin).mean()
            loss = loss + 0.15 * model.weight.square().sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(model.weight.grad).all():
                raise FloatingPointError("non-finite directional loss gradient")
            grads += model.weight.grad.norm().item()
            optimizer.step()
        with torch.no_grad():
            weight = anchor + model.weight[0]
            cal_scores = cal_x @ weight
            native_scores = cal_x @ anchor
            weights[seed] = weight.cpu()
            stats[seed] = {
                "train_pairs": len(fit_x),
                "calibration_pairs": len(cal_x),
                "correct": int((cal_scores[:, 0] - cal_scores[:, 1]).gt(1e-6).sum()),
                "anchor_correct": int(
                    (native_scores[:, 0] - native_scores[:, 1]).gt(1e-6).sum()
                ),
                "gradient_norm": grads / steps,
                "bf16": bf16,
                "steps": steps,
            }
    print(stats, flush=True)
    return {"weights": weights, "stats": stats, "input_sha256": sha256_file(args.input)}


def score_arms(base, geom, visuals, active, learned):
    """Retain directed geometry while controlling the noisy appearance margin."""
    visual = base - geom
    shared = symmetric(visual)
    directed = directions(visual)
    reliability = torch.where(active, 1.0, 1.0 / 3)[..., None]
    native = visuals[..., 2]
    residual = (visuals @ learned).clamp(-0.65, 0.65)
    return {
        "conjunction": base,
        "conjunction_unbound": symmetric(base).expand_as(base),
        "geometry_bound": geom + shared,
        "appearance_bound": symmetric(geom) + visual,
        "selective_bound": geom + shared + reliability * directed,
        "native_binding": geom + shared + reliability * (0.5 * directed + native),
        "learned_binding": geom + shared + reliability * (0.5 * directed + residual),
    }


def strict_role_results(raw, output, reviews, samples):
    """Official pure swaps exchange Subject names and leave the image unchanged."""
    album = album_components(samples)
    rows = []
    for i, sample in enumerate(samples):
        row = reviews.get(sample["sample_id"])
        if not row or not row["pure_swap"]:
            continue
        try:
            gallery = output["gallery_ids"].index(row["target"])
        except ValueError:
            rows.append((i, None))
            continue
        found = output["coarse_topm"][i].eq(gallery).nonzero().flatten()
        j = int(found[0]) if len(found) else None
        if j is not None and not (
            output["complete_support"][i, j] and output["confidence"][i, j] > 0
        ):
            j = None
        rows.append((i, j))
    margins = {
        arm: np.asarray(
            [float(h[i, j, 0] - h[i, j, 1]) if j is not None else 0.0 for i, j in rows]
        )
        for arm, h in raw.items()
    }
    clusters = album[[i for i, _ in rows]]
    old = (margins["A4"] > 1e-6).astype(float)
    return {
        arm: {
            "correct": int((values > 1e-6).sum()),
            "wrong": int((values < -1e-6).sum()),
            "pairs": len(rows),
            "margins": {
                samples[i]["sample_id"]: float(x)
                for (i, _), x in zip(rows, values, strict=True)
            },
            "paired_vs_A4": paired_ci((values > 1e-6).astype(float) - old, clusters)
            if rows
            else None,
        }
        for arm, values in margins.items()
    }


def evaluate(args):
    data = load_rcr_data(args.pilot)
    packed = torch.load(args.features, weights_only=True, map_location="cpu")
    composed = torch.load(args.conjunction, weights_only=True, map_location="cpu")
    learned = torch.load(args.weights, weights_only=True, map_location="cpu")
    metrics, ranks, scores, swap, grid = {}, {}, {}, {}, {}
    for name, file in args.baseline:
        output, _, rows = load_artifact(file, data)
        seed = output["provenance"]["checkpoint_seed"]
        frozen = packed["runs"][name]
        if frozen["baseline_sha256"] != sha256_file(file):
            raise ValueError("the role feature bank differs from the baseline")
        combo = composed["scores"][name]
        old = frozen["features"]
        g = old[..., INDEX["geometry"]]
        g = g + compress_spatial(g, combo["conjunction"])
        active = torch.tensor([ordered_predicate(inference_sample(r)) for r in rows])[
            :, None
        ]
        arms = score_arms(
            combo["H"]["conjunction"],
            g,
            directional_visual(old),
            active,
            learned["weights"][seed],
        )
        arms["A4"] = combo["H"]["A4"]
        settings = output["score_config"]["calibration"]
        support = combo["support"]
        if args.clauses:
            terms = 0.75 * old[..., INDEX["atomic_min_delta"]]
            role = directed_role_bonus(rows, support, old)
            h = arms["selective_bound"]
            arms.update(
                {
                    "explicit_clauses": h + terms,
                    "explicit_roles": h + role,
                    "explicit_clauses_roles": h + terms + role,
                }
            )
        labels = label_sets(data, output, rows)
        if args.grid:
            _, same = shortlist_masks(output, *labels)
            selector = TopMSelectionEvaluator(rows, output)
            a4 = measure(data, rows, output, labels)
            grid[name] = {
                arm: choice_scores(
                    output,
                    selector,
                    same,
                    matrix,
                    support,
                    settings["context_scale"],
                    a4["overall"]["id_r1"],
                )
                for arm, matrix in arms.items()
            }
        metrics[name], ranks[name] = {}, {}
        for arm, h in arms.items():
            value = context_readout(
                h[..., 0], h.mean(-1), support, settings["context_scale"]
            )[0]
            ranked = output if arm == "A4" else re_rank(output, value)
            metrics[name][arm] = measure(data, rows, ranked, labels)
            ranks[name][arm] = ranked["rankings"]
        scores[name] = {"H": arms, "support": support}
        swap[name] = strict_role_results(arms, output, packed["dev_reviews"], rows)
        print(
            name,
            {
                arm: round(100 * v["overall"]["full_map"], 4)
                for arm, v in metrics[name].items()
            },
            flush=True,
        )
    args.out.mkdir(exist_ok=False)
    torch.save({"scores": scores, "rankings": ranks}, args.out / "outputs.pt")
    write_json(
        args.out / "report.json",
        {
            "metrics": metrics,
            "paired": paired(metrics, subsets(rows), album_components(rows)),
            "strict_pure_swap": swap,
            "training": learned["stats"],
            "fixed_scale_weight_grid": grid,
            "source_sha256": {
                k: sha256_file(getattr(args, k))
                for k in ("features", "weights", "conjunction")
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    plan = stages.add_parser("plan")
    training = stages.add_parser("fit")
    score = stages.add_parser("evaluate")
    for cli, keys in (
        (plan, ("verified", "supervision", "out")),
        (training, ("input",)),
        (score, ("pilot", "features", "conjunction", "weights", "out")),
    ):
        for key in keys:
            cli.add_argument(f"--{key}", type=Path, required=True)
    training.add_argument("--device", default="cuda")
    training.add_argument("--seed", nargs="+", type=int, default=[0, 21])
    score.add_argument("--baseline", action="append", nargs=2, required=True)
    score.add_argument("--clauses", action="store_true")
    score.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage == "plan":
        training_input(args)
    elif args.stage == "fit":
        with redirect_stdout(sys.stderr):
            weights = fit(args)
        torch.save(weights, sys.stdout.buffer)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
