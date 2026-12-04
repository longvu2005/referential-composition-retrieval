"""Replay the frozen VAL shortlist and audit the context miner of a completed run."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from objectives import Recipe, install_base
from pilot import V11_BOUNDED, evaluate
from prepare_mining import sibling_contrasts
from summarize import paired_intervals, write_csv
from train_pilot import measurements, read_checkpoint, summary, write_json

from rcr.common.data import load_rcr_data, split_image_ids, split_samples
from rcr.common.runtime import derived_generator
from rcr.dataset.audit import negative_exclusions
from rcr.dataset.cases import CASE_TYPES
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.sampling import (
    CONTEXT_CANDIDATES,
    CandidateIndex,
    sample_candidates,
    training_batches,
)


def fraction(values):
    return float(np.mean(values)) if len(values) else None


def accuracy(diff):
    return fraction((diff > 0) + 0.5 * (diff == 0))


def saturation(x):
    return {
        "count": len(x),
        "abs_ge_2": fraction(np.abs(x) >= 2),
        "positive_ge_2": fraction(x >= 2),
        "negative_le_minus_2": fraction(x <= -2),
        "mean_relative_slope": fraction(1 - np.tanh(x) ** 2),
    }


def mining_report(run):
    first = None
    epochs = []
    paths = [
        run / "hard_negatives.json",
        *sorted((run / "mining").glob("epoch_*/hard_negatives.json")),
    ]
    for path in paths:
        saved = json.loads(path.read_text())
        epoch = saved["epoch"]
        pools = saved["pools"]
        static = {key: pool["base_scores"] for key, pool in pools.items()}
        if first is None:
            first = static
        if static != first:
            raise ValueError("Frozen training bases changed between context epochs")
        by_role = {key: [] for key in ("positives", "semantic", "rejection")}
        paired = {
            key: dict(base=[], score=[], residual=[], beyond_cap=[], near_cap=[])
            for key in ("semantic", "rejection", "natural")
        }
        for pool in pools.values():
            base, score, pos = pool["base_scores"], pool["scores"], pool["positives"]
            if not pos:
                continue
            for role in by_role:
                by_role[role].extend(
                    (score[k] - base[k]) / V11_BOUNDED.gain for k in pool[role]
                )
            for role, stats in paired.items():
                neg = pool[role]
                if not neg:
                    continue
                b = np.array([base[k] for k in pos])[:, None] - [base[k] for k in neg]
                s = np.array([score[k] for k in pos])[:, None] - [score[k] for k in neg]
                stats["base"].append(accuracy(b.ravel()))
                stats["score"].append(accuracy(s.ravel()))
                stats["residual"].append(accuracy((s - b).ravel()))
                stats["beyond_cap"].append(
                    fraction((b < -2 * V11_BOUNDED.gain).ravel())
                )
                stats["near_cap"].append(
                    fraction((abs(b) <= 2 * V11_BOUNDED.gain).ravel())
                )
        decoded = {
            k: np.arctanh(np.clip(values, -0.999999, 0.999999))
            for k, values in by_role.items()
        }
        combined = np.concatenate(list(decoded.values()))
        center = float(np.median(combined)) * V11_BOUNDED.std + V11_BOUNDED.center
        iqr = float(np.subtract(*np.quantile(combined, [0.75, 0.25])))
        epochs.append(
            dict(
                after_epoch=epoch - 1,
                training_h_median=center,
                training_h_iqr_over_1_349=iqr * V11_BOUNDED.std / 1.349,
                candidates=saturation(combined),
                by_role={k: saturation(x) for k, x in decoded.items()},
                query_mean_pairs={
                    role: {key: fraction(values) for key, values in stats.items()}
                    for role, stats in paired.items()
                },
            )
        )
    return epochs


def mining_contrasts(run, dataset):
    train = split_samples(load_rcr_data(dataset), "train")
    contrasts, _ = sibling_contrasts(train, negative_exclusions(train))
    pools = json.loads((run / "hard_negatives.json").read_text())["pools"]
    if set(pools) != {r["sample_id"] for r in train}:
        raise ValueError("Mining snapshot differs from the canonical TRAIN split")
    counts = defaultdict(Counter)
    for row in train:
        pool = pools[row["sample_id"]]
        stats = counts[row["case_type"]]
        stats["queries"] += 1
        stats["queries_with_semantic"] += bool(pool["semantic"])
        stats["queries_with_natural"] += bool(pool["natural"])
        stats["natural_targets"] += len(pool["natural"])
        stats["semantic_targets"] += len(pool["semantic"])
        stats["queries_with_guard"] += bool(pool["guard"])
    for a, b, case in contrasts:
        first, second = pools[a], pools[b]
        both_directions = bool(
            set(first["positives"]).intersection(second["natural"])
        ) and bool(set(second["positives"]).intersection(first["natural"]))
        counts[case]["natural_query_pairs"] += 1
        counts[case]["natural_query_pairs_both_directions"] += both_directions
    return counts


def sampled_gradient_report(run, dataset, epochs):
    """Replay draws and estimate pair contributions to logit gradients at mining."""
    data = load_rcr_data(dataset)
    train = split_samples(data, "train")
    index = CandidateIndex(
        train, split_image_ids(data, "train"), {}, negative_exclusions(train)
    )
    config = yaml.safe_load((run / "config.yaml").read_text())
    history = {
        row["epoch"]: row
        for row in map(json.loads, (run / "history.jsonl").read_text().splitlines())
    }
    temp = config["loss"]["context_temperature"]
    gain = config["retrieval"]["context_weight"]
    report = {}
    for epoch in epochs:
        path = run / "mining" / f"epoch_{epoch:03d}" / "hard_negatives.json"
        if epoch == config["train"]["context_warmup_epochs"] + 1:
            path = run / "hard_negatives.json"
        pools = json.loads(path.read_text())["pools"]
        rng = derived_generator(config["train"]["seed"], "sampling", epoch)
        batches = training_batches(
            train,
            config["train"]["batch_size"],
            rng,
            case_balanced=config["train"]["case_balanced"],
        )
        mass = defaultdict(Counter)
        draws = Counter()
        for batch in batches:
            sampled = sample_candidates(
                batch,
                min(config["train"]["candidates"], CONTEXT_CANDIDATES),
                rng,
                index=index,
                hard_pools=pools,
                rejection_enabled=True,
                identity_fraction=0,
                context_score_weight=gain,
                context_temperature=temp,
            )
            draws["candidate_semantic_base_violations"] += (
                sampled.semantic_base_violations
            )
            for row, targets, pairs, hard in zip(
                batch,
                sampled.images,
                sampled.semantic_pairs,
                sampled.hard_identity_ids,
                strict=True,
            ):
                pool = pools[row["sample_id"]]
                p = sorted(set(targets).intersection(pool["positives"]))
                wrong = [(a, b) for a in p for b in hard]
                stats = mass[row["case_type"]]
                draws["candidate_semantic_pairs"] += len(pairs)
                draws["candidate_identity_hard"] += len(hard)
                stats["semantic_pairs"] += len(pairs)
                stats["natural_pairs"] += sum(b in pool["natural"] for _, b in pairs)
                stats["wrong_id_pairs"] += len(wrong)
                total = len(pairs) + len(wrong)
                for label, selected in (("semantic", pairs), ("wrong_id", wrong)):
                    if not selected:
                        continue
                    base, score = pool["base_scores"], pool["scores"]
                    s = np.array([[score[k] for k in pair] for pair in selected])
                    s0 = np.array([[base[k] for k in pair] for pair in selected])
                    derivative = 1 - np.clip((s - s0) / gain, -1, 1) ** 2
                    sig = 1 / (1 + np.exp(np.clip((s[:, 0] - s[:, 1]) / temp, -50, 50)))
                    stats[f"{label}_pre_update_gradient_mass"] += float(
                        (
                            derivative.sum(axis=1)
                            * sig
                            * gain
                            / (V11_BOUNDED.std * temp)
                        ).sum()
                        / total
                    )
        logged = history[epoch]
        report[epoch] = dict(
            draw_counts_match=all(v == logged[f"train_{k}"] for k, v in draws.items()),
            draws=dict(draws),
            logged={k: logged[f"train_{k}"] for k in draws},
            by_case=mass,
            overall=sum(mass.values(), Counter()),
        )
    return report


def equal_checkpoint_value(first, second):
    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(
            equal_checkpoint_value(value, second[key]) for key, value in first.items()
        )
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(
            equal_checkpoint_value(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def verify_archives(latest, old, prior, rows):
    checkpoints = [read_checkpoint(path / "best.pt") for path in (latest, old, prior)]
    archives = [
        read_checkpoint(path / "selected/val/rankings.pt")
        for path in (latest, old, prior)
    ]
    for ckpt, archive in zip(checkpoints[1:], archives[1:], strict=True):
        for key in ("sample_ids", "gallery_ids"):
            assert archives[0][key] == archive[key], key
        for key in (
            "coarse_rankings",
            "coarse_topm",
            "coarse_topm_scores",
            "coverage",
            "binding_subject_mean",
        ):
            assert torch.equal(archives[0][key], archive[key]), key
        for key, value in checkpoints[0]["model"].items():
            if key.split(".")[0] in RCRModel.matching_base_modules:
                assert torch.equal(ckpt["model"][key], value), key
        for key in (
            "text_encoder",
            "cache_id",
            "scene_cache_id",
            "detection_cache_id",
            "native_cache",
        ):
            assert equal_checkpoint_value(checkpoints[0][key], ckpt[key]), key
    samples = archives[0]["sample_ids"]
    assert samples == [row["sample"] for row in rows]
    for i, row in enumerate(rows):
        for src, dst in (
            ("coarse_topm_scores", "coarse"),
            ("binding_subject_mean", "binding"),
            ("coverage", "coverage"),
        ):
            assert torch.equal(row[dst], archives[0][src][i]), dst
        assert torch.equal(row["old_h"], archives[1]["context"][i])
        assert torch.equal(row["new_h"], archives[2]["context"][i])
    return archives[0]["context"].clone()


def pair_report(rows, h):
    stats = []
    for r, v in zip(rows, h, strict=True):
        valid = (r["coverage"] > 0) & r["coarse"].isfinite()
        pos = r["full"] & valid
        neg = (r["same"] & ~r["full"]) & valid
        if not pos.any() or not neg.any():
            continue
        b = r["s0"][pos, None] - r["s0"][neg][None]
        delta = v[pos, None] - v[neg][None]
        stats.append(
            dict(
                sample=r["sample"],
                album=r["album"],
                case=r["case"],
                candidates=int(valid.sum()),
                positives=int(pos.sum()),
                negatives=int(neg.sum()),
                h_pair=accuracy(delta.numpy().ravel()),
                base_pair=accuracy(b.numpy().ravel()),
                beyond_cap=fraction((b < -2 * V11_BOUNDED.gain).numpy().ravel()),
                h_pair_on_base_errors=accuracy(delta[b < 0].numpy()),
                h_pair_on_reachable_errors=accuracy(
                    delta[(b < 0) & (b >= -2 * V11_BOUNDED.gain)].numpy()
                ),
                h_pair_on_correct_near=accuracy(
                    delta[(b > 0) & (b <= 2 * V11_BOUNDED.gain)].numpy()
                ),
            )
        )
    return stats


def contrast_report(rows, contrasts, values):
    lookup = {r["sample"]: i for i, r in enumerate(rows)}
    data = defaultdict(list)
    for a, p, n, b, u, v, case in contrasts:
        i, j = lookup[a], lookup[b]
        x, y = rows[i], rows[j]
        assert x["target_ids"][p] == y["target_ids"][v]
        assert x["target_ids"][n] == y["target_ids"][u]
        equivalent = torch.equal(
            x["assignment"][p], y["assignment"][v]
        ) and torch.equal(x["assignment"][n], y["assignment"][u])
        for name, h in values.items():
            da, db = (h[i, p] - h[i, n]).item(), (h[j, u] - h[j, v]).item()
            data[name].append(
                dict(
                    system=name,
                    sample_a=a,
                    sample_b=b,
                    album=x["album"],
                    case=case,
                    same_matches=equivalent,
                    direction_a=da,
                    direction_b=db,
                    prompt_effect=(da + db) / 2,
                    target_preference=(da - db) / 2,
                )
            )

    def stats(examples):
        prompt = np.array([r["prompt_effect"] for r in examples])
        preference = np.array([r["target_preference"] for r in examples])
        return dict(
            examples=len(examples),
            both_correct=int((prompt > abs(preference)).sum()),
            reverse_correct=int((prompt < -abs(preference)).sum()),
            correct_prompt_effect=int((prompt > 0).sum()),
            same_image_ranked_higher=int((abs(prompt) < abs(preference)).sum()),
            median_abs_prompt=float(np.median(abs(prompt))),
            median_abs_image=float(np.median(abs(preference))),
        )

    return data, {
        name: dict(
            all=stats(xs), same_matches=stats([x for x in xs if x["same_matches"]])
        )
        for name, xs in data.items()
    }


def crossfit(records, names, weights):
    """Select the same grid on four album folds and predict the fifth."""
    albums = sorted({r["album"] for r in records["base"]})
    shuffled = np.random.default_rng(314159).permutation(albums)
    folds = {album: i % 5 for i, album in enumerate(shuffled)}
    indices = np.array([folds[r["album"]] for r in records["base"]])
    ap = {k: np.array([r["full_ap"] for r in records[k]]) for k in names}
    case = np.array([r["case"] for r in records["base"]])
    album = np.array([r["album"] for r in records["base"]])
    result = np.empty(len(indices))
    chosen = []
    norm = sum(weights.values())

    def checkpoint(values, use):
        means = {c: float(values[use & (case == c)].mean()) for c in CASE_TYPES}
        full_map = sum(means[c] * weights[c] for c in CASE_TYPES) / norm
        return (full_map + float(np.mean(list(means.values())))) / 2

    for fold in range(5):
        use = indices != fold
        ranking = {name: checkpoint(values, use) for name, values in ap.items()}
        winner = max(ranking, key=ranking.get)
        result[~use] = ap[winner][~use]
        chosen.append(dict(fold=fold, queries=int((~use).sum()), system=winner))
    base = np.array([r["full_ap"] for r in records["base"]])
    return dict(
        folds=chosen,
        **{
            key: value.tolist()
            for key, value in zip(
                ("mean_delta", "album_bootstrap_95"),
                paired_intervals(result - base, case, album, weights),
                strict=True,
            )
        },
        metric_order=["full_map", "macro", "checkpoint", *CASE_TYPES],
    )


def scores(base, cov, h, recipe):
    mode, gain, center, std = recipe
    if mode == "softsign":
        x = (h - center) / std
        residual = (gain * x / (1 + x.abs())).masked_fill(cov <= 0, 0)
    else:
        residual = Recipe(mode, gain, center, std).residual(h, cov)
    return base + residual


def replay(args, epochs):
    torch.set_num_threads(3)
    rows = read_checkpoint(args.pack / "val_all.pt")
    install_base(rows)
    h = verify_archives(args.run, args.v11, args.v12, rows)
    cov = torch.stack([r["coverage"] for r in rows])
    base = torch.stack([r["s0"] for r in rows])
    tensors = dict(
        v11=torch.stack([r["old_h"] for r in rows]),
        prior_v12=torch.stack([r["new_h"] for r in rows]),
        latest=h,
    )
    contrast = read_checkpoint(args.pack / "val_protocol.pt")["contrasts"]
    weights = Counter(r["case"] for r in rows)
    dev = {r["album"] for r in read_checkpoint(args.prior / "dev.pt")}
    confirm = {r["sample"] for r in read_checkpoint(args.prior / "confirm.pt")}
    covered = cov > 0
    center, scale = V11_BOUNDED.center, V11_BOUNDED.std
    train = next(e for e in epochs if e["after_epoch"] == args.checkpoint_epoch)
    train_center = train["training_h_median"]
    train_scale = max(scale, train["training_h_iqr_over_1_349"])
    val_h = {}
    pairs = []
    for name, values in tensors.items():
        x = values[covered]
        val_h[name] = dict(
            mean=x.mean().item(),
            std=x.std(unbiased=False).item(),
            **saturation(((x - center) / scale).numpy()),
        )
        pairs.extend(dict(system=name, **p) for p in pair_report(rows, values))
    write_csv(args.output / "val_pairs.csv", pairs)
    contrast_rows, contrast_stats = contrast_report(rows, contrast, tensors)
    write_csv(
        args.output / "val_contrasts.csv",
        [r for xs in contrast_rows.values() for r in xs],
    )

    latest = ("tanh", 0.16, center, scale)
    systems = {
        "base": base,
        "v11_bounded": scores(base, cov, tensors["v11"], latest),
        "prior_v12_bounded": scores(base, cov, tensors["prior_v12"], latest),
        "latest_fixed": scores(base, cov, h, latest),
        "latest_oracle_at_016": base
        + V11_BOUNDED.gain
        * (2 * torch.stack([r["full"] for r in rows]).float() - 1)
        * covered,
    }
    recipes = {"latest_fixed": latest}
    for gain in (0.02, 0.04, 0.08, 0.12, 0.24):
        recipes[f"latest_gain_{gain:g}"] = ("tanh", gain, center, scale)
    for mode, shift, width, label in (
        ("tanh", 0, 2 * scale, "wider"),
        ("tanh", train_center, scale, "recenter"),
        ("tanh", train_center, train_scale, "train_scaled"),
        ("softsign", train_center, scale, "softsign"),
        ("coverage_tanh", train_center, train_scale, "weighted"),
        ("log_conditional", -1.765439, 4.186147, "log"),
    ):
        for gain in (0.04, 0.08, 0.12, 0.16):
            recipes[f"latest_{label}_{gain:g}"] = (mode, gain, shift, width)
    for key, recipe in recipes.items():
        systems[key] = scores(base, cov, h, recipe)
    rr = [r["album"] in dev for r in rows]
    dd = {r["sample"] for r in read_checkpoint(args.prior / "dev.pt")}
    masks = {
        "all": [True] * len(rows),
        "dev": [r["sample"] in dd for r in rows],
        "outside_dev_albums": [not keep for keep in rr],
        "confirm": [r["sample"] in confirm for r in rows],
    }
    records = {
        k: measurements(rows, v.argsort(dim=1, descending=True, stable=True))
        for k, v in systems.items()
    }
    metrics = {
        k: {
            fold: summary(
                [r for r, use in zip(values, mask, strict=True) if use], weights
            )
            for fold, mask in masks.items()
        }
        for k, values in records.items()
    }
    grids = {
        "gain": ["latest_fixed", *[k for k in recipes if "gain_" in k]],
        "all": ["base", *recipes],
    }
    locked = {
        key: max(candidates, key=lambda k: metrics[k]["dev"]["checkpoint"])
        for key, candidates in grids.items()
    }
    album_folds = {
        key: crossfit(records, candidates, weights) for key, candidates in grids.items()
    }

    ci = []
    for fold, mask in masks.items():
        for name in dict.fromkeys(
            ("latest_fixed", "latest_gain_0.12", *locked.values(), "v11_bounded")
        ):
            for control in ("base", "latest_fixed"):
                if name == control:
                    continue
                chosen = [r for r, use in zip(records[name], mask, strict=True) if use]
                reference = [
                    r for r, use in zip(records[control], mask, strict=True) if use
                ]
                case, album = (
                    np.array([r[k] for r in chosen]) for k in ("case", "album")
                )
                delta = np.array(
                    [
                        r["full_ap"] - c["full_ap"]
                        for r, c in zip(chosen, reference, strict=True)
                    ]
                )
                point, bounds = paired_intervals(delta, case, album, weights)
                flips = Counter(
                    r["full_r1"] - c["full_r1"]
                    for r, c in zip(chosen, reference, strict=True)
                )
                for i, metric in enumerate(
                    ("full_map", "macro", "checkpoint", *CASE_TYPES)
                ):
                    ci.append(
                        dict(
                            fold=fold,
                            system=name,
                            control=control,
                            metric=metric,
                            delta=point[i],
                            ci_low=bounds[0, i],
                            ci_high=bounds[1, i],
                            top1_fixed=flips[1],
                            top1_broken=flips[-1],
                        )
                    )
    write_csv(args.output / "calibration_paired.csv", ci)
    directions = {}
    for name in (
        "base",
        "v11_bounded",
        "prior_v12_bounded",
        "latest_fixed",
        "latest_gain_0.12",
        *locked.values(),
    ):
        raw = tensors.get(name.split("_bounded")[0], h if name != "base" else base)
        values, _ = evaluate(rows, systems[name], raw, weights, contrast)
        directions[name] = values["original_dual_direction"]
    for key, values in records.items():
        for row in values:
            row["system"] = key
    write_csv(
        args.output / "val_calibration_per_query.csv",
        [r for v in records.values() for r in v],
    )
    val_samples = [r["sample"] for r in rows]
    index = {key: i for i, key in enumerate(val_samples)}
    overlay = {key: h[index[key]].clone() for key in dd | confirm}
    torch.save(overlay, args.output / "latest_h.pt")
    return dict(
        matching_exact=True,
        cases=dict(weights),
        cohort_sizes={k: sum(v) for k, v in masks.items()},
        val_h=val_h,
        recipes=recipes,
        metrics=metrics,
        dev_locked=locked,
        original_dual_direction=directions,
        train_h_median=train_center,
        train_h_scale=train_scale,
        contrast_decomposition=contrast_stats,
        album_folds=album_folds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "v11", "v12", "pack", "prior", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--checkpoint-epoch", type=int, default=12)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/data/final"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    epochs = mining_report(args.run)
    write_json(args.output / "training_mining.json", epochs)
    write_json(
        args.output / "training_contrasts.json",
        mining_contrasts(args.run, args.dataset),
    )
    audits = tuple(
        dict.fromkeys(
            (
                epochs[0]["after_epoch"] + 1,
                args.checkpoint_epoch + 1,
                epochs[-1]["after_epoch"] + 1,
            )
        )
    )
    write_json(
        args.output / "sampled_gradients.json",
        sampled_gradient_report(args.run, args.dataset, audits),
    )
    result = replay(args, epochs)
    write_json(args.output / "calibration.json", result)
    print(
        json.dumps(
            {k: result[k] for k in ("dev_locked", "val_h", "cohort_sizes")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
