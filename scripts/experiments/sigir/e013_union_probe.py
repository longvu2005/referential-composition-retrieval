"""Cross-fit a joint crop signal on matched TRAIN same-identity panels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch.nn import functional as F

from rcr.evaluation.metrics import average_precision
from scripts.experiments.sigir.base import OUT, ROOT, canonical_detections
from scripts.experiments.sigir.remote.fusion_fit2 import paired_ci

REGIONS = ROOT / "runs/rcr-context-optim-20261207/regions"
RIDGE = 0.01
D_SEEDS = (0, 21)
NAMES = ("S_D", "scene", "subject_1", "subject_2", "parts", "union")
ARMS = {
    "base_linear": (0, 1, 2, 3),
    "parts": (0, 1, 2, 3, 4),
    "union": (0, 1, 2, 3, 5),
    "parts_and_union": (0, 1, 2, 3, 4, 5),
}


def load(path):
    return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)


def joint_bank():
    plan = json.loads((REGIONS / "plan-768.json").read_text())
    canonical = json.loads((REGIONS / "plan-train-large.json").read_text())
    if canonical["detection_cache_id"] != canonical_detections().cache_id:
        raise ValueError("Canonical union slots and frozen detections differ")
    bank = load(REGIONS / "views-768.pt")
    if (
        len(plan["rows"]) != len(bank["vectors"])
        or bank["detection_cache_id"] != plan["detection_cache_id"]
    ):
        raise ValueError("Region cache and plan differ")
    union, person, scene = {}, {}, {}
    for i, row in enumerate(plan["rows"]):
        mode, image, *slots = row["key"]
        if mode == "train-pair":
            union[image, *sorted(slots)] = i
        elif mode == "train-person":
            person[image, slots[0]] = i
        elif mode == "image" and image.startswith("train/"):
            scene[Path(image).stem] = i
    return bank["vectors"][:, 0], union, person, scene


def make_panels(seed, vectors, union, person, scene, text, text_index):
    raw = load(OUT / f"trainfull/train-pg3-{seed}.pt")
    pack = load(OUT / f"packs-unified/trainpg3-{seed}.pt")
    if not torch.equal(raw["base_scores"], pack["base_d"]):
        raise ValueError("The TRAIN score pack differs from the predicted shortlist")
    gallery = raw["gallery_ids"]
    panels = {}
    report = {
        "eligible_queries": 0,
        "same_id": 0,
        "full": 0,
        "kept_same_id": 0,
        "kept_full": 0,
    }
    for i, query in enumerate(raw["sample_ids"]):
        case = pack["cases"][i]
        if case not in ("DUAL", "RELATIONAL"):
            continue
        owner = raw["membership"][i, :2] > 0
        if not owner.sum(-1).eq(1).all() or "pair" not in text_index.get(query, {}):
            continue
        views = text[text_index[query]["pair"]]
        paired = raw["matched_indices"][i, :, owner.long().argmax(-1)].tolist()
        shortlist = raw["coarse_topm"][i].tolist()
        same, full = pack["same"][i], pack["full"][i]
        report["eligible_queries"] += 1
        report["same_id"] += int(same.sum())
        report["full"] += int(full.sum())
        rows = []
        for c in same.nonzero().flatten().tolist():
            image = gallery[shortlist[c]]
            a, b = paired[c]
            union_row = union.get((image, *sorted((a, b))))
            if min(a, b) < 0 or a == b or union_row is None:
                continue
            rows.append(
                (c, scene[image], person[image, a], person[image, b], union_row)
            )
        if not rows:
            continue
        idx, global_idx, first, second, pair_idx = torch.tensor(rows).T
        labels = full[idx].numpy()
        report["kept_same_id"] += len(labels)
        report["kept_full"] += int(labels.sum())
        if not labels.any() or labels.all():
            continue
        globals_, body_a, body_b, pairs = [
            F.normalize(vectors[k].float(), dim=-1)
            for k in (global_idx, first, second, pair_idx)
        ]
        x = (
            torch.stack(
                (
                    pack["base_d"][i, idx],
                    globals_ @ views[2],
                    body_a @ views[0],
                    body_b @ views[1],
                    (body_a @ views[2] + body_b @ views[2]) * 0.5,
                    pairs @ views[2],
                ),
                dim=-1,
            )
            .numpy()
            .astype(np.float64)
        )
        panels[query] = (x, labels, str(pack["albums"][i]), case)
    return panels, report


def fit(panels, columns):
    candidates = [x[:, columns] for x, _, _, _ in panels]
    matrix = np.concatenate(candidates)
    mean, scale = matrix.mean(0), matrix.std(0).clip(1e-8)
    differences, weights = [], []
    for x, (_, pos, _, _) in zip(candidates, panels, strict=True):
        pair = ((x[pos, None] - x[None, ~pos]) / scale).reshape(-1, len(columns))
        differences.append(pair)
        weights.append(np.full(len(pair), 1.0 / (len(pair) * len(panels))))
    diff, weight = np.concatenate(differences), np.concatenate(weights)

    def objective(coef):
        margin = diff @ coef
        value = weight @ np.logaddexp(0, -margin) + 0.5 * RIDGE * (coef @ coef)
        gradient = -(diff.T @ (weight * expit(-margin))) + RIDGE * coef
        return value, gradient

    result = minimize(objective, np.zeros(len(columns)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return mean, scale, result.x


def ap(scores, labels):
    # Ties follow the input coarse shortlist order in every arm.
    return average_precision(np.argsort(-scores, kind="stable"), np.flatnonzero(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    text = F.normalize(load(OUT / "plan/views.pt")["vectors"].float(), dim=-1)
    index = json.loads((OUT / "plan/query-text-index.json").read_text())
    bank = joint_bank()
    panels, coverage = [], []
    for seed in D_SEEDS:
        source, detail = make_panels(seed, *bank, text, index)
        panels.append(source)
        coverage.append({"seed": seed, "panels": len(source), **detail})
    queries = sorted(set(panels[0]).intersection(panels[1]))
    albums, cases = (np.array([panels[0][q][k] for q in queries]) for k in (2, 3))
    if not np.array_equal(albums, [panels[1][q][2] for q in queries]):
        raise ValueError("D seeds attach different albums to a common query")
    _, group = np.unique(albums, return_inverse=True)
    folds = (group + 1) % 5
    values = {arm: np.zeros((len(D_SEEDS), len(queries))) for arm in ("S_D", *ARMS)}
    coefs = {arm: [] for arm in ARMS}
    for fold in range(5):
        train = [
            run[q]
            for run in panels
            for q, f in zip(queries, folds, strict=True)
            if f != fold
        ]
        params = {arm: fit(train, columns) for arm, columns in ARMS.items()}
        for arm, param in params.items():
            coefs[arm].append(param[2].tolist())
        for pos in np.flatnonzero(folds == fold):
            for seed, run in enumerate(panels):
                x, labels, _, _ = run[queries[pos]]
                values["S_D"][seed, pos] = ap(x[:, 0], labels)
                for arm, cols in ARMS.items():
                    mean, scale, weights = params[arm]
                    values[arm][seed, pos] = ap(
                        ((x[:, cols] - mean) / scale) @ weights, labels
                    )
    scores = {arm: rows.mean(0) for arm, rows in values.items()}
    report = {
        "coverage": coverage,
        "columns": NAMES,
        "arms": ARMS,
        "ridge": RIDGE,
        "coefficients_by_fold": coefs,
        "metrics": {},
    }
    for case, mask in {
        "overall": np.ones(len(cases), dtype=bool),
        "DUAL": cases == "DUAL",
        "RELATIONAL": cases == "RELATIONAL",
    }.items():
        report["metrics"][case] = {
            "queries": int(mask.sum()),
            "album_components": int(len(set(albums[mask]))),
            "within_panel_ap": {
                arm: round(100 * ap_values[mask].mean(), 3)
                for arm, ap_values in scores.items()
            },
            "union_minus_parts_pp": paired_ci(
                (scores["union"] - scores["parts"])[mask], albums[mask]
            ),
            "added_union_pp": paired_ci(
                (scores["parts_and_union"] - scores["parts"])[mask], albums[mask]
            ),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
