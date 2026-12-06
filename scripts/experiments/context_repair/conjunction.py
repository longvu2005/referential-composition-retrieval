"""Test whether strong spatial agreement hides required visual evidence in A4."""

import argparse
import json
from pathlib import Path

import torch

from rcr.common.data import load_rcr_data
from rcr.common.io import sha256_file, write_json
from rcr.proposed.conditions import condition
from rcr.proposed.scores import context_readout
from scripts.experiments.context_reasoner.clauses import atoms
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    re_rank,
    shortlist_masks,
    subsets,
)
from scripts.experiments.context_reasoner.evaluate import (
    LAMBDA_GRID,
    catalog_accuracy,
    choice_scores,
    paired,
)
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_reasoner.scorer import INDEX
from scripts.experiments.context_repair.witnesses import witnesses

POSE_CAP = 0.8
GEOMETRY_REWARD = 0.35


def has_conjunction(public):
    parsed = condition(public)
    if parsed is None or not any(edge.kind == "horizontal" for edge in parsed.edges):
        return False
    return bool(
        witnesses(public)
        or relations(public)
        or atoms(public)
        or any(cue.kind != "horizontal" for cue in parsed.edges)
    )


def compress_spatial(geometry, mask):
    """Keep violated directions and cap the reward when visual evidence is required."""
    return (geometry.clamp_max(GEOMETRY_REWARD) - geometry).masked_fill(
        ~mask[..., None],
        0.0,
    )


def witness_correction(scores, mask, mode="mismatch"):
    """Keep ambiguity in between-witness evidence from dominating all other cues."""
    joint, location, appearance = scores.unbind(-1)
    # An observed plausible third person with incompatible appearance provides
    # evidence of a mismatch. Missed detections leave the additional cue neutral.
    if mode == "joint":
        support = ((location - 0.30) / 0.60).clamp(0, 1)
        adjustment = ((0.10 + joint) / 0.65).log().clamp(-1.6, 0) * support
    else:
        mismatch = (0.55 - joint).clamp_min(0) * location * (1.0 - appearance)
        adjustment = -2 * mismatch
    return adjustment.masked_fill(~mask[..., None], 0.0)


def arms_for(
    output, rows, frozen_features, regions, pose, witness, *, witness_mode="mismatch"
):
    base = torch.stack(
        (output["h_bound"], 2 * output["h_unbound"] - output["h_bound"]), -1
    )
    support = output["context_support"] & output["confidence"].gt(0)
    groups = torch.tensor([has_conjunction(row) for row in rows])[:, None] & support
    raw_features = frozen_features["features"]
    values = raw_features[..., INDEX["a4"]]
    if not torch.allclose(values[support], base[support], atol=2e-5, rtol=0):
        raise ValueError("frozen score reconstruction failed")
    geometry = raw_features[..., INDEX["geometry"]]
    cap = compress_spatial(geometry, groups)
    pixels = regions["additions"]["pixel_bound"].masked_fill(
        ~regions["use"][..., None], 0
    )
    pose = pose["raw_differences"]["reviewed_pose"].clamp_min(-POSE_CAP)
    mask = witness["active"][:, None] & support
    observed = witness_correction(witness["raw"], mask, mode=witness_mode)
    visual_weakness = torch.minimum(pose, observed)
    return (
        {
            "A4": base,
            "geometry_only": geometry,
            "cap_geometry": base + cap,
            "pixel_common": base + pixels,
            "pose_witness": base + visual_weakness,
            "cap_plus_pixel": base + cap + pixels,
            "cap_plus_pixel_pose": base + cap + pixels + pose,
            "conjunction": base + cap + pixels + visual_weakness,
        },
        support,
        groups,
    )


def main():
    from rcr.evaluation.evaluate import TopMSelectionEvaluator

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "features", "region", "pose", "witness", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--baseline", nargs=2, action="append", required=True)
    parser.add_argument(
        "--witness-veto", choices=("mismatch", "joint"), default="mismatch"
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    data = load_rcr_data(args.pilot)
    inputs = {
        k: torch.load(getattr(args, k), weights_only=True, map_location="cpu")
        for k in ("features", "region", "pose", "witness")
    }
    metrics, results, raw_scores, calibration, diagnostics = {}, {}, {}, {}, {}
    for name, file in args.baseline:
        file = Path(file)
        baseline, _, samples = load_artifact(file, data)
        fingerprint = sha256_file(file)
        features = inputs["features"]["runs"][name]
        seed = baseline["provenance"]["checkpoint_seed"]
        pose = inputs["pose"]["scores"][seed]
        if any(x["baseline_sha256"] != fingerprint for x in (features, pose)):
            raise ValueError("frozen score arrays came from a different baseline")
        region, witness = inputs["region"]["raw"][name], inputs["witness"][name]
        arms, support, conjunction = arms_for(
            baseline,
            samples,
            features,
            region,
            pose,
            witness,
            witness_mode=args.witness_veto,
        )
        settings = baseline["score_config"]
        scale = settings["calibration"]["context_scale"]
        weight = settings["recipe"]["context_weight"]
        labels = label_sets(data, baseline, samples)
        full, same = shortlist_masks(baseline, *labels)
        selector = TopMSelectionEvaluator(samples, baseline)
        metrics[name], results[name], calibration[name], diagnostics[name] = (
            {},
            {},
            {},
            {},
        )
        raw_scores[name] = {"H": arms, "support": support, "conjunction": conjunction}
        base_result = measure(data, samples, baseline, labels)
        identity = base_result["overall"]["id_r1"]
        for arm, h in arms.items():
            mean = h.mean(-1)
            value = context_readout(h[..., 0], mean, support, scale)[0]
            scored = baseline if arm == "A4" else re_rank(baseline, value)
            metrics[name][arm] = measure(data, samples, scored, labels)
            results[name][arm] = scored["rankings"]
            diagnostics[name][arm] = {
                "catalog_same_id": catalog_accuracy(h[..., 0], support, full, same),
                "saturated": int((value.abs().ge(0.95) & support).sum()),
                "conjunction_saturated": int(
                    (value.abs().ge(0.95) & conjunction).sum()
                ),
            }
            # Report weight selection separately from the shared calibration.
            calibration[name][arm] = choice_scores(
                baseline,
                selector,
                same,
                h,
                support,
                scale,
                identity,
            )
            if arm == "conjunction":
                unbound = context_readout(mean, mean, support, scale)[0]
                model = re_rank(baseline, unbound, weight=weight)
                metrics[name]["conjunction_unbound"] = measure(
                    data, samples, model, labels
                )
                results[name]["conjunction_unbound"] = model["rankings"]
        diagnostics[name]["support"] = {
            "queries": int(support.any(1).sum()),
            "candidates": int(support.sum()),
            "conjunction_queries": int(conjunction.any(1).sum()),
            "conjunction_candidates": int(conjunction.sum()),
        }
        print(
            name,
            {
                arm: round(100 * v["overall"]["full_map"], 4)
                for arm, v in metrics[name].items()
            },
            flush=True,
        )
    groups = subsets(samples)
    groups["common_support"] = [i for i, row in enumerate(samples) if condition(row)]
    groups["spatial_conjunction"] = [
        i for i, row in enumerate(samples) if has_conjunction(row)
    ]
    args.out.mkdir(exist_ok=False)
    torch.save({"scores": raw_scores, "rankings": results}, args.out / "outputs.pt")
    write_json(
        args.out / "report.json",
        {
            "metrics": metrics,
            "paired": paired(metrics, groups, album_components(samples)),
            "diagnostic": diagnostics,
            "weight_grid": list(LAMBDA_GRID),
            "calibration": calibration,
            "input_sha256": {k: sha256_file(getattr(args, k)) for k in inputs},
            "protocol": json.loads(
                (args.out.parent / "conjunction-protocol.json").read_text()
            ),
            "witness_veto": args.witness_veto,
        },
    )


if __name__ == "__main__":
    main()
