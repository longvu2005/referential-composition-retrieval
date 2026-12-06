"""CPU replay of saved schema-8 score tensors and their complete rankings."""

import argparse
import json
from pathlib import Path

import torch

from rcr.proposed.contracts import SCORE_SCHEMA_VERSION, recipe_values
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.scores import base_scores, context_readout, final_scores


def validate_artifact(output):
    """Check layout, eligibility and the complete-ranking permutation."""
    if output.get("score_schema_version") != SCORE_SCHEMA_VERSION:
        raise ValueError("rankings use another score schema; replay with its source")
    gallery = len(output["gallery_ids"])
    rankings, coarse, top = (
        output[key] for key in ("rankings", "coarse_rankings", "coarse_topm")
    )
    queries = len(output["sample_ids"])
    if rankings.shape != (queries, gallery - 1) or coarse.shape != rankings.shape:
        raise ValueError("rankings must contain every non-self gallery image once")
    if not torch.equal(top, coarse[:, : top.shape[1]]):
        raise ValueError("coarse_topm must be the head of coarse_rankings")
    self_index = output["query_image_indices"]
    for name, order in (("rankings", rankings), ("coarse_rankings", coarse)):
        seen = torch.zeros(queries, gallery, dtype=torch.long)
        seen.scatter_add_(1, order.long(), torch.ones_like(order, dtype=torch.long))
        expected = torch.ones(queries, gallery, dtype=torch.long)
        expected[torch.arange(queries), self_index] = 0
        if not torch.equal(seen, expected):
            raise ValueError(
                f"{name} must exclude the reference and keep each image once"
            )
    if not torch.equal(rankings[:, top.shape[1] :], coarse[:, top.shape[1] :]):
        raise ValueError("the coarse tail after Top-M must be unchanged")
    return True


def replay_rankings(output):
    """Recompute S_D, R and S_final from saved tensors and compare the order."""
    validate_artifact(output)
    recipe = recipe_values(output["score_config"]["recipe"])
    calibration = output["score_config"]["calibration"]
    base = base_scores(output["components"], recipe["fine_weights"])
    readout, center = context_readout(
        output["h_bound"],
        output["h_unbound"],
        output["context_support"],
        calibration["context_scale"],
    )
    final = final_scores(
        base,
        output["confidence"],
        readout,
        recipe["identity_weight"],
        recipe["context_weight"],
    )
    ranks = rerank_topm(output["coarse_rankings"], output["coarse_topm"], final)
    return {
        "base_max_abs": float((base - output["base_scores"]).abs().max()),
        "readout_max_abs": float((readout - output["context_readout"]).abs().max()),
        "center_max_abs": float((center - output["context_center"]).abs().max()),
        "final_max_abs": float((final - output["final_scores"]).abs().max()),
        "rank_mismatches": int((ranks != output["rankings"]).sum()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rankings", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    output = torch.load(args.rankings, map_location="cpu", weights_only=True)
    report = replay_rankings(output)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "replay.json").write_text(text + "\n")
    if report["rank_mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
