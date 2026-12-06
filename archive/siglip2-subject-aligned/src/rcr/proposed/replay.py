"""Verify and replay the current rankings format without the encoders."""

import argparse
from pathlib import Path

import torch

from rcr.common.io import save_results
from rcr.proposed.ranking import SCORE_SCHEMA_VERSION, rerank_topm, retrieval_settings
from rcr.proposed.scores import score_shortlist


def _validate_assignment(output, expected):
    membership = output["membership"]
    assigned = output["matched_indices"]
    subjects = output["subject_mask"]
    people = output["query_person_mask"]
    subject_coverage = output["subject_coverage"]
    boxes = output["query_boxes"]
    if (
        membership.ndim != 3
        or membership.shape[0] != expected[0]
        or subjects.shape != membership.shape[:2]
        or subjects.dtype != torch.bool
        or people.shape != (expected[0], membership.shape[2])
        or people.dtype != torch.bool
        or assigned.shape != (*expected, membership.shape[2])
        or assigned.dtype != torch.long
        or subject_coverage.shape != (*expected, membership.shape[1])
        or boxes.shape != (*people.shape, 4)
        or not torch.isfinite(boxes).all()
        or not torch.equal(
            output["query_detection_indices"],
            torch.arange(people.shape[1]).expand_as(people).masked_fill(~people, -1),
        )
    ):
        raise ValueError("assignment and grounding shapes disagree")
    owners = membership > 0
    supported = subjects[..., None] & people[:, None]
    if (
        not torch.isfinite(membership).all()
        or ((membership < 0) | (membership > 1)).any()
        or (owners & ~supported).any()
        or (owners.sum(1) > 1).any()
        or ((assigned >= 0) & ~owners.any(1)[:, None]).any()
        or (assigned < -1).any()
    ):
        raise ValueError("assignment uses invalid or unowned reference slots")
    ordered = assigned.sort(-1).values
    if ((ordered[..., 1:] >= 0) & (ordered[..., 1:] == ordered[..., :-1])).any():
        raise ValueError("a candidate detection has been assigned more than once")
    weights = membership / membership.sum(-1, keepdim=True).clamp_min(1e-6)
    matched = (weights[:, None] * (assigned >= 0)[:, :, None]).sum(-1).clamp(0, 1)
    coverage = matched.sum(-1) / subjects.sum(-1, keepdim=True).clamp_min(1)
    if not torch.allclose(
        subject_coverage, matched, atol=1e-6, rtol=0
    ) or not torch.allclose(output["coverage"], coverage, atol=1e-6, rtol=0):
        raise ValueError("coverage differs from the saved assignments")


def validate_artifact(output):
    if output.get("score_schema_version") != SCORE_SCHEMA_VERSION:
        raise ValueError("rankings use an incompatible score schema")
    ids, gallery = output["sample_ids"], output["gallery_ids"]
    count, width = len(ids), len(gallery)
    if not count or width < 2 or len(set(ids)) != count or len(set(gallery)) != width:
        raise ValueError("invalid ranking query/gallery IDs")
    order = output["coarse_rankings"]
    query = output["query_image_indices"]
    top = output["coarse_topm"]
    config = {
        key: value
        for key, value in output["score_config"].items()
        if key != "ownership_background_logit"
    }
    settings = retrieval_settings(config)
    expected = (count, min(settings["top_m"], width - 1))
    if (
        order.shape != (count, width - 1)
        or query.shape != (count,)
        or order.dtype != torch.long
        or query.dtype != torch.long
        or (query < 0).any()
        or (query >= width).any()
        or top.shape != expected
        or not torch.equal(top, order[:, : expected[1]])
        or not torch.equal(
            torch.cat((order, query[:, None]), 1).sort(1).values,
            torch.arange(width)[None].expand(count, -1),
        )
    ):
        raise ValueError("invalid coarse ranking or self exclusion")
    for key in (
        "coarse_topm_scores",
        "coarse_normalized",
        "coverage",
        "context",
        "fused_topm_scores",
        "coverage_bonus",
        "context_contribution",
    ):
        value = output[key]
        if (
            value.shape != expected
            or not value.is_floating_point()
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"invalid ranking component {key}")
    _validate_assignment(output, expected)
    coverage = output["coverage"]
    if ((coverage < 0) | (coverage > 1)).any():
        raise ValueError("identity coverage must be in [0,1]")
    scored = score_shortlist(
        output["coarse_normalized"], coverage, output["context"], settings
    )
    for key, value in scored.items():
        if not torch.equal(value, output[key]):
            raise ValueError(f"stored {key} differs from the frozen scorer")
    ranking = rerank_topm(order, top, scored["fused_topm_scores"])
    if not torch.equal(ranking, output["rankings"]):
        raise ValueError("stored ranking differs from the frozen scorer")


def replay_rankings(output):
    validate_artifact(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rankings", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.rankings.parent.resolve() == args.output_dir.resolve():
        parser.error("use a separate replay destination")
    output = replay_rankings(
        torch.load(args.rankings, map_location="cpu", weights_only=True)
    )
    save_results(args.output_dir, output, output["provenance"])


if __name__ == "__main__":
    main()
