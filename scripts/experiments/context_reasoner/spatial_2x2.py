"""Check strict conjunction accuracy on the archived GT-verified direction groups."""

import argparse
import json
from pathlib import Path

import torch

from rcr.common.io import sha256_file, write_json
from rcr.proposed.nn.reasoning import pair_visual
from scripts.experiments.context_reasoner.scorer import (
    FEATURES,
    Evidence,
    ordered_reads,
    raw_scores,
)


def group_correct(scores):
    pos, neg = scores[0], scores[1]
    return bool(
        (pos[0] > pos[1]) & (neg[1] > neg[0]) & (pos[0] > neg[0]) & (neg[1] > pos[1])
    )


def claim(edge, direction):
    return {
        "subjects": [{"subject_id": 1}, {"subject_id": 2}],
        "final_change": (
            f"then retrieve target images where Subject {edge['actor'] + 1} "
            f"is to the {direction} of Subject {edge['other'] + 1}"
        ),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "champion", "output"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(3)
    root = args.archive
    inputs = torch.load(
        root / "direction-inputs.pt", map_location="cpu", weights_only=True
    )
    labels = json.loads((root / "direction-labels.json").read_text())
    predicted = json.loads((root / "direction-results.json").read_text())["per_query"]
    checkpoint = torch.load(args.champion, map_location="cpu", weights_only=True)
    index = {name: i for i, name in enumerate(inputs["images"])}
    scores = {}
    for seed, pred in predicted.items():
        coef = checkpoint["weights"][int(seed)]
        learned = {
            checkpoint["arm"]: torch.nn.functional.pad(
                coef, (0, len(FEATURES) - len(coef))
            )
        }
        cases = {}
        for row in inputs["rows"]:
            qid, edge = row["query_id"], row["edge"]
            truth = labels["groups"][qid]
            a, b = truth["head_delta_xy_normalized"]
            sep = labels["minimum_normalized_separation"]
            if not a * edge["sign"] >= sep or not b * edge["sign"] <= -sep:
                raise ValueError("direction labels do not verify all four cells")
            images = [truth["positive"], truth["negative"]]
            arm_scores = {}
            if pred[qid]["supported"]:
                target = [pred[qid]["matched"][im] for im in images]
                geometry = torch.stack(
                    [
                        inputs["positions"][index[im]]["coords"][sl]
                        for im, sl in zip(images, target, strict=True)
                    ]
                )
                ranks = torch.stack(
                    [
                        inputs["positions"][index[im]]["ranks"][sl]
                        for im, sl in zip(images, target, strict=True)
                    ]
                )
                zeros = torch.zeros(2, 2, 768)
                scene = torch.zeros(2, 768)
                visual = pair_visual(zeros, zeros, scene, geometry, ranks)
                evidence = Evidence(
                    visual,
                    zeros[:, :, None].expand(-1, -1, 4, -1),
                    scene,
                    torch.zeros(2, dtype=torch.bool),
                )
                signs = ("right", "left") if edge["sign"] == 1 else ("left", "right")
                values = torch.stack(
                    [
                        ordered_reads(
                            claim(edge, side),
                            evidence,
                            lambda p: torch.zeros(len(p), 768),
                        )
                        for side in signs
                    ],
                    dim=1,
                )
                for arm in ("A4", checkpoint["arm"]):
                    arm_scores[arm] = raw_scores(values, arm, learned)[..., 0].tolist()
            else:
                arm_scores = {
                    arm: [[0.0, 0.0], [0.0, 0.0]] for arm in ("A4", checkpoint["arm"])
                }
            cases[qid] = {
                "supported": pred[qid]["supported"],
                "scores": arm_scores,
                "strict": {
                    arm: group_correct(torch.tensor(cells))
                    for arm, cells in arm_scores.items()
                },
            }
        scores[seed] = {
            "cases": cases,
            "groups": len(cases),
            "supported": sum(row["supported"] for row in cases.values()),
            "strict_correct": {
                arm: sum(row["strict"][arm] for row in cases.values())
                for arm in ("A4", checkpoint["arm"])
            },
        }
    write_json(
        args.output,
        {
            "purpose": "previously opened spatial control with archived assignment",
            "direction_labels_sha256": sha256_file(root / "direction-labels.json"),
            "predictions_sha256": sha256_file(root / "direction-results.json"),
            "champion_sha256": sha256_file(args.champion),
            "seeds": scores,
        },
    )


if __name__ == "__main__":
    main()
