"""Evaluate archived geometric 2x2 units and inspect caption-only relation tags."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rcr.common.io import sha256_file, write_json
from rcr.common.torch_io import save_torch
from scripts.experiments.context_acrr.banks import Evidence
from scripts.experiments.context_acrr.score import load_model, target_read
from scripts.experiments.context_reasoner.spatial_2x2 import claim, group_correct


def spatial_plan(archive, output):
    labels = json.loads((archive / "direction-labels.json").read_text())
    geometry = torch.load(archive / "direction-inputs.pt", weights_only=True)
    assignments = json.loads((archive / "direction-results.json").read_text())["per_query"]
    groups = []
    for row in geometry["rows"]:
        qid = row["query_id"]
        truth = labels["groups"][qid]
        a, b = truth["head_delta_xy_normalized"]
        sign = row["edge"]["sign"]
        threshold = labels["minimum_normalized_separation"]
        if a * sign < threshold or b * sign > -threshold or not qid.startswith("val__"):
            raise ValueError("unverified spatial crossover")
        sides = ("right", "left") if sign == 1 else ("left", "right")
        images = [truth["positive"], truth["negative"]]
        groups.append({
            "qid": qid, "images": images,
            "texts": [claim(row["edge"], side)["final_change"] for side in sides],
            "assignments": {seed: [table[qid]["matched"][i] for i in images]
                            if table[qid]["supported"] else None
                            for seed, table in assignments.items()},
        })
    save_torch({"groups": groups, "texts": sorted({t for row in groups for t in row["texts"]}),
                "source": {k: sha256_file(archive / k) for k in (
                    "direction-labels.json", "direction-inputs.pt", "direction-results.json",
                )}}, output)


@torch.inference_mode()
def spatial_check(plan, bank, model, a4):
    arms = ("native", "bound", "unbound", "residual", "native_plus_residual", "A4_archive")
    report = defaultdict(list)
    for q in plan["groups"]:
        for seed, assignments in q["assignments"].items():
            cells = {key: [] for key in arms if key != "A4_archive"}
            if assignments is not None:
                for image, assigned in zip(q["images"], assignments, strict=True):
                    for text in q["texts"]:
                        f, native = target_read(bank, model, {"subject_ids": [1, 2], "expected": [1, 1]},
                                                [[i] for i in assigned], image, text)
                        cells["native"].append(native)
                        cells["bound"].append(float(f.bound))
                        cells["unbound"].append(float(f.unbound))
                        cells["residual"].append(float(f.residual))
                        cells["native_plus_residual"].append(12 * native + float(f.residual))
            grid = {key: torch.tensor(values if values else [0.] * 4).reshape(2, 2)
                    for key, values in cells.items()}
            if a4:
                grid["A4_archive"] = torch.tensor(a4["seeds"][seed]["cases"][q["qid"]]["scores"]["A4"])
            report[seed].append({"qid": q["qid"], "assignment_supported": assignments is not None,
                                 "cells": {key: g.tolist() for key, g in grid.items()},
                                 "strict": {key: group_correct(g) for key, g in grid.items()}})
    return {seed: {"n": len(rows), "supported": sum(r["assignment_supported"] for r in rows),
                   "strict_correct": {k: sum(row["strict"][k] for row in rows) for k in rows[0]["strict"]},
                   "rows": rows} for seed, rows in report.items()}


@torch.inference_mode()
def relation_check(rows, tags, bank, model):
    by_id = {q["qid"]: q for q in rows}
    report = {}
    for tag, ids in tags.items():
        values = []
        for qid in ids:
            q = by_id[qid]
            image = q["target"]
            slots = next(slots for im, _, slots in q["records"] if im == image)
            if len(slots) != 2 or len(slots[0]) != len(slots[1]) or min(sum(slots, [])) < 0:
                continue
            f, _ = target_read(bank, model, q, slots, image, q["text"])
            swapped, _ = target_read(bank, model, q, slots[::-1], image, q["text"])
            values.append({"qid": qid, "bound_swap_margin": float(f.bound - swapped.bound),
                           "selection": float(f.selection), "role": float(f.role)})
        margins = [r["bound_swap_margin"] for r in values]
        report[tag] = {
            "caption_tagged_count": len(ids), "complete_assignment_count": len(values),
            "mean_absolute_swap_margin": float(np.mean(np.abs(margins))) if margins else None,
            "reference_assignment_preferred": sum(m > 1e-6 for m in margins),
            "rows": values,
        }
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--make-spatial-plan", type=Path)
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--tags", type=Path)
    cli.add_argument("--a4-spatial", type=Path)
    cli.add_argument("--visual", type=Path)
    cli.add_argument("--text", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.make_spatial_plan:
        spatial_plan(args.make_spatial_plan, args.output)
        return
    bank = Evidence(args.visual, args.text, torch.device(args.device))
    model, _ = load_model(args.checkpoint, bank.device, bank)
    plan = torch.load(args.plan, weights_only=True)
    if args.tags:
        tags = json.loads(args.tags.read_text())
        result = relation_check(plan["queries"], tags, bank, model)
    else:
        a4 = json.loads(args.a4_spatial.read_text()) if args.a4_spatial else None
        result = spatial_check(plan, bank, model, a4)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
