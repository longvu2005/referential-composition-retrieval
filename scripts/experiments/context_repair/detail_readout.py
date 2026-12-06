"""Compare the same assigned-pair views at two input image resolutions."""

import argparse
import json
from pathlib import Path

import torch

from rcr.common.data import load_rcr_data
from rcr.common.io import sha256_file, write_json
from rcr.proposed.scores import context_readout
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    re_rank,
    shortlist_masks,
    subsets,
)
from scripts.experiments.context_reasoner.evaluate import catalog_accuracy, paired
from scripts.experiments.context_repair.region_readout import anonymized_caption
from scripts.experiments.context_repair.regions import pair_key


def evaluate(args):
    dataset = load_rcr_data(args.pilot)
    plan = json.loads(args.plan.read_text())
    pixel = torch.load(args.evidence, map_location="cpu", weights_only=True)
    if pixel["plan_sha256"] != sha256_file(args.plan):
        raise ValueError("original-RGB feature order differs from the frozen plan")
    pairs = {tuple(key): i for i, key in enumerate(plan["pairs"])}
    bank = torch.load(args.text, map_location="cpu", weights_only=True)
    text = dict(zip(bank["texts"], bank["vectors"], strict=True))
    anchor = torch.load(args.anchor, map_location="cpu", weights_only=True)
    metrics, raw, ranked, diagnostic = {}, {}, {}, {}
    for name, file in args.baseline:
        baseline, _, samples = load_artifact(file, dataset)
        case = anchor["scores"][name]
        route = plan["baseline_runs"][name]
        if route["baseline_sha256"] != sha256_file(file):
            raise ValueError("detail feature rows use a different candidate shortlist")
        h = case["H"][args.anchor_arm]
        shared_use = case["support"]
        bounded = torch.zeros_like(shared_use)
        scores = torch.zeros((*shared_use.shape, len(plan["views"]), 2))
        for entry in route["rows"]:
            i = entry["i"]
            words = text[anonymized_caption(samples[i]["final_change"])].float()
            for col, (image, slots) in entry["columns"].items():
                j = int(col)
                if not shared_use[i, j]:
                    continue
                row = int(baseline["coarse_topm"][i, j])
                if (
                    baseline["gallery_ids"][row] != image
                    or baseline["target_slots"][i][j].tolist() != slots
                ):
                    raise ValueError(
                        "a display frame is detached from its assigned pair"
                    )
                ix = pairs[pair_key(image, slots)]
                for k, source in enumerate(("thumbnail", "original")):
                    scores[i, j, :, k] = 10 * (
                        pixel["vectors"][source][ix].float() @ words
                    )
                bounded[i, j] = True
        union, interaction = scores.unbind(-2)
        first, highres = union.unbind(-1)
        patch, original_patch = interaction.unbind(-1)
        arms = {
            "A4": anchor["scores"][name]["H"]["A4"],
            "anchor": h,
            "original_union": h + 0.5 * (highres - first)[..., None],
            "thumbnail_interaction": h + 0.5 * (patch - first)[..., None],
            "original_interaction": h + 0.5 * (original_patch - first)[..., None],
        }
        labels = label_sets(dataset, baseline, samples)
        full, same = shortlist_masks(baseline, *labels)
        sigma = baseline["score_config"]["calibration"]["context_scale"]
        metrics[name], ranked[name] = {}, {}
        for arm, matrix in arms.items():
            readout = context_readout(
                matrix[..., 0], matrix.mean(-1), shared_use, sigma
            )[0]
            output = baseline if arm == "A4" else re_rank(baseline, readout)
            metrics[name][arm] = measure(dataset, samples, output, labels)
            ranked[name][arm] = output["rankings"]
        diagnostic[name] = {
            "queries": int(bounded.any(1).sum()),
            "candidates": int(bounded.sum()),
            "native_support": {
                "thumbnail": catalog_accuracy(first, bounded, full, same),
                "original": catalog_accuracy(highres, bounded, full, same),
                "thumbnail_interaction": catalog_accuracy(patch, bounded, full, same),
                "original_interaction": catalog_accuracy(
                    original_patch, bounded, full, same
                ),
            },
        }
        raw[name] = {"H": arms, "support": shared_use, "detail_mask": bounded}
        print(
            name,
            diagnostic[name]["candidates"],
            {
                arm: round(100 * m["overall"]["full_map"], 4)
                for arm, m in metrics[name].items()
            },
            flush=True,
        )
    args.out.mkdir(exist_ok=False)
    torch.save({"scores": raw, "rankings": ranked}, args.out / "scores.pt")
    write_json(
        args.out / "report.json",
        {
            "metrics": metrics,
            "paired": paired(metrics, subsets(samples), album_components(samples)),
            "diagnostic": diagnostic,
            "anchor_arm": args.anchor_arm,
            "sha256": {
                k: sha256_file(getattr(args, k))
                for k in ("plan", "evidence", "anchor", "text")
            },
            "pixel_runtime": pixel["runtime"],
            "pixel_elapsed_seconds": pixel["elapsed_seconds"],
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "plan", "evidence", "anchor", "text", "out"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--anchor-arm", default="conjunction")
    cli.add_argument("--baseline", action="append", nargs=2, required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    evaluate(args)


if __name__ == "__main__":
    main()
