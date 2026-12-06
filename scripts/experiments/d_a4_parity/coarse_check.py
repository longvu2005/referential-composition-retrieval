"""Production coarse D and D fine components against the frozen pilot D replay.

Uses the archived fallback ownership for every query (as the D lock did),
production caption prompts, identity table, coarse scores, Top-500 and the
shared assignment. Prints a JSON report.
"""

import argparse
import json

import torch

from rcr.common.data import (
    inference_samples,
    load_rcr_data,
    split_image_ids,
    split_samples,
)
from rcr.common.io import sha256_file
from rcr.common.runtime import configure_determinism
from rcr.proposed.cache.store import GalleryCache
from rcr.proposed.conditions import caption_prompt
from rcr.proposed.nn.encoders import QueryTextCache, encode_native_text
from rcr.proposed.nn.grounding import load_grounding
from rcr.proposed.ownership import Ownership, _fallback
from rcr.proposed.ranking import (
    assign_targets,
    coarse_order,
    coarse_scores,
    identity_table,
)
from rcr.proposed.scores import base_scores, matched_identity, population_zscore
from rcr.proposed.train import load_grounding_source


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in (
        "detections",
        "crops",
        "scene",
        "text",
        "projections",
        "frozen",
        "prompts",
    ):
        cli.add_argument(f"--{key}", required=True)
    cli.add_argument(
        "--cohort",
        nargs=4,
        action="append",
        metavar=("NAME", "FINAL", "SPLIT", "PROMPTS"),
    )
    cli.add_argument(
        "--seed",
        nargs=5,
        action="append",
        metavar=("SEED", "GROUNDING", "THRESHOLD", "WEIGHTS", "SHA_JSON"),
    )
    args = cli.parse_args()
    configure_determinism(True)
    device = torch.device("cuda")
    cache = GalleryCache(
        detection_root=args.detections, crop_root=args.crops, scene_root=args.scene
    )
    text = QueryTextCache(args.text)
    projections = torch.load(args.projections, map_location="cpu", weights_only=True)
    report = {}
    for seed, grounding_path, threshold, weights, sha_json in args.seed:
        threshold = float(threshold)
        weights = json.loads(weights)
        expected_sha = json.loads(sha_json)
        grounding = load_grounding(load_grounding_source(grounding_path, None), device)
        projection = projections[f"{seed}/3"]["weights"]
        for name, final, split, prompt_file in args.cohort:
            data = load_rcr_data(final)
            rows = split_samples(data, split)
            samples = inference_samples(rows)
            path = f"{args.frozen}/D-{seed}-{name}.pt"
            assert sha256_file(path) == expected_sha[name], path
            fixed = torch.load(path, map_location="cpu", weights_only=True)
            assert fixed["sample_ids"] == [s["sample_id"] for s in samples]
            members = _fallback(samples, cache, text, grounding, device, 16)
            owners = [Ownership(m, "fallback-unsupported", False) for m in members]
            gallery_ids = split_image_ids(data, split)
            gallery = torch.tensor([cache.by_id[i] for i in gallery_ids])
            positions = {image: i for i, image in enumerate(gallery_ids)}
            table = identity_table(cache, gallery, projection, device)
            captions = encode_native_text(
                [caption_prompt(s["final_change"]) for s in samples], device
            )
            archived = torch.load(
                f"{args.prompts}/{prompt_file}", map_location="cpu", weights_only=True
            )
            index = {qid: i for i, qid in enumerate(archived["sample_ids"])}
            archived_caption = archived["vectors"][
                [index[s["sample_id"]] for s in samples], 1
            ]
            identity_z, caption_z, _ = coarse_scores(
                samples,
                owners,
                table,
                positions,
                captions,
                cache.global_features(gallery),
                device,
            )
            order, top = coarse_order(identity_z, caption_z, [0.25, 0.75], 500)
            # Same production coarse with the archived caption vectors.
            _, archived_z, _ = coarse_scores(
                samples,
                owners,
                table,
                positions,
                archived_caption.float(),
                cache.global_features(gallery),
                device,
            )
            archived_order, _ = coarse_order(identity_z, archived_z, [0.25, 0.75], 500)
            coverage = torch.zeros(top.shape)
            matched = torch.zeros(top.shape)
            assignment_mismatch = 0
            for i, (sample, owner) in enumerate(zip(samples, owners, strict=True)):
                position = positions[sample["query_image_id"]]
                count = int(table.count[position])
                reference = table.values[
                    (table.start[position] + torch.arange(count)).to(device)
                ]
                sim, valid = table.similarity(reference, fixed["coarse_topm"][i])
                assignment, cover = assign_targets(
                    sim, valid, owner.membership, threshold
                )
                archived_assignment = fixed["rows"][sample["sample_id"]]["assignment"][
                    :500
                ].long()
                assignment_mismatch += int((assignment != archived_assignment).sum())
                coverage[i] = cover
                matched[i] = matched_identity(sim.cpu(), assignment, owner.membership)
            components = torch.stack(
                (
                    fixed["components"][..., 0],
                    fixed["components"][..., 1],
                    coverage,
                    population_zscore(matched),
                ),
                -1,
            )
            base = base_scores(components, weights)
            report[f"{name}/{seed}"] = {
                "queries": len(samples),
                "caption_max_abs_vs_archived_prompt": float(
                    (captions - archived_caption.float()).abs().max()
                ),
                "caption_bitwise_equal": bool(
                    torch.equal(captions, archived_caption.float())
                ),
                "coarse_identity_z_max_abs": float(
                    (
                        identity_z.gather(1, fixed["coarse_topm"])
                        - fixed["components"][..., 0]
                    )
                    .abs()
                    .max()
                ),
                "caption_z_max_abs": float(
                    (
                        caption_z.gather(1, fixed["coarse_topm"])
                        - fixed["components"][..., 1]
                    )
                    .abs()
                    .max()
                ),
                "coarse_rank_mismatches": int(
                    (order != fixed["coarse_rankings"]).sum()
                ),
                "coarse_rank_mismatches_archived_caption": int(
                    (archived_order != fixed["coarse_rankings"]).sum()
                ),
                "caption_z_max_abs_archived_caption": float(
                    (
                        archived_z.gather(1, fixed["coarse_topm"])
                        - fixed["components"][..., 1]
                    )
                    .abs()
                    .max()
                ),
                "coarse_rows_identical": int(
                    (order == fixed["coarse_rankings"]).all(1).sum()
                ),
                "top500_sets_identical": int(
                    sum(
                        set(a.tolist()) == set(b.tolist())
                        for a, b in zip(top, fixed["coarse_topm"], strict=True)
                    )
                ),
                "assignment_slot_mismatches_on_archived_top500": assignment_mismatch,
                "coverage_max_abs": float(
                    (coverage - fixed["components"][..., 2]).abs().max()
                ),
                "normalized_id_max_abs": float(
                    (components[..., 3] - fixed["components"][..., 3]).abs().max()
                ),
                "base_max_abs": float((base - fixed["base"]).abs().max()),
            }
            print(json.dumps({name + "/" + seed: report[f"{name}/{seed}"]}), flush=True)
    print("REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
