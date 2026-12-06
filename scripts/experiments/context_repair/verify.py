"""Score the approved true and false captions with the final raw H formula."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.conditions import condition
from rcr.proposed.contracts import HYBRID_WEIGHTS
from rcr.proposed.nn.reasoning import PairVisual, context_features, hybrid_scores
from rcr.proposed.nn.selector import image_positions
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    load_artifact,
    paired_ci,
)
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_reasoner.scorer import role_cosines
from scripts.experiments.context_repair.binding import ordered_predicate, symmetric
from scripts.experiments.context_repair.conjunction import (
    POSE_CAP,
    compress_spatial,
    has_conjunction,
    witness_correction,
)
from scripts.experiments.context_repair.pose_pairs import subject_poses
from scripts.experiments.context_repair.pose_reader import native_scores, veto
from scripts.experiments.context_repair.region_readout import Evidence, corrections
from scripts.experiments.context_repair.regions import pair_key
from scripts.experiments.context_repair.witnesses import Gallery, witnesses


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def read_caption(bank, gallery, sample, image, slots, pose, use_pixel, control):
    parsed = condition(sample)
    if parsed is None:
        return {k: 0.0 for k in ("selected", "A4", "unbound", "geometry_only")}
    det = gallery.det
    row = det.by_id[image]
    ix = det.offsets[row] + torch.tensor(slots)
    geometry, order = image_positions(det.load_geometry(row))
    geometry, order = geometry[slots][None], order[slots][None]
    body, head, scene = (
        gallery.body[ix][None],
        gallery.head[ix][None],
        bank.scene[row : row + 1],
    )
    if control:
        geometry, order = torch.zeros_like(geometry), torch.zeros_like(order)
        if control == "visual_null":
            body, head, scene = (
                torch.zeros_like(body),
                torch.zeros_like(head),
                torch.zeros_like(scene),
            )
        else:
            body = bank.means["body"].expand_as(body)
            head = F.normalize(gallery.head.mean(0), dim=0).expand_as(head)
            scene = bank.means["scene"].expand_as(scene)
    visual = PairVisual(body, head, scene, geometry, order)
    text = torch.stack([bank.text[p] for p in parsed.prompts])
    edges = [(e.actor, e.other, e.kind, e.sign) for e in parsed.edges]
    values = torch.cat(
        [
            context_features(text, parsed.cues, edges, x)
            for x in (visual, visual.flipped())
        ]
    )
    original = hybrid_scores(values)
    g = (
        HYBRID_WEIGHTS["horizontal"] * values[:, 4]
        + HYBRID_WEIGHTS["position"] * values[:, 5]
    )
    spatial = compress_spatial(g, torch.tensor(has_conjunction(sample)))
    piece = g + spatial
    delta_pixel = torch.zeros(2)
    if use_pixel:
        region = torch.cat(
            [
                bank.read(sample, [image], [order], control)
                for order in (slots, slots[::-1])
            ]
        )
        delta_pixel = corrections(region)["pixel_bound"]
    logits = pose[ix]
    if control == "visual_null":
        logits = torch.zeros_like(logits)
    elif control == "text_only":
        logits = pose.mean(0).expand_as(logits)
    facts = subject_poses(sample)
    delta_pose = torch.zeros(2)
    if facts:
        delta_pose = torch.stack(
            [veto(scores[None], facts)[0] for scores in (logits, logits.flip(0))]
        ).clamp_min(-POSE_CAP)
    hit = witnesses(sample)
    delta_witness = torch.zeros(2)
    if hit and control is None:
        imgs = torch.tensor([row])
        read = torch.stack(
            [
                gallery.score(imgs, torch.tensor([p]), hit, bank.text, contrast=True)
                for p in (slots, slots[::-1])
            ],
            1,
        )
        delta_witness = witness_correction(read, torch.tensor([True]))[0]
    h = original + spatial + delta_pixel + torch.minimum(delta_pose, delta_witness)
    semantic = h - piece
    shared = symmetric(semantic)
    fraction = 1.0 if ordered_predicate(sample) else 1.0 / 3
    selected = piece + shared + fraction * (semantic - shared)
    rel = relations(sample)
    if any(r.directed for r in rel):
        contrast = []
        for role in rel:
            if not role.directed:
                contrast.append(body.new_zeros(()))
                continue
            prompts = torch.stack(
                [bank.text[k] for k in (role.actor_prompt, role.other_prompt)]
            )
            pair = body[:, [role.actor, role.other]]
            contrast.append(role_cosines(prompts, pair, pair[:, :, None])[1][0])
        selected[0] += 0.45 * torch.stack(contrast).mean()
    return {
        "selected": float(selected[0]),
        "A4": float(original[0]),
        "unbound": float(h.mean()),
        "geometry_only": float(piece[0]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "pilot",
        "detections",
        "crops",
        "scene",
        "text",
        "extra",
        "pose",
        "plan",
        "regions",
        "supervision",
        "out",
    ):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--baseline", nargs=2, action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    data = load_rcr_data(args.pilot)
    det = DetectionCache(args.detections)
    crop = CropCache(args.crops)
    crop.validate_detections(det)
    text = {}
    for source in (args.text, args.extra):
        bank = load(source)
        text.update(zip(bank["texts"], bank["vectors"], strict=True))
    words = {"texts": list(text), "vectors": torch.stack(list(text.values()))}
    plan = json.loads(args.plan.read_text())
    regions = load(args.regions)
    if (
        regions["plan_sha256"] != sha256_file(args.plan)
        or plan["detect_id"] != det.cache_id
    ):
        raise ValueError("region artifact differs from the verified reading plan")
    bank = Evidence(
        det, crop, load(args.scene)["scene"], plan, regions, words, scene_text=words
    )
    gallery = Gallery(det, crop)
    poses = load(args.pose)
    native = native_scores(
        gallery.body, gallery.head, crop.head_valid, poses["vectors"]
    )
    people = torch.cat((gallery.body, gallery.head), -1)
    audit = json.loads(args.supervision.read_text())["dev_examples"]
    records, checks = {}, {}
    for name, path in args.baseline:
        baseline, _, rows = load_artifact(path, data)
        sample_index = {r["sample_id"]: i for i, r in enumerate(rows)}
        gallery_index = {v: k for k, v in enumerate(baseline["gallery_ids"])}
        seed = baseline["provenance"]["checkpoint_seed"]
        posed = native + people @ poses["weights"][seed]["reviewed_pose"].T
        reads = {r["i"]: r["columns"] for r in plan["baseline_runs"][name]["rows"]}
        group = album_components(rows)
        pairs = []
        for row in audit:
            i = sample_index[row["sample_id"]]
            image = row["target"]
            j = baseline["coarse_topm"][i].eq(gallery_index[image]).nonzero().flatten()
            if not len(j) or not baseline["context_support"][i, j[0]]:
                continue
            j = int(j[0])
            slots = baseline["target_slots"][i][j].tolist()
            use = (
                str(j) in reads.get(i, {}) and pair_key(image, slots) in bank.pair_rows
            )
            values = {}
            for control in (None, "visual_null", "text_only"):
                positive, negative = [
                    read_caption(
                        bank, gallery, row[k], image, slots, posed, use, control
                    )
                    for k in ("positive", "negative")
                ]
                values[control or "visual"] = {
                    a: score - negative[a] for a, score in positive.items()
                }
            pairs.append(
                {
                    "sample_id": row["sample_id"],
                    "pure_swap": row["pure_swap"],
                    "cluster": str(group[i]),
                    "pixel": use,
                    "margins": values,
                }
            )
        records[name] = pairs
        results = defaultdict(dict)
        for subset, subset_pairs in (
            ("all_supported", pairs),
            ("pure_swap", [r for r in pairs if r["pure_swap"]]),
        ):
            for control in ("visual", "visual_null", "text_only"):
                for arm in ("A4", "selected", "unbound", "geometry_only"):
                    z = np.array([r["margins"][control][arm] for r in subset_pairs])
                    results[subset][f"{control}.{arm}"] = {
                        "correct": int((z > 1e-6).sum()),
                        "wrong": int((z < -1e-6).sum()),
                        "n": len(z),
                        "ci95": paired_ci(
                            z > 1e-6, [r["cluster"] for r in subset_pairs]
                        )["ci95"]
                        if len(z)
                        else None,
                    }
        checks[name] = dict(results)
        print(name, len(pairs), results["all_supported"]["visual.selected"], flush=True)
    write_json(
        args.out,
        {"rows": records, "checks": checks, "catalog_verified_pairs": len(audit)},
    )


if __name__ == "__main__":
    main()
