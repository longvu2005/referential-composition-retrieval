"""Run the DEV-locked repair on archived, previously opened cohorts."""

import argparse
import json
from pathlib import Path

import torch

from rcr.common.data import inference_sample, load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.conditions import condition
from rcr.proposed.contracts import HYBRID_WEIGHTS
from rcr.proposed.nn.reasoning import PairVisual, context_features
from rcr.proposed.nn.selector import image_positions
from rcr.proposed.scores import context_readout
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    re_rank,
    shortlist_masks,
    subsets,
    summarize,
)
from scripts.experiments.context_reasoner.evaluate import catalog_accuracy, paired
from scripts.experiments.context_reasoner.predicates import relations, role_prompts
from scripts.experiments.context_reasoner.scorer import FEATURES, INDEX, role_cosines
from scripts.experiments.context_repair.binding import (
    directed_role_bonus,
    ordered_predicate,
    score_arms,
    strict_role_results,
)
from scripts.experiments.context_repair.conjunction import arms_for, compress_spatial
from scripts.experiments.context_repair.pose_pairs import subject_poses
from scripts.experiments.context_repair.pose_reader import native_scores, veto
from scripts.experiments.context_repair.region_readout import (
    Evidence,
    anonymized_caption,
    corrections,
    pack_cohort,
)
from scripts.experiments.context_repair.witnesses import Gallery, attributes, witnesses


def read_inputs(args, lock, plan):
    for name, baseline, final in args.baseline:
        fingerprint = sha256_file(baseline)
        if fingerprint != lock["baseline_sha256"][name]:
            raise ValueError(f"{name}: baseline changed after DEV selection")
        if fingerprint != plan["baseline_runs"][name]["baseline_sha256"]:
            raise ValueError(f"{name}: pixel views came from a different baseline")
        data = load_rcr_data(final)
        output, _, samples = load_artifact(baseline, data)
        yield name, output, data, samples


def request(args, lock, plan):
    text = set()
    for name, _, _, samples in read_inputs(args, lock, plan):
        for row in plan["baseline_runs"][name]["rows"]:
            public = inference_sample(samples[row["i"]])
            if parsed := condition(public):
                text.update(parsed.prompts)
            text.update(role_prompts(public))
            text.add(anonymized_caption(public["final_change"]))
            for witness in witnesses(public):
                text.update((witness.prompt, witness.neutral))
                if lock["attribute_contrast"]:
                    text.update(p for _, a, b in attributes(witness) for p in (a, b))
    text.discard("")
    write_json(args.out, {"texts": sorted(text), "lock_sha256": sha256_file(args.lock)})
    print(len(text), "anonymous scene, role and witness prompts", flush=True)


def geometry_read(det, images, slots, parsed):
    positions, ranks = zip(
        *[
            (loc[slot], order[slot])
            for image, slot in zip(images, slots, strict=True)
            for loc, order in [image_positions(det.load_geometry(int(image)))]
        ],
        strict=True,
    )
    zero = torch.zeros((len(images), 2, 1))
    pair = PairVisual(
        zero, zero, zero[:, 0], torch.stack(positions), torch.stack(ranks)
    )
    cues = [(edge.actor, edge.other, edge.kind, edge.sign) for edge in parsed.edges]
    outputs = []
    for visual in (pair, pair.flipped()):
        values = context_features(torch.zeros(2, 1), parsed.cues, cues, visual)
        outputs.append(
            HYBRID_WEIGHTS["horizontal"] * values[:, 4]
            + HYBRID_WEIGHTS["position"] * values[:, 5]
        )
    return torch.stack(outputs, -1)


def assemble(output, samples, det, gallery, text, postures, contrast):
    complete = output["complete_support"] & output["confidence"].gt(0)
    base = torch.stack(
        (output["h_bound"], 2 * output["h_unbound"] - output["h_bound"]), -1
    )
    shape = (*complete.shape, 2)
    fixed = torch.zeros((*shape, len(FEATURES)))
    fixed[..., INDEX["a4"]] = base
    pose = torch.zeros(shape)
    witness = torch.zeros((*shape, 3))
    witness_active = torch.zeros(len(samples), dtype=torch.bool)
    for i, sample in enumerate(samples):
        ids = complete[i].nonzero().flatten()
        if not len(ids):
            continue
        public = inference_sample(sample)
        gallery_indices = output["coarse_topm"][i, ids].tolist()
        images = torch.tensor(
            [det.by_id[output["gallery_ids"][j]] for j in gallery_indices]
        )
        slots = output["target_slots"][i][ids].long()
        if parsed := condition(public):
            fixed[i, ids, :, INDEX["geometry"]] = geometry_read(
                det, images, slots, parsed
            )
        indices = det.offsets[images, None] + slots
        if unary := subject_poses(public):
            scores = postures[indices]
            pose[i, ids] = torch.stack(
                (veto(scores, unary), veto(scores.flip(1), unary)), -1
            )
        claims = relations(public)
        if any(claim.directed for claim in claims):
            body = gallery.body[indices]
            margins = []
            for claim in claims:
                if not claim.directed:
                    margins.append(torch.zeros(len(ids)))
                    continue
                vectors = torch.stack(
                    [text[claim.actor_prompt], text[claim.other_prompt]]
                )
                visual = body[:, [claim.actor, claim.other]]
                margins.append(role_cosines(vectors, visual, visual[:, :, None])[1])
            margin = torch.stack(margins).mean(0)
            fixed[i, ids, :, INDEX["role_native_margin"]] = torch.stack(
                (margin, -margin), -1
            )
        if extra := witnesses(public):
            witness_active[i] = True
            for order, pair in enumerate((slots, slots.flip(1))):
                witness[i, ids, order] = gallery.score(
                    images,
                    pair,
                    extra,
                    text,
                    contrast=contrast,
                )
    return (
        {"features": fixed},
        {"raw_differences": {"reviewed_pose": pose}},
        {
            "raw": witness,
            "active": witness_active,
        },
    )


def evaluate(args, lock, plan):
    det = DetectionCache(args.detections)
    crop = CropCache(args.crops)
    crop.validate_detections(det)
    with torch.no_grad():
        pose = torch.load(args.pose, map_location="cpu", weights_only=True)
        regions = torch.load(args.regions, map_location="cpu", weights_only=True)
        text = torch.load(args.text, map_location="cpu", weights_only=True)
        vectors = dict(zip(text["texts"], text["vectors"], strict=True))
        scene = torch.load(args.scene, map_location="cpu", weights_only=True)["scene"]
    if (
        regions["plan_sha256"] != sha256_file(args.plan)
        or det.cache_id != plan["detect_id"]
    ):
        raise ValueError("fixed scene/crop evidence order changed")
    if sha256_file(args.pose) != lock["pose_sha256"]:
        raise ValueError("pose weights changed after DEV lock")
    bank = Evidence(det, crop, scene, plan, regions, text, scene_text=text)
    gallery = Gallery(det, crop)
    body, head = gallery.body, gallery.head
    features = torch.cat((body, head), -1)
    native = native_scores(body, head, crop.head_valid, pose["vectors"])
    reviews = json.loads(args.reviews.read_text())["reviews"]
    cohorts, ranked = {}, {}
    for name, output, data, samples in read_inputs(args, lock, plan):
        cohort = name.rsplit("-", 1)[0]
        seed = output["provenance"]["checkpoint_seed"]
        learned = native + features @ pose["weights"][seed]["reviewed_pose"].T
        fixed, posture, witness = assemble(
            output,
            samples,
            det,
            gallery,
            vectors,
            learned,
            lock["attribute_contrast"],
        )
        values, use, _ = pack_cohort(
            data, output, samples, bank, plan["baseline_runs"][name]
        )
        pixel = {"additions": corrections(values), "use": use}
        arms, mask, cap = arms_for(
            output,
            samples,
            fixed,
            pixel,
            posture,
            witness,
            witness_mode=lock["witness_veto"],
        )
        geometry = fixed["features"][..., INDEX["geometry"]]
        geometry = geometry + compress_spatial(geometry, cap)
        order = torch.tensor([ordered_predicate(inference_sample(s)) for s in samples])[
            :, None
        ]
        zero = torch.zeros((*arms["conjunction"].shape, 5))
        typed = score_arms(arms["conjunction"], geometry, zero, order, torch.zeros(5))
        typed["explicit_roles"] = typed["selective_bound"] + directed_role_bonus(
            samples,
            mask,
            fixed["features"],
        )
        raw = {
            "A4": arms["A4"],
            "context_off": torch.zeros_like(arms["A4"]),
            "region_common": arms["pixel_common"],
            "geometry_only": geometry,
            "conjunction": arms["conjunction"],
            "unbound": typed["conjunction_unbound"],
            "selected": typed[lock["arm"]],
        }
        truth = label_sets(data, output, samples)
        full, same = shortlist_masks(output, *truth)
        sigma = output["score_config"]["calibration"]["context_scale"]
        metrics, ranked[name] = {}, {}
        for arm, h in raw.items():
            score = context_readout(h[..., 0], h.mean(-1), mask, sigma)[0]
            result = output if arm == "A4" else re_rank(output, score)
            metrics[arm] = measure(data, samples, result, truth)
            ranked[name][arm] = result["rankings"]
        payload = cohorts.setdefault(
            cohort, {"metrics": {}, "summary": {}, "mechanism": {}}
        )
        payload["metrics"][name] = metrics
        payload["summary"][name] = {k: summarize(value) for k, value in metrics.items()}
        payload["mechanism"][name] = {
            "strict_role_swap": strict_role_results(raw, output, reviews, samples),
            "raw_same_id_catalog": {
                k: catalog_accuracy(v[..., 0], mask, full, same) for k, v in raw.items()
            },
            "support": {"context": int(mask.sum()), "regional": int(use.sum())},
        }
        groups = subsets(samples)
        groups["common_support"] = [
            i for i, sample in enumerate(samples) if condition(sample)
        ]
        if len(payload["metrics"]) == 2:
            payload["paired"] = paired(
                payload["metrics"], groups, album_components(samples)
            )
        print(
            name,
            {k: round(100 * m["overall"]["full_map"], 4) for k, m in metrics.items()},
            flush=True,
        )
    args.out.mkdir(exist_ok=False)
    torch.save(ranked, args.out / "rankings.pt")
    write_json(
        args.out / "report.json",
        {
            "cohorts": cohorts,
            "lock_sha256": sha256_file(args.lock),
            "input_sha256": {
                k: sha256_file(getattr(args, k))
                for k in ("plan", "regions", "scene", "text", "pose", "reviews")
            },
            "evaluation": "previously opened and diagnostic only",
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    request_cli = sub.add_parser("request")
    eval_cli = sub.add_parser("evaluate")
    for parser in (request_cli, eval_cli):
        parser.add_argument("--baseline", nargs=3, action="append", required=True)
        for key in ("lock", "plan", "out"):
            parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("detections", "crops", "scene", "regions", "text", "pose", "reviews"):
        eval_cli.add_argument(f"--{key}", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    lock = json.loads(args.lock.read_text())
    plan = json.loads(args.plan.read_text())
    if args.stage == "request":
        request(args, lock, plan)
    else:
        evaluate(args, lock, plan)


if __name__ == "__main__":
    main()
