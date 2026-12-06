"""Tune a shared scale on reserved TRAIN albums and use an equal DEV grid."""

import argparse
import json
from pathlib import Path

import torch

from rcr.common.data import inference_sample, load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.evaluation.evaluate import TopMSelectionEvaluator
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.calibration import context_scale
from scripts.experiments.context_reasoner.diagnose import (
    label_sets,
    load_artifact,
    shortlist_masks,
)
from scripts.experiments.context_reasoner.evaluate import choice_scores
from scripts.experiments.context_reasoner.scorer import INDEX
from scripts.experiments.context_repair.binding import (
    directed_role_bonus,
    ordered_predicate,
    score_arms,
)
from scripts.experiments.context_repair.conjunction import arms_for, compress_spatial
from scripts.experiments.context_repair.diagnostic import assemble
from scripts.experiments.context_repair.pose_reader import native_scores
from scripts.experiments.context_repair.region_readout import (
    Evidence,
    corrections,
    pack_cohort,
)
from scripts.experiments.context_repair.witnesses import Gallery


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def evaluate(args):
    torch.set_num_threads(3)
    data = load_rcr_data(args.pilot)
    plan = json.loads(args.plan.read_text())
    reserved = json.loads(args.reserved.read_text())
    qids = {r["sample_id"] for r in reserved["rows"]}
    det = DetectionCache(args.detections)
    crops = CropCache(args.crops)
    crops.validate_detections(det)
    text = load(args.text)
    vectors = dict(zip(text["texts"], text["vectors"], strict=True))
    vectors.update(
        zip(
            load(args.extra_text)["texts"],
            load(args.extra_text)["vectors"],
            strict=True,
        )
    )
    text = {"texts": list(vectors), "vectors": torch.stack(list(vectors.values()))}
    regions = load(args.regions)
    if (
        regions["plan_sha256"] != sha256_file(args.plan)
        or plan["detect_id"] != det.cache_id
    ):
        raise ValueError("calibration crop provenance differs")
    bank = Evidence(
        det, crops, load(args.scene)["scene"], plan, regions, text, scene_text=text
    )
    gallery = Gallery(det, crops)
    posture = load(args.pose)
    people = torch.cat((gallery.body, gallery.head), -1)
    native = native_scores(
        gallery.body, gallery.head, crops.head_valid, posture["vectors"]
    )
    packed = load(args.dev_scores)
    results = {}
    for seed in (0, 21):
        train_file = args.baselines / f"train-{seed}.pt"
        training, _, rows = load_artifact(train_file, data)
        route = plan["baseline_runs"][f"train-{seed}"]
        if route["baseline_sha256"] != sha256_file(train_file):
            raise ValueError("TRAIN ranking changed before calibration")
        use = torch.tensor([r["sample_id"] in qids for r in rows])[:, None]
        route = {**route, "rows": [e for e in route["rows"] if e["sample_id"] in qids]}
        context = {
            **training,
            "complete_support": training["complete_support"] & use,
            "context_support": training["context_support"] & use,
        }
        score = native + people @ posture["weights"][seed]["reviewed_pose"].T
        fixed, poses, witness = assemble(
            context, rows, det, gallery, vectors, score, True
        )
        read, present, _ = pack_cohort(data, context, rows, bank, route)
        arms, support, cap = arms_for(
            context,
            rows,
            fixed,
            {
                "use": present,
                "additions": corrections(read),
            },
            poses,
            witness,
        )
        geometry = fixed["features"][..., INDEX["geometry"]]
        geometry = geometry + compress_spatial(geometry, cap)
        legal_order = torch.tensor(
            [ordered_predicate(inference_sample(row)) for row in rows]
        )[:, None]
        channels = torch.zeros((*arms["conjunction"].shape, 5))
        typed = score_arms(
            arms["conjunction"], geometry, channels, legal_order, torch.zeros(5)
        )
        typed["explicit_roles"] = typed["selective_bound"] + directed_role_bonus(
            rows,
            support,
            fixed["features"],
        )
        target = {"A4": arms["A4"], "explicit_roles": typed["explicit_roles"]}
        dev_file = args.baselines / f"dev-{seed}.pt"
        dev, original, samples = load_artifact(dev_file, data)
        _, same = shortlist_masks(dev, *label_sets(data, dev, samples))
        selector = TopMSelectionEvaluator(samples, dev)
        record = packed["scores"][f"dev-{seed}"]
        results[seed] = {}
        for arm, h in target.items():
            sigma, n = context_scale(h[..., 0], support, 4, 0.20)
            results[seed][arm] = {
                "training_queries": n,
                "scale": sigma,
                "grid": choice_scores(
                    dev,
                    selector,
                    same,
                    record["H"][arm],
                    record["support"],
                    sigma,
                    original["overall"]["id_r1"],
                ),
            }
        print(
            seed,
            {k: (v["scale"], v["training_queries"]) for k, v in results[seed].items()},
            flush=True,
        )
    write_json(
        args.out,
        {
            "arms": results,
            "reference_album_disjoint_from_pose_fit": len(qids),
            "inputs_sha256": {
                k: sha256_file(getattr(args, k))
                for k in (
                    "reserved",
                    "plan",
                    "regions",
                    "text",
                    "extra_text",
                    "scene",
                    "pose",
                    "dev_scores",
                )
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "pilot",
        "plan",
        "reserved",
        "detections",
        "crops",
        "text",
        "extra-text",
        "regions",
        "scene",
        "pose",
        "dev-scores",
        "baselines",
        "out",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
