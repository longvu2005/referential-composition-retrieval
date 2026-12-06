"""Fit and evaluate a targeted contradiction reader using audited pose statements."""

import argparse
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from functools import cache
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import derived_generator, numerical_runtime, seed_everything
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.nn.encoders import encode_native_text
from rcr.proposed.scores import context_readout
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    re_rank,
    subsets,
    summarize,
)
from scripts.experiments.context_reasoner.evaluate import paired
from scripts.experiments.context_reasoner.fit import split_albums
from scripts.experiments.context_reasoner.supervision import slots_for
from scripts.experiments.context_repair.pose_pairs import subject_poses

LABELS = ("standing", "seated", "lying")
TEXTS = [
    "a photo of a person standing upright on their feet",
    "a photo of a person sitting down in a seated pose",
    "a photo of a person lying down on a surface",
]
POLICIES = ("native_pose", "reviewed_pose", "same_id_pose")


def plan(args):
    data = load_rcr_data(args.canonical)
    det = DetectionCache(args.detections)
    audit = json.loads(args.pose_audit.read_text())

    @cache
    def labels(image):
        return align_identities(
            det.load_geometry(det.by_id[image]),
            data.gt_head_boxes_by_image[image],
            settings={"head_iou": 0.50, "match_offset": 0.30},
        )

    def people(row, image):
        if image not in det.by_id:
            return None
        found = slots_for(row, labels(image))
        if found is None:
            return None
        start = int(det.offsets[det.by_id[image]])
        return [start + slot for slot in found]

    atoms = []
    for image, known in audit["atoms"].items():
        if image not in det.by_id:
            continue
        start = int(det.offsets[det.by_id[image]])
        slots = labels(image)
        for person, note in known.items():
            if slots.count(person) == 1:
                atoms.append(
                    {
                        "slot": start + slots.index(person),
                        "label": LABELS.index(note["pose"]),
                        "album_component": image.split("_", 1)[0],
                    }
                )
    pairs = []
    for qid, contrast in audit["contrasts"].items():
        row = data.samples_by_id[qid]
        if qid not in data.splits["train"]:
            raise ValueError("pose reader fitting is limited to TRAIN")
        state = subject_poses(row)
        roles = sorted(state)
        if not roles:
            continue
        positives = [
            (image, slots)
            for image in contrast["positive"]
            if (slots := people(row, image))
        ]
        negatives = [
            (negative["image"], slots)
            for negative in contrast["negative"]
            if (slots := people(row, negative["image"]))
        ]
        for positive_image, positive in positives[:3]:
            for negative_image, negative in negatives[:6]:
                pairs.append(
                    {
                        "sample_id": qid,
                        "positive": [positive[i] for i in roles],
                        "negative": [negative[i] for i in roles],
                        "labels": [LABELS.index(state[i]) for i in roles],
                        "albums": sorted(
                            {
                                image.split("_", 1)[0]
                                for image in (
                                    row["query_image_id"],
                                    positive_image,
                                    negative_image,
                                )
                            }
                        ),
                    }
                )
    write_json(
        args.output,
        {
            "det_id": det.cache_id,
            "labels": LABELS,
            "atoms": atoms,
            "pairs": pairs,
            "pose_audit_sha256": sha256_file(args.pose_audit),
        },
    )
    print(
        len(atoms),
        "crop pose facts",
        len({r["sample_id"] for r in pairs}),
        "supported query IDs",
        len(pairs),
        "verified-source image contrasts",
        Counter(LABELS[r["label"]] for r in atoms),
        flush=True,
    )


def native_scores(body, head, valid, vectors):
    score = body @ vectors.T
    head_score = head @ vectors.T
    return 20 * (0.90 * score + 0.10 * torch.where(valid[..., None], head_score, score))


def fit_weights(features, native, atoms, pairs, seed, *, with_pairs, steps=240):
    seed_everything(seed)
    dev = {r["album_component"] for r in split_albums(atoms)[1]}
    train = [r for r in atoms if r["album_component"] not in dev]
    pairs = [r for r in pairs if not dev.intersection(r["albums"])]
    held = [r for r in atoms if r["album_component"] in dev]
    if with_pairs and not pairs:
        raise ValueError("no TRAIN image contrasts after reserving calibration albums")
    if not train or not held:
        raise ValueError(
            "TRAIN crop facts need separate fitting and calibration albums"
        )
    device = features.device
    ids = torch.tensor([r["slot"] for r in train], device=device)
    labels = torch.tensor([r["label"] for r in train], device=device)
    class_weights = labels.bincount(minlength=len(LABELS)).float().clamp_min(20).rsqrt()
    model = torch.nn.Linear(features.shape[-1], len(LABELS), bias=False, device=device)
    torch.nn.init.zeros_(model.weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.04)
    pair_count = len(pairs)
    pos = torch.tensor(
        [r["positive"] + [0] * (2 - len(r["labels"])) for r in pairs], device=device
    )
    neg = torch.tensor(
        [r["negative"] + [0] * (2 - len(r["labels"])) for r in pairs], device=device
    )
    state = torch.tensor(
        [r["labels"] + [-1] * (2 - len(r["labels"])) for r in pairs], device=device
    )
    autocast = device.type == "cuda" and torch.cuda.is_bf16_supported()
    started = perf_counter()
    grads = 0.0
    for step in range(steps):
        rng = derived_generator(seed, "same-id-fit" if with_pairs else "pose-fit", step)
        chosen = torch.randperm(len(train), generator=rng)[:64].to(device)
        sampled = ids[chosen]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast):
            logits = native[sampled] + model(features[sampled])
            loss = F.cross_entropy(logits.float(), labels[chosen], weight=class_weights)
            if with_pairs:
                indices = torch.randperm(pair_count, generator=rng)[:48].to(device)
                wanted = state[indices]
                present = wanted.ge(0)
                desired = wanted.clamp_min(0)[..., None]
                pos_ids, neg_ids = pos[indices], neg[indices]
                log_freq = [
                    (native[j] + model(features[j]))
                    .float()
                    .log_softmax(-1)
                    .gather(-1, desired)
                    .squeeze(-1)
                    .masked_fill(~present, 0)
                    .sum(1)
                    / present.sum(1)
                    for j in (pos_ids, neg_ids)
                ]
                loss = loss + F.softplus(log_freq[1] - log_freq[0]).mean()
        loss = loss + 0.12 * model.weight.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = model.weight.grad
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("pose reader produced a non-finite gradient")
        grads += gradient.norm().item()
        optimizer.step()

    with torch.no_grad():
        sampled = torch.tensor([r["slot"] for r in held], device=device)
        truth = torch.tensor([r["label"] for r in held], device=device)
        scores = native[sampled] + model(features[sampled])
        return model.weight.detach().cpu(), {
            "training_atoms": len(train),
            "calibration_atoms": len(held),
            "training_image_pairs": pair_count if with_pairs else 0,
            "calibration_accuracy": float(scores.argmax(1).eq(truth).float().mean()),
            "native_accuracy": float(
                native[sampled].argmax(1).eq(truth).float().mean()
            ),
            "bf16": autocast,
            "mean_gradient_norm": grads / steps,
            "elapsed_seconds": perf_counter() - started,
            "steps": steps,
        }


def train(args):
    data = json.loads(args.plan.read_text())
    crop = CropCache(args.crops)
    if crop.detection_cache_id != data["det_id"]:
        raise ValueError("pose fit uses different crop slots")
    device = torch.device(args.device)
    vectors = encode_native_text(TEXTS, device)
    body = F.normalize(crop.body.to(device).float(), dim=-1)
    heads = F.normalize(crop.head.to(device).float(), dim=-1)
    valid = crop.head_valid.to(device)
    features = torch.cat((body, heads), -1)
    native = native_scores(body, heads, valid, vectors.to(device))
    weights, reports = {}, {}
    for seed in args.seed:
        weights[seed], reports[seed] = {}, {}
        for arm in POLICIES[1:]:
            weights[seed][arm], reports[seed][arm] = fit_weights(
                features,
                native,
                data["atoms"],
                data["pairs"],
                seed,
                with_pairs=arm == "same_id_pose",
            )
        print(seed, reports[seed], flush=True)
    return {
        "weights": weights,
        "vectors": vectors,
        "labels": LABELS,
        "fit": reports,
        "plan_sha256": sha256_file(args.plan),
        "runtime": numerical_runtime(device),
    }


def veto(logits, claims):
    probabilities = logits.softmax(-1)
    deficits = []
    for slot, label in claims.items():
        by_role = probabilities[:, slot]
        wanted = by_role[:, LABELS.index(label)]
        deficits.append((by_role.amax(1) - wanted).clamp_min(0))
    return -2.2 * torch.stack(deficits).amax(0)


def evaluate(args):
    data = load_rcr_data(args.pilot)
    det = DetectionCache(args.detections)
    crop = CropCache(args.crops)
    crop.validate_detections(det)
    fit = torch.load(args.weights, weights_only=True, map_location="cpu")
    body = F.normalize(crop.body.float(), dim=-1)
    head = F.normalize(crop.head.float(), dim=-1)
    features = torch.cat((body, head), -1)
    native = native_scores(body, head, crop.head_valid, fit["vectors"])
    parts, mechanism, ranks = {}, {}, {}
    for file in args.baseline:
        baseline, _, samples = load_artifact(file, data)
        seed = baseline["provenance"]["checkpoint_seed"]
        labels = label_sets(data, baseline, samples)
        claims = [
            subject_poses(row) if len(row["subjects"]) == 2 else {} for row in samples
        ]
        raw = torch.stack(
            (baseline["h_bound"], 2 * baseline["h_unbound"] - baseline["h_bound"]), -1
        )
        support = baseline["context_support"]
        complete = baseline["complete_support"] & baseline["confidence"].gt(0)
        activated = torch.tensor([bool(facts) for facts in claims])[:, None] & complete
        result = {"A4": baseline}
        differences = {}
        for method in POLICIES:
            scores = native
            if method in fit["weights"][seed]:
                scores = scores + features @ fit["weights"][seed][method].T
            h = raw.clone()
            for i, facts in enumerate(claims):
                ids = activated[i].nonzero().flatten()
                if not len(ids):
                    continue
                images = torch.tensor(
                    [
                        det.by_id[baseline["gallery_ids"][j]]
                        for j in baseline["coarse_topm"][i, ids].tolist()
                    ]
                )
                slots = baseline["target_slots"][i][ids].long()
                selected = scores[det.offsets[images, None] + slots]
                for order, block in enumerate((selected, selected.flip(1))):
                    h[i, ids, order] += veto(block, facts)
            scale = baseline["score_config"]["calibration"]["context_scale"]
            for name, use in (
                (method, support | activated),
                (f"{method}_common", support),
            ):
                readout = context_readout(h[..., 0], h.mean(-1), use, scale)[0]
                result[name] = re_rank(baseline, readout)
            differences[method] = h - raw
        mechanism[seed] = {
            "activated": activated,
            "raw_differences": differences,
            "baseline_sha256": sha256_file(file),
        }
        parts[seed] = {
            arm: measure(data, samples, z, labels) for arm, z in result.items()
        }
        ranks[seed] = {arm: z["rankings"] for arm, z in result.items()}
        print(
            seed,
            {
                arm: round(100 * z["overall"]["full_map"], 4)
                for arm, z in parts[seed].items()
            },
            flush=True,
        )
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save({"scores": mechanism, "rankings": ranks}, args.output / "outputs.pt")
    write_json(
        args.output / "report.json",
        {
            "weights_sha256": sha256_file(args.weights),
            "paired": paired(parts, subsets(samples), album_components(samples)),
            "fit": fit["fit"],
            "metrics": parts,
            "summary": {
                seed: {k: summarize(v) for k, v in arms.items()}
                for seed, arms in parts.items()
            },
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    prepare = sub.add_parser("plan")
    for key in ("canonical", "detections", "pose-audit", "output"):
        prepare.add_argument(f"--{key}", required=True, type=Path)
    apply = sub.add_parser("train")
    for key in ("plan", "crops"):
        apply.add_argument(f"--{key}", required=True, type=Path)
    apply.add_argument("--seed", nargs="+", type=int, default=[0, 21])
    apply.add_argument("--device", default="cuda")
    ev = sub.add_parser("evaluate")
    for key in ("pilot", "detections", "crops", "weights", "output"):
        ev.add_argument(f"--{key}", required=True, type=Path)
    ev.add_argument("--baseline", type=Path, nargs="+", required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.stage == "plan":
        plan(args)
    elif args.stage == "evaluate":
        evaluate(args)
    else:
        with redirect_stdout(sys.stderr):
            artifact = train(args)
        torch.save(artifact, sys.stdout.buffer)


if __name__ == "__main__":
    main()
