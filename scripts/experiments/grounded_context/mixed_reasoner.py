"""Test image supervision from certified horizontal geometry on TRAIN."""

import argparse
import hashlib
from collections import defaultdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from audit_labels import read_canonical
from audit_ladder import Archive, arguments
from conditions import condition
from context_inputs import condition_record
from diagnose import native_text
from fit_reasoner import accuracy, collect
from inputs import load, read
from reasoner import LearnedReasoner, PairVisuals, features

from rcr.common.data import inference_sample
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.proposed.supervision import align_identities


def prepare(args):
    archive = Archive(args)
    root = args.root / "dataset/data/final"
    data = read_canonical(root)
    minimum, negatives = (
        args.config["minimum_normalized_gt_separation"],
        args.config["negative_images_per_query"],
    )
    original_path = args.output / "context-inputs.json"
    payload = read(original_path)
    dictionary = {caption: i for i, caption in enumerate(payload["texts"])}
    indexed = defaultdict(set)
    for image in archive.det.image_ids:
        if data.images_by_id[image]["path"].startswith("train/"):
            for h in data.gt_head_boxes_by_image.get(image, []):
                indexed[str(h["identity_id"])].add(image)

    @cache
    def observations(image):
        index = archive.det.by_id[image]
        meta = archive.det.load_geometry(index)
        heads = data.gt_head_boxes_by_image.get(image, [])
        slots = align_identities(meta, heads)
        width = meta["image_size"][0]
        head_x = {
            str(box["identity_id"]): (box["x"] + 0.5 * box["width"]) / width
            for box in heads
        }
        return slots, head_x

    def box_info(image, identities, edge):
        slots, x = observations(image)
        if any(slots.count(z) != 1 or z not in x for z in identities):
            return None
        dx = x[identities[edge.actor]] - x[identities[edge.other]]
        return [slots.index(z) for z in identities], dx * edge.sign

    examples = []
    for qid in data.splits["train"]:
        row = data.samples_by_id[qid]
        target = row["target_image_id"]
        if target not in archive.det.by_id or target not in row["positive_image_ids"]:
            continue
        if len(row["subjects"]) != 2 or any(
            len(x["identity_ids"]) != 1 for x in row["subjects"]
        ):
            continue
        parsed = condition(inference_sample(row))
        edges = (
            [edge for edge in parsed.edges if edge.kind == "horizontal"]
            if parsed
            else []
        )
        if len(edges) != 1:
            continue
        edge = edges[0]
        ids = [str(s["identity_ids"][0]) for s in row["subjects"]]
        positive = box_info(target, ids, edge)
        if positive is None or positive[1] < minimum:
            continue
        allowed = indexed[ids[0]] & indexed[ids[1]]
        allowed -= {row["query_image_id"], *row["positive_image_ids"]}
        album = target.split("_")[0]
        invalid = [
            (image, info)
            for image in allowed
            if (info := box_info(image, ids, edge)) is not None and info[1] <= -minimum
        ]
        invalid.sort(key=lambda v: (v[0].split("_")[0] != target.split("_")[0], v[0]))
        for image, (slots, dx) in invalid[:negatives]:
            examples.append(
                {
                    "query_id": qid,
                    "claim": condition_record(parsed, dictionary),
                    "positive": archive.det.by_id[target],
                    "negative": archive.det.by_id[image],
                    "positive_slots": positive[0],
                    "negative_slots": slots,
                    "positive_head_gap": positive[1],
                    "negative_head_gap": dx,
                    "album": album,
                }
            )
    payload["texts"] = list(dictionary)
    payload["certified_image_pairs"] = examples
    payload["certified_image_source_sha256"] = sha256_file(original_path)
    payload["counts"]["certified_image_queries"] = len(
        {row["query_id"] for row in examples}
    )
    payload["counts"]["certified_image_pairs"] = len(examples)
    write_json(args.output / "mixed-inputs.json", payload)
    print(
        "Certified TRAIN image pairs",
        len(examples),
        "queries",
        payload["counts"]["certified_image_queries"],
        flush=True,
    )


def exclude_calibration(album, settings):
    return (
        int(hashlib.sha256(album.encode()).hexdigest(), 16) % settings["album_modulus"]
        != 0
    )


def gather_image(visuals, text, rows):
    yes, no = [], []
    for row in rows:
        view_yes, view_no = (
            visuals.gather(
                torch.tensor([row[key]]), torch.tensor([row[key + "_slots"]])
            )
            for key in ("positive", "negative")
        )
        yes.append(features(text, row["claim"], view_yes)[0])
        no.append(features(text, row["claim"], view_no)[0])
    return torch.stack(yes), torch.stack(no)


def train(
    model,
    text,
    image,
    text_mask,
    image_mask,
    settings,
    seed,
    image_weight,
    image_weights,
):
    torch.manual_seed(seed)
    device = text[0].device
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    batches = torch.Generator(device=device).manual_seed(seed + 212)
    text_indices, image_indices = (
        text_mask.nonzero().flatten(),
        image_mask.nonzero().flatten(),
    )
    probability = image_weights[image_indices]
    held = {}
    with torch.no_grad():
        for key, (pair, mask) in (
            ("pure", (text, text_mask)),
            ("image", (image, image_mask)),
        ):
            held[key] = accuracy(model(pair[0][~mask]) - model(pair[1][~mask]))
        anchor = [
            (model(pair[0]).detach(), model(pair[1]).detach()) for pair in (text, image)
        ]
    model.train()
    losses = []
    for _ in range(settings["steps"]):
        t = text_indices[
            torch.randint(
                len(text_indices),
                (settings["batch_size"],),
                device=device,
                generator=batches,
            )
        ]
        j = image_indices[
            torch.multinomial(
                probability, settings["batch_size"], replacement=True, generator=batches
            )
        ]
        predictions = [
            (model(pair[0][idx]), model(pair[1][idx]))
            for pair, idx in ((text, t), (image, j))
        ]
        loss = F.softplus(
            -(predictions[0][0] - predictions[0][1]) / settings["text_temperature"]
        ).mean()
        img_loss = F.softplus(
            -(predictions[1][0] - predictions[1][1]) / settings["image_temperature"]
        ).mean()
        regularization = (
            sum(
                (new - old[idx]).square().mean()
                for idx, outputs, origins in zip(
                    (t, j), predictions, anchor, strict=True
                )
                for new, old in zip(outputs, origins, strict=True)
            )
            / 4
        )
        loss = (
            loss + image_weight * img_loss + settings["regularization"] * regularization
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    after = {}
    with torch.no_grad():
        for key, (pair, mask) in (
            ("pure", (text, text_mask)),
            ("image", (image, image_mask)),
        ):
            after[key] = accuracy(model(pair[0][~mask]) - model(pair[1][~mask]))
    return {
        "held_training_before": held,
        "held_training_after": after,
        "steps": settings["steps"],
        "loss_first": losses[:8],
        "loss_last": losses[-8:],
        "actual_image_weight": image_weight,
    }


def gpu(args):
    path = args.output / "mixed-inputs.json"
    payload = read(path)
    detector = DetectionCache(args.detections)
    crop, scenes = load(args.crops), load(args.scene)
    assert (
        detector.cache_id == payload["detection_cache_id"] == crop["detection_cache_id"]
    )
    assert detector.image_ids == scenes["image_ids"] == crop["image_ids"]
    assert payload["crop_index_sha256"] == sha256_file(args.crops)
    assert payload["encoder"] == crop["encoder"] == scenes["image_encoder"]
    assert torch.equal(detector.offsets, crop["offsets"])
    scene = scenes["global_features"].half()
    language, _ = native_text(payload["texts"])
    language = language.clone()
    language[0].zero_()
    provenance = {
        "input_sha256": sha256_file(path),
        "protocol_sha256": sha256_file(args.protocol),
        "scene_index_sha256": sha256_file(args.scene),
        "crop_index_sha256": payload["crop_index_sha256"],
        "detector_cache_id": detector.cache_id,
        "encoder": payload["encoder"],
        "counts": payload["counts"],
        "warm_checkpoint_sha256": sha256_file(args.initial),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }
    save_torch(
        {"text": language, "provenance": provenance},
        args.output / "mixed-text.pt",
    )
    visual = PairVisuals(SimpleNamespace(det=detector, crop=crop), scene)
    text_pairs = [row for row in payload["train"] if row["kind"] == "pure"]
    image_pairs = payload["certified_image_pairs"]
    device = torch.device("cuda")
    text = tuple(v.to(device) for v in collect(text_pairs, visual, language))
    images = tuple(v.to(device) for v in gather_image(visual, language, image_pairs))
    settings = args.config
    mask_text = torch.tensor(
        [exclude_calibration(r["album"], settings) for r in text_pairs], device=device
    )
    mask_image = torch.tensor(
        [exclude_calibration(r["album"], settings) for r in image_pairs], device=device
    )
    multiplicity = defaultdict(int)
    for r in image_pairs:
        multiplicity[r["query_id"]] += 1
    weights = torch.tensor(
        [1 / multiplicity[r["query_id"]] for r in image_pairs], device=device
    )
    base = load(args.initial)["models"]
    models, report = {}, {}
    for seed in (0, 21):
        initial = base[f"learned_pure/{seed}"]
        models[f"learned_pure/{seed}"] = initial
        for arm, multiplier in (
            ("mixed_text", 0.0),
            ("mixed_geometry", settings["image_weight"]),
        ):
            model = LearnedReasoner().to(device).eval()
            model.load_state_dict(initial)
            result = train(
                model,
                text,
                images,
                mask_text,
                mask_image,
                settings,
                seed,
                multiplier,
                weights,
            )
            models[f"{arm}/{seed}"] = {
                k: v.cpu() for k, v in model.state_dict().items()
            }
            report[f"{arm}/{seed}"] = result
            print(
                arm,
                seed,
                result["held_training_before"],
                result["held_training_after"],
                flush=True,
            )
    save_torch(
        {"models": models, "provenance": provenance}, args.output / "mixed-models.pt"
    )
    write_json(
        args.output / "mixed-fit.json",
        {
            **provenance,
            "metrics": report,
            "held_text": int((~mask_text).sum()),
            "held_images": int((~mask_image).sum()),
        },
    )


if __name__ == "__main__":
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("stage", choices=["prepare", "fit"])
    for key in ("protocol", "crops", "scene", "detections", "initial"):
        cli.add_argument(f"--{key}", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    args.protocol = args.protocol or args.output / "context-round4.json"
    args.config = read(args.protocol)["fit"]
    (prepare if args.stage == "prepare" else gpu)(args)
