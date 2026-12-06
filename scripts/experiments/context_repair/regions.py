"""Extract full-resolution evidence around the existing assigned BPJDet slots."""

import argparse
import hashlib
import io
import json
import math
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from functools import cache
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.geometry import letterbox_geometry
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism, numerical_runtime
from rcr.proposed.cache.scene import _LetterboxProcessor
from rcr.proposed.nn.encoders import SIGLIP_MODEL, SIGLIP_REVISION, ImageEncoder
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.diagnose import load_artifact
from scripts.experiments.context_reasoner.supervision import slots_for


def eligible_columns(output, row, budget):
    """Fixed pixel-read budget, with the complete Top-500 retained for ranking."""
    complete = output["complete_support"][row] & output["confidence"][row].gt(0)
    order = output["final_scores"][row].argsort(descending=True, stable=True)
    return order[complete[order]][:budget]


def pair_key(image, slots):
    first, second = sorted(map(int, slots))
    if first < 0 or first == second:
        raise ValueError("pixel reads require two distinct assigned detections")
    return image, first, second


def make_plan(args):
    canonical = load_rcr_data(args.canonical)
    detector = DetectionCache(args.detections)
    data = load_rcr_data(args.pilot)
    pairs, outcomes, by_image = set(), {}, {}
    fit = json.loads(args.supervision.read_text())

    @cache
    def gold(qid, image):
        if image not in detector.by_id:
            return None
        known = align_identities(
            detector.load_geometry(detector.by_id[image]),
            canonical.gt_head_boxes_by_image.get(image, ()),
            settings={"head_iou": 0.50, "match_offset": 0.30},
        )
        return slots_for(canonical.samples_by_id[qid], known)

    for name, baseline, final in args.baseline:
        dataset = data if final == "-" else load_rcr_data(final)
        output, _, samples = load_artifact(baseline, dataset)
        if output["provenance"]["caches"]["detection_cache_id"] != detector.cache_id:
            raise ValueError(f"{name}: detector geometry differs from the baseline")
        train = output["provenance"]["split"] == "train"
        # Use the same label-free selection on all seed baselines of each cohort.
        route = output["selector_eligible"].nonzero().flatten().tolist()
        if train:
            route = sorted(
                route,
                key=lambda i: hashlib.sha256(samples[i]["sample_id"].encode()).digest(),
            )[: args.train_calibration_queries]
        rows = []
        dev_review = {row["sample_id"]: row for row in fit["dev_examples"]}
        for i in sorted(route):
            ids = eligible_columns(output, i, args.budget).tolist()
            selected = {}
            qid = samples[i]["sample_id"]
            for j in ids:
                gallery_index = int(output["coarse_topm"][i, j])
                image = output["gallery_ids"][gallery_index]
                slots = output["target_slots"][i][j].tolist()
                pairs.add(pair_key(image, slots))
                selected[j] = [image, slots]
                if (
                    not train
                    and qid in dev_review
                    and image == dev_review[qid]["target"]
                ):
                    oracle = gold(qid, image)
                    if oracle is not None:
                        pairs.add(pair_key(image, oracle))
            if selected:
                rows.append({"i": i, "sample_id": qid, "columns": selected})
        outcomes[name] = {
            "baseline_sha256": sha256_file(baseline),
            "rows": rows,
            "total_reads": sum(len(r["columns"]) for r in rows),
            "train": train,
        }

    supervised = []
    if args.include_train_pairs:
        for example in fit["examples"]:
            image, qid = example["target"], example["sample_id"]
            slots = gold(qid, image)
            if slots is not None:
                pairs.add(pair_key(image, slots))
                supervised.append(
                    {
                        "sample_id": qid,
                        "image": image,
                        "slots": slots,
                        "album_component": example["album_component"],
                    }
                )
    for image, _, _ in pairs:
        row = canonical.images_by_id[image]
        relative = Path(row["path"])
        if relative.parts[0] not in ("train", "val") or ".." in relative.parts:
            raise ValueError("region extraction is limited to TRAIN and VAL")
        by_image[image] = row["path"]

    def fingerprint(image):
        return image, sha256_file(args.image_root / by_image[image])

    with ThreadPoolExecutor(max_workers=6) as pool:
        source = dict(pool.map(fingerprint, sorted(by_image)))
    write_json(
        args.output,
        {
            "decision": "Native union and assigned person evidence at 256x256",
            "detect_id": detector.cache_id,
            "budget": args.budget,
            "baseline_runs": outcomes,
            "fit_rows": supervised,
            "supervision_sha256": sha256_file(args.supervision),
            "images": {
                k: {"path": by_image[k], "sha256": v} for k, v in source.items()
            },
            "pairs": sorted(pairs),
        },
    )
    print(
        "pixel plan",
        {name: row["total_reads"] for name, row in outcomes.items()},
        len(supervised),
        "verified contrasts,",
        len(pairs),
        "pairs,",
        len(source),
        "images",
    )


def bounded_region(boxes, size, padding):
    left, top = boxes[:, :2].amin(0).tolist()
    right, bottom = boxes[:, 2:].amax(0).tolist()
    width, height = right - left, bottom - top
    box = (
        max(0, math.floor(left - width * padding)),
        max(0, math.floor(top - height * padding)),
        min(size[0], math.ceil(right + width * padding)),
        min(size[1], math.ceil(bottom + height * padding)),
    )
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("empty pair region")
    return box


def focused_views(image, boxes, pair):
    """Show the sharp assigned actor in shared context, keeping both views aligned."""
    region = bounded_region(boxes[list(pair)], image.size, 0.12)
    union = image.crop(region)
    radius = max(2.0, max(union.size) / 28)
    surround = union.filter(ImageFilter.GaussianBlur(radius))
    views = [union]
    for slot in pair:
        x1, y1, x2, y2 = boxes[slot].tolist()
        mask = Image.new("L", union.size)
        ImageDraw.Draw(mask).rectangle(
            (x1 - region[0], y1 - region[1], x2 - region[0], y2 - region[1]),
            fill=255,
        )
        views.append(Image.composite(union, surround, mask))
    return views


def stream_images(args, images):
    if args.stdin_images:
        names = {row["path"]: image for image, row in images.items()}
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
            for member in archive:
                if member.name not in names or not member.isfile():
                    raise ValueError(f"unexpected image member {member.name}")
                yield names.pop(member.name), archive.extractfile(member).read()
        if names:
            raise ValueError(f"the image stream omitted {len(names)} originals")
        return
    root = args.image_root or args.letterboxed_root
    for image, row in sorted(images.items()):
        yield image, (root / row["path"]).read_bytes()


@torch.inference_mode()
def encode(args):
    from transformers import AutoImageProcessor, SiglipVisionModel

    started = perf_counter()
    configure_determinism()
    device = torch.device("cuda")
    use_bf16 = torch.cuda.is_bf16_supported()
    plan = json.loads(args.plan.read_text())
    detector = DetectionCache(args.detections)
    if detector.cache_id != plan["detect_id"]:
        raise ValueError("region plan and cache slot ordering differ")
    processor = _LetterboxProcessor(
        AutoImageProcessor.from_pretrained(
            SIGLIP_MODEL,
            revision=SIGLIP_REVISION,
            use_fast=False,
            local_files_only=True,
        ),
        (256, 256),
    )
    model = (
        ImageEncoder(
            SiglipVisionModel.from_pretrained(
                SIGLIP_MODEL, revision=SIGLIP_REVISION, local_files_only=True
            )
        )
        .to(device)
        .eval()
    )
    by_image = defaultdict(list)
    for i, (image, first, second) in enumerate(plan["pairs"]):
        by_image[image].append((i, first, second))
    people = sorted({(image, p) for image, a, b in plan["pairs"] for p in (a, b)})
    people_index = {key: i for i, key in enumerate(people)}
    pair_views = torch.zeros(len(plan["pairs"]) * 3, 768, dtype=torch.float16)
    wide_views = torch.zeros(len(people), 768, dtype=torch.float16)
    pending, owners = [], []
    pixels_sha256 = hashlib.sha256()

    def flush():
        pixels = processor(pending, return_tensors="pt")["pixel_values"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, pooled, _ = model(pixels)
        pooled = F.normalize(pooled.float(), dim=-1).cpu().half()
        if not torch.isfinite(pooled).all():
            raise FloatingPointError("non-finite region encoding")
        for (kind, index), vector in zip(owners, pooled, strict=True):
            (pair_views if kind == "pair" else wide_views)[index] = vector
        pending.clear()
        owners.clear()

    def push(kind, index, pixels):
        pending.append(pixels)
        owners.append((kind, index))
        if len(pending) == args.batch:
            flush()

    torch.cuda.reset_peak_memory_stats()
    for i, (image, raw) in enumerate(stream_images(args, plan["images"])):
        requests = by_image[image]
        provenance = plan["images"][image]
        digest = hashlib.sha256(raw).hexdigest()
        if args.letterboxed_root is None and digest != provenance["sha256"]:
            raise ValueError(f"original RGB input differs for {image}")
        pixels_sha256.update(f"{image}:{digest}\n".encode())
        item = detector.load_geometry(detector.by_id[image])
        with Image.open(io.BytesIO(raw)) as opened:
            rgb = opened.convert("RGB")
        boxes = item["boxes_pixel"]
        if args.letterboxed_root is not None:
            if rgb.size != (256, 256):
                raise ValueError(f"unexpected thumbnail layout for {image}")
            (w, h), (left, top) = letterbox_geometry(item["image_size"], rgb.size)
            rgb = rgb.crop((left, top, left + w, top + h))
            source_w, source_h = item["image_size"]
            boxes = boxes * boxes.new_tensor([w / source_w, h / source_h] * 2)
        elif rgb.size != item["image_size"]:
            raise ValueError(f"detection geometry differs from uncropped image {image}")
        slots = {s for _, a, b in requests for s in (a, b)}
        for slot in sorted(slots):
            push(
                "wide",
                people_index[(image, slot)],
                rgb.crop(bounded_region(boxes[slot : slot + 1], rgb.size, 0.24)),
            )
        for pair, a, b in requests:
            for view, pixels in enumerate(focused_views(rgb, boxes, (a, b))):
                push("pair", pair * 3 + view, pixels)
        if (i + 1) % 100 == 0:
            print(f"regional pixels {i + 1}/{len(by_image)} images", flush=True)
    if pending:
        flush()
    return {
        "plan_sha256": sha256_file(args.plan),
        "pair_views": pair_views.view(-1, 3, 768),
        "people": people,
        "wide_views": wide_views,
        "runtime": numerical_runtime(device),
        "bf16": use_bf16,
        "pixels_sha256": pixels_sha256.hexdigest(),
        "resolution": "letterboxed-pilot-RGB"
        if args.letterboxed_root
        else "original-RGB",
        "elapsed_seconds": perf_counter() - started,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    local = sub.add_parser("plan")
    for key in (
        "pilot",
        "canonical",
        "detections",
        "image-root",
        "supervision",
        "output",
    ):
        local.add_argument(f"--{key}", type=Path, required=True)
    local.add_argument("--baseline", nargs=3, action="append", required=True)
    local.add_argument("--budget", type=int, default=36)
    local.add_argument("--train-calibration-queries", type=int, default=48)
    local.add_argument("--include-train-pairs", action="store_true")
    gpu = sub.add_parser("encode")
    for key in ("plan", "detections"):
        gpu.add_argument(f"--{key}", type=Path, required=True)
    image_source = gpu.add_mutually_exclusive_group(required=True)
    image_source.add_argument("--image-root", type=Path)
    image_source.add_argument("--stdin-images", action="store_true")
    image_source.add_argument("--letterboxed-root", type=Path)
    gpu.add_argument("--batch", type=int, default=36)
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.stage == "plan":
        make_plan(args)
    else:
        with redirect_stdout(sys.stderr):
            result = encode(args)
            print(
                f"Encoded {len(result['pair_views'])} pair regions, "
                f"{len(result['people'])} person views "
                f"in {result['elapsed_seconds']:.2f} s",
                flush=True,
            )
        torch.save(result, sys.stdout.buffer)


if __name__ == "__main__":
    main()
