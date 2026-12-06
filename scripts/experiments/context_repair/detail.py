"""Hold the assigned pair constant while comparing original and thumbnail crops."""

import argparse
import hashlib
import io
import json
import sys
import tarfile
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from PIL import Image

from rcr.common.data import inference_sample, load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.geometry import letterbox_geometry
from rcr.common.io import sha256_file
from rcr.common.runtime import configure_determinism, numerical_runtime
from rcr.proposed.cache.scene import _LetterboxProcessor
from rcr.proposed.nn.encoders import SIGLIP_MODEL, SIGLIP_REVISION, ImageEncoder
from scripts.experiments.context_reasoner.diagnose import load_artifact
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_repair.regions import (
    bounded_region,
    eligible_columns,
    pair_key,
)
from scripts.experiments.context_repair.witnesses import witnesses

VIEWS = ("union", "interaction")
JPEG_QUALITY = 85


def focused_region(boxes):
    """Frame the interaction corridor between the upper bodies of both people."""
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    sizes = boxes[:, 2:] - boxes[:, :2]
    torso = centers[:, 1] - 0.13 * sizes[:, 1]
    half = sizes.mean(0) * boxes.new_tensor([0.25, 0.28])
    lo = torch.stack((centers[:, 0].amin(), torso.amin())) - half
    hi = torch.stack((centers[:, 0].amax(), torso.amax())) + half
    return torch.cat((lo, hi))[None]


def frames(image, boxes):
    for region, padding in ((boxes, 0.12), (focused_region(boxes), 0.04)):
        pixels = image.crop(bounded_region(region, image.size, padding))
        pixels.thumbnail((256, 256), resample=Image.Resampling.BICUBIC)
        buffer = io.BytesIO()
        pixels.save(buffer, "JPEG", quality=JPEG_QUALITY, optimize=True)
        yield buffer.getvalue()


def write_member(archive, name, content):
    member = tarfile.TarInfo(name)
    member.size = len(content)
    archive.addfile(member, io.BytesIO(content))


def render(args):
    data = load_rcr_data(args.pilot)
    det = DetectionCache(args.detections)
    source = json.loads(args.plan.read_text())
    if source["detect_id"] != det.cache_id:
        raise ValueError("pixel and detection plans disagree")
    pairs = set()
    cohorts = {}
    for name, file in args.baseline:
        output, _, samples = load_artifact(file, data)
        chosen = source["baseline_runs"][name]
        if sha256_file(file) != chosen["baseline_sha256"]:
            raise ValueError("detail crop ranking and baseline differ")
        rows = []
        for row in chosen["rows"]:
            i = row["i"]
            public = inference_sample(samples[i])
            if not (witnesses(public) or relations(public)):
                continue
            cols = eligible_columns(output, i, args.budget).tolist()
            entries = {str(j): row["columns"][str(j)] for j in cols}
            pairs.update(pair_key(*value) for value in entries.values())
            rows.append({**row, "columns": entries})
        cohorts[name] = {"baseline_sha256": chosen["baseline_sha256"], "rows": rows}
    pairs = sorted(pairs)
    plan = {
        "pairs": pairs,
        "views": VIEWS,
        "budget": args.budget,
        "det_id": det.cache_id,
        "images": {i: source["images"][i] for i, _, _ in pairs},
        "baseline_runs": cohorts,
        "source_plan_sha256": sha256_file(args.plan),
        "jpeg_quality": JPEG_QUALITY,
    }
    args.output.mkdir(exist_ok=False)
    (args.output / "plan.json").write_text(json.dumps(plan, sort_keys=True) + "\n")
    with tarfile.open(args.output / "original-views.tar", "w") as archive:
        for j, (image, a, b) in enumerate(pairs):
            row = plan["images"][image]
            path = args.images / row["path"]
            if sha256_file(path) != row["sha256"]:
                raise ValueError(f"original image fingerprint changed for {image}")
            item = det.load_geometry(det.by_id[image])
            with Image.open(path) as opened:
                rgb = opened.convert("RGB")
            for k, frame in enumerate(frames(rgb, item["boxes_pixel"][[a, b]])):
                write_member(archive, f"{j}-{k}.jpg", frame)
    print(len(pairs), "distinct pairs for original/thumbnail evidence comparison")


def thumbnail_frames(plan, path, det):
    for j, (image, a, b) in enumerate(plan["pairs"]):
        item = det.load_geometry(det.by_id[image])
        size = item["image_size"]
        with Image.open(path / plan["images"][image]["path"]) as opened:
            if opened.size != (256, 256):
                raise ValueError("expected a letterboxed image")
            (w, h), (left, top) = letterbox_geometry(size, opened.size)
            rgb = opened.crop((left, top, left + w, top + h)).convert("RGB")
        boxes = item["boxes_pixel"][[a, b]]
        boxes = boxes * boxes.new_tensor([w / size[0], h / size[1]] * 2)
        for k, frame in enumerate(frames(rgb, boxes)):
            yield f"{j}-{k}.jpg", frame


def original_frames():
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
        for member in archive:
            if not member.isfile():
                raise ValueError("unexpected entry in the frame stream")
            yield member.name, archive.extractfile(member).read()


@torch.inference_mode()
def encode(args):
    from transformers import AutoImageProcessor, SiglipVisionModel

    started = perf_counter()
    configure_determinism()
    device = torch.device("cuda")
    bf16 = torch.cuda.is_bf16_supported()
    plan = json.loads(args.plan.read_text())
    det = DetectionCache(args.detections)
    if plan["det_id"] != det.cache_id or plan["views"] != list(VIEWS):
        raise ValueError("the frame plan does not match the model inputs")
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
                SIGLIP_MODEL,
                revision=SIGLIP_REVISION,
                local_files_only=True,
            )
        )
        .to(device)
        .eval()
    )
    shape = (len(plan["pairs"]), len(VIEWS), 768)
    result, buffers = {}, {}

    def flush(images, indices, vectors):
        if not images:
            return
        pixels = processor(images, return_tensors="pt")["pixel_values"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            _, pooled, _ = model(pixels)
        encoded = F.normalize(pooled.float(), dim=-1).cpu().half()
        if not torch.isfinite(encoded).all():
            raise ValueError("non-finite encoded frame")
        i, j = zip(*indices, strict=True)
        vectors[list(i), list(j)] = encoded
        images.clear()
        indices.clear()

    for source, entries in (
        ("original", original_frames()),
        ("thumbnail", thumbnail_frames(plan, args.thumbnails, det)),
    ):
        indexed = set()
        vectors = torch.zeros(shape, dtype=torch.float16)
        images, indices = [], []
        digest = hashlib.sha256()

        for name, binary in entries:
            i, j = map(int, name.removesuffix(".jpg").split("-"))
            key = (i, j)
            if key in indexed or not (0 <= i < shape[0] and 0 <= j < shape[1]):
                raise ValueError("the frame stream disagrees with its index")
            indexed.add(key)
            digest.update(name.encode() + hashlib.sha256(binary).digest())
            with Image.open(io.BytesIO(binary)) as opened:
                images.append(opened.convert("RGB"))
            indices.append(key)
            if len(images) == args.batch:
                flush(images, indices, vectors)
        flush(images, indices, vectors)
        if len(indexed) != shape[0] * shape[1]:
            raise ValueError("missing frames")
        result[source] = vectors
        buffers[source] = digest.hexdigest()
    return {
        "plan_sha256": sha256_file(args.plan),
        "vectors": result,
        "frame_sha256": buffers,
        "runtime": numerical_runtime(device),
        "bf16": bf16,
        "elapsed_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    render_cli = stages.add_parser("render")
    for key in ("plan", "pilot", "detections", "images", "output"):
        render_cli.add_argument(f"--{key}", type=Path, required=True)
    render_cli.add_argument("--baseline", action="append", nargs=2, required=True)
    render_cli.add_argument("--budget", type=int, default=8)
    encode_cli = stages.add_parser("encode")
    for key in ("plan", "detections", "thumbnails"):
        encode_cli.add_argument(f"--{key}", type=Path, required=True)
    encode_cli.add_argument("--batch", type=int, default=36)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage == "render":
        render(args)
    else:
        with redirect_stdout(sys.stderr):
            artifact = encode(args)
        torch.save(artifact, sys.stdout.buffer)


if __name__ == "__main__":
    main()
