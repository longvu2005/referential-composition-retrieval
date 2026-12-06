"""Gather role evidence from existing SigLIP 2 crop and scene caches."""

import argparse
import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism, numerical_runtime
from rcr.proposed.cache.scene import SceneCache
from rcr.proposed.conditions import caption_prompt, condition
from rcr.proposed.nn.encoders import (
    NATIVE_TEXT_POLICY,
    SIGLIP_MODEL,
    SIGLIP_REVISION,
    NativeTextCache,
    encode_native_text,
)
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.diagnose import label_sets, load_artifact
from scripts.experiments.context_reasoner.predicates import relations, role_prompts
from scripts.experiments.context_reasoner.supervision import slots_for


def prompts(sample):
    parsed = condition(sample)
    texts = set(parsed.prompts) if parsed else set()
    return texts | role_prompts(sample) | {caption_prompt(sample["final_change"])}


def request(args):
    detector = DetectionCache(args.detections)
    canonical = load_rcr_data(args.canonical)
    text, slots, pairs = set(), set(), set()
    training = json.loads(args.supervision.read_text())
    dev_reviews = {r["sample_id"]: r for r in training["dev_examples"]}
    sha = {}

    @cache
    def oracle(image):
        return align_identities(
            detector.load_geometry(detector.by_id[image]),
            canonical.gt_head_boxes_by_image.get(image, ()),
            settings={"head_iou": 0.50, "match_offset": 0.30},
        )

    def add(image, pair, needs_scene):
        index = detector.by_id[image]
        slots.update(int(detector.offsets[index]) + p for p in pair)
        if needs_scene:
            pairs.add((index, *sorted(pair)))

    for path, final_dir in args.baseline:
        path, final_dir = Path(path), Path(final_dir)
        output, _, rows = load_artifact(path, load_rcr_data(final_dir))
        sha[str(path)] = sha256_file(path)
        if output["provenance"]["caches"]["detection_cache_id"] != detector.cache_id:
            raise ValueError("baseline uses different BPJDet slots")
        _, identity = label_sets(canonical, output, rows)
        complete = output["complete_support"] & output["confidence"].gt(0)
        for i, sample in enumerate(rows):
            if not complete[i].any():
                continue
            text.update(prompts(sample))
            review = dev_reviews.get(sample["sample_id"])
            has_relation = bool(
                relations(sample) or (review and relations(review["negative"]))
            )
            for j in complete[i].nonzero().flatten().tolist():
                gallery_index = int(output["coarse_topm"][i, j])
                image = output["gallery_ids"][gallery_index]
                add(image, output["target_slots"][i][j].tolist(), has_relation)
                if gallery_index in identity[i]:
                    gold = slots_for(sample, oracle(image))
                    if gold is not None:
                        add(image, gold, has_relation)

    for example in training["examples"]:
        for side in ("positive", "negative"):
            text.update(prompts(example[side]))
        image = example["target"]
        if image not in detector.by_id:
            continue
        gold = slots_for(canonical.samples_by_id[example["sample_id"]], oracle(image))
        if gold is not None:
            add(
                image,
                gold,
                any(relations(example[side]) for side in ("positive", "negative")),
            )
    for row in dev_reviews.values():
        for side in ("positive", "negative"):
            text.update(prompts(row[side]))
        gold = slots_for(
            canonical.samples_by_id[row["sample_id"]], oracle(row["target"])
        )
        if gold is not None:
            add(
                row["target"],
                gold,
                any(relations(row[side]) for side in ("positive", "negative")),
            )
    write_json(
        args.output,
        {
            "detection_cache_id": detector.cache_id,
            "baseline_sha256": sha,
            "supervision_sha256": sha256_file(args.supervision),
            "texts": sorted(text - {""}),
            "slots": sorted(slots),
            "pairs": sorted(pairs),
        },
    )
    print(
        "request",
        len(text - {""}),
        "prompts",
        len(slots),
        "slots",
        len(pairs),
        "unions",
    )


def apply_pool(head, tokens, valid=None):
    """Use SigLIP's frozen pooling head with an optional spatial token mask."""
    if valid is None:
        return head(tokens)
    if not valid.any(1).all():
        raise ValueError("each union needs at least one visible patch")
    probe = head.probe.expand(len(tokens), -1, -1)
    hidden = head.attention(probe, tokens, tokens, key_padding_mask=~valid)[0]
    return (hidden + head.mlp(head.layernorm(hidden)))[:, 0]


def encode_text_bank(texts, roots, device):
    cached = {}
    fingerprints = {}
    for path in roots:
        bank = NativeTextCache(path)
        fingerprints[str(path)] = sha256_file(path / "index.pt")
        for text in texts:
            if text in bank and text not in cached:
                cached[text] = bank.get([text])[0]
    missing = [text for text in texts if text not in cached]
    fresh = encode_native_text(missing, device)
    cached.update(zip(missing, fresh, strict=True))
    return {
        "policy": NATIVE_TEXT_POLICY,
        "texts": texts,
        "vectors": torch.stack([cached[text] for text in texts]),
        "reused_indexes_sha256": fingerprints,
        "prompts_encoded": len(missing),
    }


def patch_views(head, args, request, device):
    path = args.crops / "index.pt"
    index = torch.load(str(path), weights_only=True, mmap=True)
    if index["detection_cache_id"] != request["detection_cache_id"]:
        raise ValueError("body patch cache differs from the request")
    wanted = torch.tensor(request["slots"])
    parts = (list(range(16)), list(range(8)), list(range(8, 16)), [5, 6, 9, 10])
    features = torch.empty(len(wanted), len(parts), 768, dtype=torch.float16)
    seen = torch.zeros(len(wanted), dtype=torch.bool)
    for shard in index["body_patch_shards"]:
        use = (wanted >= shard["start"]) & (wanted < shard["stop"])
        if not use.any():
            continue
        file = args.crops / shard["path"]
        if sha256_file(file) != shard["sha256"]:
            raise ValueError(f"stale body patch shard {file.name}")
        patches = torch.load(str(file), weights_only=True, mmap=True)["patches"]
        selected = use.nonzero().flatten()
        for chunk in selected.split(128):
            tokens = (
                patches[wanted[chunk] - shard["start"]]
                .view(-1, 16, 768)
                .to(device)
                .float()
            )
            pooled = torch.stack(
                [apply_pool(head, tokens[:, indices]) for indices in parts], 1
            )
            features[chunk] = F.normalize(pooled, dim=-1).cpu().half()
            seen[chunk] = True
    if not seen.all() or not torch.isfinite(features).all():
        raise ValueError("missing or invalid body patch views")
    return features, sha256_file(path)


def union_views(head, args, request, device):
    cache = SceneCache(args.scene, mmap_shards=True)
    if cache.detection_cache_id != request["detection_cache_id"]:
        raise ValueError("scene ROI layout differs from the requested detection slots")
    lookup = defaultdict(list)
    for row, (image, left, right) in enumerate(request["pairs"]):
        lookup[image].append((row, left, right))
    axis = torch.arange(8) / 8
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    x, y = x.flatten(), y.flatten()
    indices, tokens, masks = [], [], []
    vectors = torch.zeros(len(request["pairs"]), 768, dtype=torch.float16)
    available = torch.zeros(len(vectors), dtype=torch.bool)

    def flush():
        context = torch.stack(tokens).to(device).float()
        valid = torch.stack(masks).to(device)
        result = apply_pool(head, context, valid)
        vectors[indices] = F.normalize(result, dim=-1).cpu().half()
        available[indices] = True
        indices.clear()
        tokens.clear()
        masks.clear()

    for image, rows in lookup.items():
        evidence = cache._load_item(image)
        for row, a, b in rows:
            boxes = evidence["boxes"][[a, b]]
            if not (boxes[:, 2:] > boxes[:, :2]).all():
                continue
            left, top = boxes[:, :2].amin(0)
            right, bottom = boxes[:, 2:].amax(0)
            keep = (
                (x < right)
                & (x + 0.125 > left)
                & (y < bottom)
                & (y + 0.125 > top)
                & evidence["scene_mask"]
            )
            if not keep.any():
                continue
            indices.append(row)
            tokens.append(evidence["scene"])
            masks.append(keep)
            if len(indices) == 64:
                flush()
    if indices:
        flush()
    if not torch.isfinite(vectors).all():
        raise ValueError("non-finite union features")
    return vectors, available, sha256_file(args.scene / "index.pt")


@torch.inference_mode()
def encode(args):
    from transformers import SiglipVisionModel

    configure_determinism()
    device = torch.device("cuda")
    manifest = json.loads(args.request.read_text())
    bank = encode_text_bank(manifest["texts"], args.reuse_native, device)
    vision = SiglipVisionModel.from_pretrained(
        SIGLIP_MODEL, revision=SIGLIP_REVISION, local_files_only=True
    )
    head = vision.vision_model.head.to(device).eval().requires_grad_(False)
    del vision
    patches, crop_sha = patch_views(head, args, manifest, device)
    unions, available, scene_sha = union_views(head, args, manifest, device)
    print(
        "encoded",
        bank["prompts_encoded"],
        "prompts",
        len(patches),
        "body patch views",
        int(available.sum()),
        "union views",
        flush=True,
    )
    return {
        "request_sha256": sha256_file(args.request),
        "text": bank,
        "body_patch": patches,
        "union": unions,
        "union_valid": available,
        "crop_sha256": crop_sha,
        "scene_sha256": scene_sha,
        "runtime": numerical_runtime(device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="function", required=True)
    pack = commands.add_parser("request")
    for flag in ("canonical", "detections", "supervision", "output"):
        pack.add_argument(f"--{flag}", required=True, type=Path)
    pack.add_argument("--baseline", nargs=2, action="append", required=True)
    gpu = commands.add_parser("encode")
    for flag in ("request", "crops", "scene"):
        gpu.add_argument(f"--{flag}", type=Path, required=True)
    gpu.add_argument("--reuse-native", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.function == "request":
        request(args)
    else:
        with redirect_stdout(sys.stderr):
            artifact = encode(args)
        torch.save(artifact, sys.stdout.buffer)


if __name__ == "__main__":
    main()
