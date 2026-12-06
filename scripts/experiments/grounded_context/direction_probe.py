"""A locked left/right 2-by-2 probe on VAL queries absent from prior pilot cohorts."""

import argparse
import hashlib
import io
import sys
import tarfile
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F
from audit_labels import read_canonical
from audit_ladder import Archive, arguments
from cohorts import load_cohort
from conditions import condition
from diagnose import native_text
from fit_selectors import Examples, get_logits
from inputs import load, read
from PIL import Image
from reasoner import LearnedReasoner, PairVisual, features, fixed_scores
from selector_model import SelectorScorer, joint_decode, relative_positions, selectors

from rcr.common.data import inference_sample
from rcr.common.detection import DetectionCache
from rcr.common.geometry import letterbox_geometry
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.proposed.matching import partial_identity_matching
from rcr.proposed.supervision import align_identities

MIN_X = 0.06


def alternatives(data, detector, seen):
    same_id = defaultdict(set)
    for image, boxes in data.gt_head_boxes_by_image.items():
        if (
            data.images_by_id[image]["path"].startswith("val/")
            and image in detector.by_id
        ):
            for b in boxes:
                same_id[str(b["identity_id"])].add(image)

    @cache
    def head_x(image, identity):
        heads = [
            b
            for b in data.gt_head_boxes_by_image[image]
            if str(b["identity_id"]) == identity
        ]
        width = int(detector.image_sizes[detector.by_id[image], 0])
        if len(heads) == 1:
            return (heads[0]["x"] + 0.5 * heads[0]["width"]) / width
        return None

    def separation(image, owners):
        positions = [head_x(image, identity) for identity in owners]
        return positions[0] - positions[1] if None not in positions else 0.0

    for qid in data.splits["val"]:
        if qid in seen:
            continue
        row = data.samples_by_id[qid]
        if any(len(s["identity_ids"]) != 1 for s in row["subjects"]):
            continue
        public = inference_sample(row)
        parsed = condition(public)
        directions = (
            [e for e in parsed.edges if e.kind == "horizontal"] if parsed else []
        )
        descriptions = selectors(public)
        if len(directions) != 1 or descriptions is None:
            continue
        direction = directions[0]
        roles = [str(s["identity_ids"][0]) for s in row["subjects"]]
        owners = [roles[direction.actor], roles[direction.other]]
        reference, target = row["query_image_id"], row["target_image_id"]
        if not {reference, target} <= detector.by_id.keys():
            continue
        dx = separation(target, owners)
        if dx * direction.sign < MIN_X:
            continue
        candidates = same_id[owners[0]] & same_id[owners[1]] - {reference, target}
        opposite = [
            image
            for image in candidates
            if separation(image, owners) * direction.sign <= -MIN_X
        ]
        if not opposite:
            continue
        target_album = target.split("_")[0]
        other = min(opposite, key=lambda im: (im.split("_")[0] != target_album, im))
        yield row, descriptions, direction, other, (dx, separation(other, owners))


def pack_crops(args, data, detector, photos):
    places, sizes = {}, []
    all_head_valid = []
    crop_archive = args.output / "direction-crops.tar"
    with tarfile.open(crop_archive, "w", format=tarfile.USTAR_FORMAT) as bundle:
        person = 0
        for i, image in enumerate(photos):
            item = detector.load_geometry(detector.by_id[image])
            wh = torch.tensor(item["image_size"]).repeat(2)
            geometry, ranks = relative_positions(
                item["boxes_pixel"] / wh,
                item["head_boxes_pixel"] / wh,
                item["head_valid"],
            )
            n = len(geometry)
            places[i] = {
                "start": person,
                "stop": person + n,
                "coords": geometry,
                "ranks": ranks,
            }
            sizes.append(n)
            all_head_valid.extend(item["head_valid"].tolist())
            image_path = args.image_root / data.images_by_id[image]["path"]
            with Image.open(image_path) as raw:
                rgb = raw.convert("RGB")
            if rgb.size != item["image_size"]:
                raise ValueError(
                    f"BPJDet and original image dimensions differ for {image}"
                )
            for name, boxes, keep in (
                ("body", item["boxes_pixel"], torch.ones(n, dtype=torch.bool)),
                ("head", item["head_boxes_pixel"], item["head_valid"]),
            ):
                for j in keep.nonzero().flatten().tolist():
                    crop = rgb.crop(tuple(boxes[j].tolist()))
                    if max(crop.size) > 256:
                        size, _ = letterbox_geometry(crop.size, (256, 256))
                        crop = crop.resize(size, Image.Resampling.BICUBIC)
                    buffer = io.BytesIO()
                    crop.save(
                        buffer, "WEBP", lossless=True, quality=50, method=2, exact=True
                    )
                    raw = buffer.getvalue()
                    spec = tarfile.TarInfo(f"{person + j}-{name}.webp")
                    spec.size = len(raw)
                    bundle.addfile(spec, io.BytesIO(raw))
            person += n
    return places, sizes, torch.tensor(all_head_valid, dtype=torch.bool), crop_archive


def prepare(args):
    archive = Archive(args)
    root = args.root / "dataset/data/final"
    data = read_canonical(root)
    detector_path = args.root / "cache/detections"
    detector = DetectionCache(detector_path)
    seen = {
        row["sample_id"]
        for name in ("dev", "confirm", "extra")
        for row in load_cohort(archive.pilot, archive.extra, name)[1]
    }
    contrast = list(alternatives(data, detector, seen))
    photos = sorted(
        {
            im
            for row, _, _, other, _ in contrast
            for im in (row["query_image_id"], row["target_image_id"], other)
        }
    )
    image_ids = {image: i for i, image in enumerate(photos)}
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output.parent / "round1/selection-lock.json"
    lock = read(lock_path)
    assert lock["choice"]["recipe"]["arm"] == "learned_pure"
    prompt = {"": 0}
    rows, labels = [], {}
    places, sizes, all_head_valid, crop_archive = pack_crops(
        args, data, detector, photos
    )
    for row, descriptions, edge, other, horizontal in contrast:
        ref, target = row["query_image_id"], row["target_image_id"]
        qid = row["sample_id"]
        rows.append(
            {
                "query_id": qid,
                "image": image_ids[ref],
                "texts": [
                    [prompt.setdefault(p, len(prompt)) for p in ps]
                    for ps, _ in descriptions
                ],
                "cues": [cue for _, cue in descriptions],
                "targets": [image_ids[im] for im in sorted((target, other))],
                "edge": {
                    "actor": edge.actor,
                    "other": edge.other,
                    "sign": edge.sign,
                    "kind": "horizontal",
                },
            }
        )
        owners = [str(s["identity_ids"][0]) for s in row["subjects"]]
        support = {}
        for im in (ref, target, other):
            known = align_identities(
                detector.load_geometry(detector.by_id[im]),
                data.gt_head_boxes_by_image[im],
            )
            support[im] = [
                known.index(person) if person in known else -1 for person in owners
            ]
        labels[qid] = {
            "reference": ref,
            "positive": target,
            "negative": other,
            "support": support,
            "head_delta_xy_normalized": horizontal,
        }
    payload = {
        "encoder": archive.crop["encoder"],
        "detector_cache_id": detector.cache_id,
        "positions": places,
        "counts": sizes,
        "rows": rows,
        "texts": list(prompt),
        "images": photos,
        "head_valid": all_head_valid,
        "crop_sha256": sha256_file(crop_archive),
        "selection_sha256": sha256_file(lock_path),
    }
    save_torch(payload, args.output / "direction-inputs.pt")
    write_json(
        args.output / "direction-labels.json",
        {
            "groups": labels,
            "minimum_normalized_separation": MIN_X,
            "queries_excluded_from_prior_pilots": len(seen),
            "canonical_export_sha256": sha256_file(root / "samples.jsonl"),
            "gt_heads_sha256": sha256_file(root / "head_boxes.jsonl"),
            "detection_index_sha256": sha256_file(detector_path / "index.pt"),
            "lock_sha256": sha256_file(lock_path),
            "crop_bundle_sha256": payload["crop_sha256"],
        },
    )
    print(
        "Direction groups",
        len(rows),
        "images",
        len(photos),
        "people",
        sum(sizes),
        flush=True,
    )


@torch.inference_mode()
def encode(args):
    from transformers import AutoImageProcessor, SiglipVisionModel

    from rcr.proposed.cache.scene import _LetterboxProcessor
    from rcr.proposed.nn.encoders import ImageEncoder

    payload = load(args.output / "direction-inputs.pt")
    path = args.output / "direction-crops.tar"
    if args.crop_stdin:
        packed_crops = sys.stdin.buffer.read()
        assert payload["crop_sha256"] == hashlib.sha256(packed_crops).hexdigest()
        archive = tarfile.open(fileobj=io.BytesIO(packed_crops))
    else:
        assert payload["crop_sha256"] == sha256_file(path)
        archive = tarfile.open(path)
    source = payload["encoder"]
    args_model = (source["model"],)
    processor = _LetterboxProcessor(
        AutoImageProcessor.from_pretrained(
            *args_model,
            revision=source["revision"],
            use_fast=False,
            local_files_only=True,
        ),
        source["scene_size"],
    )
    model = (
        ImageEncoder(
            SiglipVisionModel.from_pretrained(
                *args_model, revision=source["revision"], local_files_only=True
            )
        )
        .cuda()
        .eval()
    )
    people = sum(payload["counts"])
    visual = torch.zeros(people, 2, 768, dtype=torch.float16)
    written = torch.zeros(people, 2, dtype=torch.bool)
    with archive as bundle:
        entries = bundle.getmembers()
        for start in range(0, len(entries), 32):
            photos, people_indices, views = [], [], []
            for entry in entries[start : start + 32]:
                index, view = Path(entry.name).stem.split("-")
                with Image.open(bundle.extractfile(entry)) as photo:
                    photos.append(photo.convert("RGB"))
                people_indices.append(int(index))
                views.append(int(view == "head"))
            pixels = processor(photos, return_tensors="pt")["pixel_values"].cuda()
            _, pooled, _ = model(pixels)
            visual[people_indices, views] = pooled.cpu().half()
            written[people_indices, views] = True
    assert written[:, 0].all() and torch.equal(written[:, 1], payload["head_valid"])
    del model
    texts, _ = native_text(payload["texts"])
    save_torch(
        {
            "visual": visual,
            "text": texts,
            "input_sha256": sha256_file(args.output / "direction-inputs.pt"),
            "gpu": torch.cuda.get_device_name(),
        },
        args.output / "direction-features.pt",
    )
    print(
        "Encoded", len(entries), "crops and", len(texts), "selector prompts", flush=True
    )


def project(visual, weights, head_valid):
    views = [
        F.normalize(F.linear(visual[:, i], w), dim=-1) for i, w in enumerate(weights)
    ]
    return torch.cat((*views, head_valid[:, None].float()), -1)


@torch.no_grad()
def evaluate(args):
    archive = Archive(args)
    trial = args.output.parent
    inputs_path = args.output / "direction-inputs.pt"
    req, bank = load(inputs_path), load(args.output / "direction-features.pt")
    labels = read(args.output / "direction-labels.json")["groups"]
    lock_path = trial / "round1/selection-lock.json"
    assert req["selection_sha256"] == sha256_file(lock_path)
    assert bank["input_sha256"] == sha256_file(inputs_path)
    weights = load(trial / "selectors.pt")
    frozen = load(trial / "reasoner-models.pt")
    assert frozen["provenance"]["crop_index_sha256"] == archive.d["crop_index_sha256"]
    visual = F.normalize(bank["visual"].float(), dim=-1)
    data = Examples(
        req["rows"], req["positions"], bank["text"], visual, torch.device("cpu")
    )
    pred_results, summary = {}, {}
    for seed in (0, 21):
        state = weights["arms"][f"residual/{seed}"]
        model = SelectorScorer(residual=True).eval()
        model.load_state_dict(state["weights"])
        ground = LearnedReasoner().eval()
        ground.load_state_dict(frozen["models"][f"learned_pure/{seed}"])
        scores, _ = get_logits(model, data, torch.arange(len(req["rows"])))
        null = scores.new_tensor(state["settings"]["calibration"]["null"])
        choices = joint_decode(scores, null, data.valid, data.active)[0]
        version = archive.d["settings"][str(seed)]["D"]
        crop_weights = load(archive.projection)[f"{seed}/{version['round']}"]["weights"]
        ids = project(visual, crop_weights, req["head_valid"])
        output, counts = {}, Counter()
        for i, row in enumerate(req["rows"]):
            qid = row["query_id"]
            picked = choices[i].tolist()
            truth = labels[qid]
            matches = {}
            counts["groups"] += 1
            counts["reference_exact"] += int(
                min(picked) >= 0 and picked == truth["support"][truth["reference"]]
            )
            if min(picked) >= 0:
                source = req["positions"][row["image"]]
                ref = ids[source["start"] + choices[i]]
                for target_id in row["targets"]:
                    place = req["positions"][target_id]
                    target = ids[place["start"] : place["stop"]]
                    output_match = partial_identity_matching(
                        ref[None],
                        target[None],
                        torch.eye(2)[None],
                        torch.ones(1, 2, dtype=torch.bool),
                        identity_threshold=version["threshold"],
                        body_head=True,
                    )
                    matches[req["images"][target_id]] = output_match.indices_cpu[
                        0
                    ].tolist()
            supported = all(
                im in matches and min(matches[im]) >= 0
                for im in (truth["positive"], truth["negative"])
            )
            record = {
                "reference_slots": picked,
                "matched": matches,
                "supported": supported,
            }
            if supported:
                matrix = []
                counts["complete"] += 1
                counts["correct_complete"] += int(
                    picked == truth["support"][truth["reference"]]
                    and all(matches[im] == truth["support"][im] for im in matches)
                )
                for im in (truth["positive"], truth["negative"]):
                    index = req["images"].index(im)
                    loc = req["positions"][index]
                    slots = torch.tensor(matches[im])
                    observed = visual[loc["start"] + slots]
                    view = PairVisual(
                        observed[:, 0][None],
                        observed[:, 1][None],
                        torch.zeros(1, 768),
                        loc["coords"][slots][None],
                        loc["ranks"][slots][None],
                    )
                    a = {
                        "text": [0, 0],
                        "spatial": [[0, 0], [0, 0]],
                        "edges": [row["edge"]],
                    }
                    b = {**a, "edges": [{**row["edge"], "sign": -row["edge"]["sign"]}]}
                    blanks = torch.zeros(1, 768)
                    pair = [features(blanks, claim, view) for claim in (a, b)]
                    matrix.append([float(ground(value)) for value in pair])
                    flipped = [
                        features(blanks, claim, view.flipped()) for claim in (a, b)
                    ]
                    for left, right in zip(pair, flipped, strict=True):
                        assert abs(float((ground(left) + ground(right)) * 0.5)) < 1e-6
                        assert fixed_scores(left, "spatial").abs().item() <= 1
                h11, h21 = matrix[0]
                h12, h22 = matrix[1]
                counts["interaction_correct"] += int(h11 + h22 - h12 - h21 > 1e-6)
                counts["group_correct"] += int(
                    min(h11 - h12, h22 - h21, h11 - h21, h22 - h12) > 1e-6
                )
                record["H_by_image_and_claim"] = matrix
            output[qid] = record
        pred_results[seed], summary[seed] = output, dict(counts)
    write_json(
        args.output / "direction-results.json",
        {
            "summary": summary,
            "per_query": pred_results,
            "d_lock_sha256": archive.hashes["D_lock"],
            "input_sha256": sha256_file(inputs_path),
            "selector_sha256": sha256_file(trial / "selectors.pt"),
            "reasoner_sha256": sha256_file(trial / "reasoner-models.pt"),
            "desc": (
                "GT head geometry labels both cells per image. "
                "Predictions use BPJDet and SigLIP 2."
            ),
        },
    )
    print("Direction results", summary, flush=True)


if __name__ == "__main__":
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("stage", choices=["prepare", "encode", "evaluate"])
    cli.add_argument("--crop-stdin", action="store_true")
    cli.add_argument(
        "--image-root",
        type=Path,
        default=Path("/Volumes/T9/Amazing/Datasets/PIPA/images"),
    )
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    {"prepare": prepare, "encode": encode, "evaluate": evaluate}[args.stage](args)
