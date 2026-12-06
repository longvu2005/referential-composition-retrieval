"""Replay verified text contrasts on VAL queries outside the previous pilot cohorts."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from audit_labels import published_provenance, read_canonical
from audit_ladder import Archive, arguments
from cohorts import load_cohort, vetted_rows
from conditions import condition
from context_inputs import condition_record
from direction_probe import pack_crops, project
from evaluate_context import verify_pair
from fit_selectors import Examples, get_logits
from inputs import load, read
from prepare_unary import album, album_components
from reasoner import LearnedReasoner, PairVisual, fixed_scores
from selector_model import SelectorScorer, joint_decode, selectors
from summarize_unary import Components

from rcr.common.data import inference_sample
from rcr.common.detection import DetectionCache
from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.proposed.matching import partial_identity_matching
from rcr.proposed.supervision import align_identities


def prepare(args):
    archive = Archive(args)
    run = args.output.parent
    lock = run / "round1/selection-lock.json"
    assert read(lock)["choice"]["recipe"]["arm"] == "learned_pure"
    root = args.root / "dataset/data/final"
    data = read_canonical(root)
    detector = DetectionCache(args.root / "cache/detections")
    opened = {
        row["sample_id"]
        for name in ("dev", "confirm", "extra")
        for row in load_cohort(archive.pilot, archive.extra, name)[1]
    }
    validation = [data.samples_by_id[k] for k in data.splits["val"]]
    catalog = [
        row for row in iter_jsonl(root / "context_pairs.jsonl") if row["split"] == "val"
    ]
    pairs = vetted_rows(data, validation, "val", catalog)
    verified, _ = published_provenance(root, data, catalog, {"val": pairs})
    components = album_components(data.samples_by_id.values())
    selected = []
    counts = Counter()
    for row in validation:
        qid = row["sample_id"]
        if qid in opened or qid not in verified:
            continue
        visible_images = {row["query_image_id"], row["target_image_id"]}
        if not visible_images <= detector.by_id.keys():
            continue
        if len(row["subjects"]) != 2 or any(
            len(s["identity_ids"]) != 1 for s in row["subjects"]
        ):
            continue
        public = inference_sample(row)
        selectors_parsed = selectors(public)
        pair = pairs[qid]
        pos, neg = condition(public), condition(pair["negative"])
        if selectors_parsed is None or pos is None or neg is None or pos == neg:
            continue
        direct = any(e.kind == "horizontal" for e in pos.edges + neg.edges)
        scope = f"{pair['kind']}/{'horizontal' if direct else 'non-horizontal'}"
        counts[scope] += 1
        selected.append((row, selectors_parsed, scope, pos, neg))
    photos = sorted(
        {
            im
            for row, *_ in selected
            for im in (row["query_image_id"], row["target_image_id"])
        }
    )
    index = {photo: i for i, photo in enumerate(photos)}
    args.output.mkdir(parents=True, exist_ok=True)
    coords, sizes, head_valid, crops = pack_crops(args, data, detector, photos)
    texts = {"": 0}
    rows, labels = [], {}
    for row, descriptions, scope, pos, neg in selected:
        ref, target = row["query_image_id"], row["target_image_id"]
        qid = row["sample_id"]
        rows.append(
            {
                "query_id": qid,
                "image": index[ref],
                "target": index[target],
                "texts": [
                    [texts.setdefault(p, len(texts)) for p in prompts]
                    for prompts, _ in descriptions
                ],
                "cues": [cue for _, cue in descriptions],
                "positive": condition_record(pos, texts),
                "negative": condition_record(neg, texts),
            }
        )
        ids = [str(s["identity_ids"][0]) for s in row["subjects"]]
        labels[qid] = {
            "scope": scope,
            "case": row["case_type"],
            "kind": pairs[qid]["kind"],
            "review": verified[qid],
            "component": components[album(ref)],
        }
        for label, image in (("reference_gt", ref), ("target_gt", target)):
            identity = align_identities(
                detector.load_geometry(detector.by_id[image]),
                data.gt_head_boxes_by_image[image],
            )
            labels[qid][label] = [
                identity.index(x) if x in identity else -1 for x in ids
            ]
    request = {
        "encoder": archive.crop["encoder"],
        "detector_cache_id": detector.cache_id,
        "positions": coords,
        "counts": sizes,
        "head_valid": head_valid,
        "images": photos,
        "texts": list(texts),
        "rows": rows,
        "crop_sha256": sha256_file(crops),
        "selection_sha256": sha256_file(lock),
    }
    save_torch(request, args.output / "direction-inputs.pt")
    write_json(
        args.output / "labels.json",
        {
            "labels": labels,
            "counts": dict(counts),
            "query_exclusion_count": len(opened),
            "export_sha256": {
                key: sha256_file(root / key)
                for key in (
                    "samples.jsonl",
                    "head_boxes.jsonl",
                    "context_pairs.jsonl",
                    "splits/val.txt",
                )
            },
            "selection_sha256": request["selection_sha256"],
            "detector_cache_id": detector.cache_id,
            "crop_sha256": request["crop_sha256"],
        },
    )
    print("Fresh text pairs", counts, "source images", len(photos), flush=True)


def measure(labels, results):
    summary, ci = {}, {}
    ids = list(labels)
    stats = Components([labels[k]["component"] for k in ids])
    scopes = sorted({item["scope"] for item in labels.values()})
    for scope in scopes:
        selected = np.asarray([labels[k]["scope"] == scope for k in ids])
        summary[scope], ci[scope] = {}, {}
        for scorer in ("learned", "hybrid", "native"):
            effects = []
            for seed, selected_rows in results.items():
                margins = [selected_rows[k]["margins"][scorer] for k in ids]
                counts = Counter()
                for i in np.flatnonzero(selected):
                    row = selected_rows[ids[i]]
                    h, unbound, _ = margins[i]
                    counts["total"] += 1
                    counts["complete"] += int(row["complete"])
                    counts["correct_complete"] += int(row["correct_complete"])
                    counts["wins"] += int(h > 1e-6)
                    counts["ties"] += int(abs(h) <= 1e-6)
                    counts["unbound_wins"] += int(unbound > 1e-6)
                    counts["unbound_ties"] += int(abs(unbound) <= 1e-6)
                summary[scope].setdefault(str(seed), {})[scorer] = dict(counts)
                bound, control, _ = np.asarray(margins).T
                wins = (bound > 1e-6).astype(float) - (control > 1e-6)
                ties = (np.abs(bound) <= 1e-6).astype(float) - (np.abs(control) <= 1e-6)
                effects.append(wins + 0.5 * ties)
            ci[scope][scorer] = stats.estimate(effects, masks=[selected])
    return summary, ci


@torch.no_grad()
def evaluate(args):
    archive = Archive(args)
    start = args.output.parent
    inputs = args.output / "direction-inputs.pt"
    req, bank = load(inputs), load(args.output / "direction-features.pt")
    labels = read(args.output / "labels.json")["labels"]
    assert req["selection_sha256"] == sha256_file(start / "round1/selection-lock.json")
    assert bank["input_sha256"] == sha256_file(inputs)
    scene_path = args.output / "canonical-scene-index.pt"
    scene = load(scene_path)
    assert scene["image_encoder"] == req["encoder"]
    index = {im: i for i, im in enumerate(scene["image_ids"])}
    image = F.normalize(
        scene["global_features"][[index[im] for im in req["images"]]].half().float()
    )
    vision = F.normalize(bank["visual"].float(), dim=-1)
    text = bank["text"].clone()
    text[0].zero_()
    fit = load(start / "selectors.pt")
    reasoner_weights = load(start / "reasoner-models.pt")
    probes = Examples(req["rows"], req["positions"], text, vision, torch.device("cpu"))
    predictions = {}
    for seed in (0, 21):
        checkpoint = fit["arms"][f"residual/{seed}"]
        model = SelectorScorer(True).eval()
        model.load_state_dict(checkpoint["weights"])
        logits, _ = get_logits(model, probes, torch.arange(len(req["rows"])))
        null = logits.new_tensor(checkpoint["settings"]["calibration"]["null"])
        chosen, _, tied = joint_decode(logits, null, probes.valid, probes.active)
        recipe = archive.d["settings"][str(seed)]["D"]
        raw = load(archive.projection)[f"{seed}/{recipe['round']}"]["weights"]
        identity = project(vision, raw, req["head_valid"])
        learned = LearnedReasoner().eval()
        learned.load_state_dict(reasoner_weights["models"][f"learned_pure/{seed}"])
        scorers = {
            "learned": learned,
            "hybrid": lambda features: fixed_scores(features, "hybrid"),
            "native": lambda features: fixed_scores(features, "native"),
        }
        results = {}
        for i, row in enumerate(req["rows"]):
            qid = row["query_id"]
            ref, target = (req["positions"][row[key]] for key in ("image", "target"))
            choice = chosen[i]
            observed, matched = None, None
            if choice.ge(0).all() and not tied[i]:
                people = identity[ref["start"] + choice]
                candidates = identity[target["start"] : target["stop"]]
                assignment = partial_identity_matching(
                    people[None],
                    candidates[None],
                    torch.eye(2)[None],
                    torch.ones(1, 2, dtype=torch.bool),
                    identity_threshold=recipe["threshold"],
                    body_head=True,
                ).indices_cpu[0]
                if assignment.ge(0).all():
                    appearance = vision[target["start"] + assignment]
                    observed = PairVisual(
                        appearance[:, 0][None],
                        appearance[:, 1][None],
                        image[row["target"]][None],
                        target["coords"][assignment][None],
                        target["ranks"][assignment][None],
                    )
                    matched = assignment.tolist()
            label = labels[qid]
            record = {
                "margins": verify_pair(
                    label,
                    row["positive"],
                    row["negative"],
                    observed,
                    text,
                    scorers,
                    observed is not None,
                ),
                "complete": observed is not None,
                "correct_complete": choice.tolist() == label["reference_gt"]
                and matched == label["target_gt"],
                "reference_slots": choice.tolist(),
                "target_slots": matched,
            }
            results[qid] = record
        predictions[seed] = results
    summary, paired = measure(labels, predictions)
    write_json(
        args.output / "fresh-results.json",
        {
            "summary": summary,
            "paired": paired,
            "per_query": predictions,
            "input_sha256": sha256_file(inputs),
            "scene_sha256": sha256_file(scene_path),
            "selection_sha256": req["selection_sha256"],
        },
    )
    print(
        "Fresh probe",
        {
            key: {s: x["learned"] for s, x in values.items()}
            for key, values in summary.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("stage", choices=["prepare", "evaluate"])
    cli.add_argument(
        "--image-root",
        type=Path,
        default=Path("/Volumes/T9/Amazing/Datasets/PIPA/images"),
    )
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    (prepare if args.stage == "prepare" else evaluate)(args)
