"""Learn an antisymmetric front/behind read from approved TRAIN descriptions."""

import argparse
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.data import load_rcr_data, split_samples
from rcr.common.detection import DetectionCache
from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.proposed.conditions import condition
from rcr.proposed.scores import context_readout
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    re_rank,
    subsets,
)
from scripts.experiments.context_reasoner.evaluate import paired
from scripts.experiments.context_reasoner.fit import split_albums
from scripts.experiments.context_reasoner.supervision import slots_for


def facing_depth(public):
    """Return the role explicitly described as in front, if the claim is consistent."""
    parsed = condition(public)
    if parsed is None:
        return None
    front = {
        e.actor if e.kind == "front" else e.other
        for e in parsed.edges
        if e.kind in {"front", "behind"}
    }
    return next(iter(front)) if len(front) == 1 else None


def relative_depth(det, images, slots):
    """Use same-image relative perspective cues with both roles already assigned."""
    idx = det.offsets[images, None] + slots
    scale = det.image_sizes[images, 1, None].float()
    boxes = det.boxes[idx]
    heads = det.head_boxes[idx]
    size = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1)
    head_area = (heads[..., 2:] - heads[..., :2]).clamp_min(1).log().sum(-1)
    head_area = head_area.masked_fill(~det.head_valid[idx].all(1, keepdim=True), 0)
    avg_height = size[..., 1].mean(-1).clamp_min(0.10 * scale[:, 0])
    foot = boxes[..., 3].clamp_min(0).minimum(scale) / avg_height[:, None]
    height = size[..., 1].log()
    features = torch.stack((head_area, foot, height), -1)
    return (features[:, 0] - features[:, 1]).clamp(-2.0, 2.0)


def prepare(args):
    data = load_rcr_data(args.canonical)
    det = DetectionCache(args.detections)
    reviewed = {
        r["sample_id"]: set(r["positive_image_ids"]) for r in iter_jsonl(args.positives)
    }
    train = split_samples(data, "train")
    albums = album_components(train)

    @cache
    def known(image):
        return align_identities(
            det.load_geometry(det.by_id[image]),
            data.gt_head_boxes_by_image[image],
            settings={"head_iou": 0.5, "match_offset": 0.30},
        )

    observations = defaultdict(list)
    for row, component in zip(train, albums, strict=True):
        front = facing_depth(row)
        if front is None:
            continue
        for image in row["positive_image_ids"]:
            if image not in det.by_id or image not in reviewed[row["sample_id"]]:
                continue
            slots = slots_for(row, known(image))
            if slots is None:
                continue
            order = (slots[front], slots[1 - front])
            observations[(image, *sorted(slots))].append(
                (order, row["sample_id"], str(component))
            )
    rows = []
    conflicts = 0
    for (image, _, _), proofs in observations.items():
        if len({p[0] for p in proofs}) != 1:
            conflicts += 1
            continue
        order, qid, component = proofs[0]
        ids = torch.tensor([det.by_id[image]])
        value = relative_depth(det, ids, torch.tensor([order]))[0]
        rows.append(
            {
                "album_component": component,
                "sample_id": qid,
                "image": image,
                "front_first": list(order),
                "features": value,
            }
        )
    annotated = {
        "rows": rows,
        "conflicts": conflicts,
        "det_id": det.cache_id,
        "positive_review_sha256": sha256_file(args.positives),
    }
    torch.save(annotated, args.out)
    print(
        len(rows), "reviewed front/behind cases after alignment", conflicts, "conflicts"
    )


def train(args):
    prepared = torch.load(args.input, weights_only=True, map_location="cpu")
    train_set, calibration = split_albums(prepared["rows"])
    device = torch.device(args.device)
    fit_x, check_x = [
        torch.stack([row["features"] for row in rows]).to(device)
        for rows in (train_set, calibration)
    ]
    anchor = fit_x.new_tensor([0.5, 1.6, 0.0])
    residual = torch.nn.Parameter(torch.zeros_like(anchor))
    optimizer = torch.optim.AdamW([residual], lr=0.04)
    gradients = []
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for _ in range(96):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            values = fit_x @ (anchor + residual)
        loss = F.softplus(-values.float()).mean() + 0.1 * residual.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(residual.grad).all():
            raise FloatingPointError("non-finite depth gradient")
        gradients.append(residual.grad.norm().item())
        optimizer.step()
    fitted = (anchor + residual).detach()
    metrics = {
        "fit": len(fit_x),
        "calibration": len(check_x),
        "bf16": bf16,
        "hold_correct_handcrafted": int((check_x @ anchor).gt(0).sum()),
        "hold_correct_learned": int((check_x @ fitted).gt(0).sum()),
        "gradient_norm": sum(gradients) / len(gradients),
    }
    print(metrics, flush=True)
    return {
        "anchor": anchor.cpu(),
        "learned": fitted.cpu(),
        "metrics": metrics,
        "input_sha256": sha256_file(args.input),
        "det_id": prepared["det_id"],
    }


def evaluate(args):
    data = load_rcr_data(args.pilot)
    det = DetectionCache(args.detections)
    weights = torch.load(args.weights, weights_only=True, map_location="cpu")
    locked = torch.load(args.conjunction, weights_only=True, map_location="cpu")
    if det.cache_id != weights["det_id"]:
        raise ValueError("depth reader expects the same BPJDet slot layout")
    results, ranks = {}, {}
    for name, path in args.baseline:
        baseline, _, samples = load_artifact(path, data)
        source = locked["scores"][name]
        use = source["support"]
        h_values = {"A4": source["H"]["A4"], "anchor": source["H"][args.anchor_arm]}
        active = 0
        for method in ("anchor", "learned"):
            h = h_values["anchor"].clone()
            active = 0
            for i, sample in enumerate(samples):
                front = facing_depth(sample)
                ids = use[i].nonzero().flatten()
                if front is None or not len(ids):
                    continue
                active += 1
                gallery = baseline["coarse_topm"][i, ids].tolist()
                images = torch.tensor(
                    [det.by_id[baseline["gallery_ids"][j]] for j in gallery]
                )
                slots = baseline["target_slots"][i][ids].long()[:, [front, 1 - front]]
                evidence = relative_depth(det, images, slots)
                correction = (evidence @ weights[method]).tanh()
                h[i, ids] += 0.85 * torch.stack((correction, -correction), -1)
            h_values[f"depth_{method}"] = h
        results[name], ranks[name] = {}, {}
        labels = label_sets(data, baseline, samples)
        sigma = baseline["score_config"]["calibration"]["context_scale"]
        for arm, h in h_values.items():
            value = context_readout(h[..., 0], h.mean(-1), use, sigma)[0]
            ranked = baseline if arm == "A4" else re_rank(baseline, value)
            results[name][arm] = measure(data, samples, ranked, labels)
            ranks[name][arm] = ranked["rankings"]
        print(name, "depth queries", active, flush=True)
    args.out.mkdir(exist_ok=False)
    torch.save(ranks, args.out / "rankings.pt")
    write_json(
        args.out / "report.json",
        {
            "metrics": results,
            "paired": paired(results, subsets(samples), album_components(samples)),
            "fit": weights["metrics"],
            "weights_sha256": sha256_file(args.weights),
            "conjunction_sha256": sha256_file(args.conjunction),
            "support_queries": active,
            "anchor_arm": args.anchor_arm,
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    plan = sub.add_parser("plan")
    fitting = sub.add_parser("train")
    score = sub.add_parser("evaluate")
    for parser, keys in (
        (plan, ("canonical", "detections", "positives", "out")),
        (fitting, ("input",)),
        (score, ("pilot", "detections", "conjunction", "weights", "out")),
    ):
        for key in keys:
            parser.add_argument(f"--{key}", type=Path, required=True)
    fitting.add_argument("--device", default="cuda")
    score.add_argument("--baseline", nargs=2, action="append", required=True)
    score.add_argument("--anchor-arm", default="conjunction")
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.stage == "plan":
        prepare(args)
    elif args.stage == "train":
        with redirect_stdout(sys.stderr):
            scores = train(args)
        torch.save(scores, sys.stdout.buffer)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
