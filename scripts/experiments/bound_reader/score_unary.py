"""GPU replay of archived readers and scoring of frozen native controls."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from diagnose import masked_view, native_text, score_inputs, swap_visual
from inputs import Paths, check_crop, load, read
from models import ContextOnly, Evidence
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism, numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.proposed.nn.encoders import QueryTextCache, SIGLIP_MODEL, SIGLIP_REVISION
from rcr.proposed.nn.pointers import condition_pointers
from train_eval import DEVICE, PROTOCOL

from unary import extract, joint_rename, native_controls, single_slots

NAMES = ("train", "dev", "confirm", "extra")
SEEDS = (0, 21)
ARMS = ("N1", "N2", "N3", "N4")


def proposal(paths, output):
    cohorts = read(output / "p0-inputs.json")
    provenance = read(output / "p0-provenance.json")
    frozen = {}
    for name in NAMES:
        for seed in SEEDS:
            path = paths.output / f"D-{seed}-{name}/frozen_candidates.pt"
            assert sha256_file(path) == provenance["cohorts"][name]["frozen"][str(seed)]["frozen_sha256"]
            frozen[name, seed] = load(path)
    return cohorts, frozen


def locate(fixed, qid, target, image):
    row = fixed["rows"][qid]
    i, = (row["targets"] == image).nonzero(as_tuple=False).flatten().tolist()
    assert fixed["gallery_ids"][row["local_indices"][i]] == target
    return row, row["assignment"][i:i + 1], float(row["coverage"][i])


def ordinal(query):
    return tuple(int(s["subject_id"]) for s in query["subjects"]), tuple(
        slot for slot, _, _ in condition_pointers(query)[1]
    )


def order_control(cohorts):
    tally = [Counter(), Counter()]
    for spec in cohorts["train"]["rows"].values():
        if spec["paired"] is not None:
            for table, query in zip(tally, (spec["positive"], spec["paired"]["negative"]), strict=True):
                table[ordinal(query)] += 1
    return tally


def order_margin(tally, positive, negative):
    def score(query):
        key = ordinal(query)
        return np.log((tally[0][key] + 1) / (tally[1][key] + 1))

    return float(score(positive) - score(negative))


def permuted_detection_evidence(cache, image, assignment):
    """Physically permute the full stored view, then remap and gather detection indices."""
    full = cache.gather("crop4", image)
    positions = torch.arange(int(cache.counts[image[0]])).flip(0)
    if not len(positions):
        return cache.gather("crop4", image, assignment)
    reordered = swap_visual(full, positions, True)
    inverse = positions.argsort()
    idx = inverse[assignment[0].long().clamp_min(0)]
    valid = assignment >= 0
    return replace(
        reordered,
        roi=reordered.roi[:, idx].masked_fill(~valid[..., None, None], 0),
        roi_mask=reordered.roi_mask[:, idx] & valid[..., None],
        boxes=reordered.boxes[:, idx].masked_fill(~valid[..., None], 0),
        heads=reordered.heads[:, idx].masked_fill(~valid[..., None], 0),
        head_valid=reordered.head_valid[:, idx] & valid,
        original_boxes=reordered.original_boxes[:, idx].masked_fill(~valid[..., None], 0),
    )


def null_view(view):
    zero = masked_view(view, person=False, scene=False, geometry=False)
    return replace(zero, scene=torch.zeros_like(zero.scene), roi_mask=torch.zeros_like(zero.roi_mask))


def old_pair(model, cache, text, queries, fixed, qid, spec):
    pair = spec["paired"]
    image = torch.tensor([cache.by_id[pair["target"]]])
    row, assignment, coverage = locate(fixed, qid, pair["target"], image[0])
    membership = row["membership"]
    ref = cache.gather("crop4", torch.tensor([row["query_index"]]))
    target = cache.gather("crop4", image, assignment)
    perm = torch.arange(ref.roi.shape[1]).flip(0)

    def forward(q, members=membership, reference=ref, visual=target, assigned=assignment):
        return float(score_inputs(model, text, q, reference, visual, members, assigned)[0])

    null_ref, null_target = null_view(ref), null_view(target)
    renamed = [joint_rename(q) for q in queries]
    original = [forward(q) for q in queries]
    renamed_scores = [forward(q, membership[p]) for q, p in renamed]
    shuffled = permuted_detection_evidence(cache, image, assignment)
    permuted = [forward(q, membership[:, perm], swap_visual(ref, perm, True),
                        swap_visual(shuffled, perm, True), assignment[:, perm]) for q in queries]
    null_before = [forward(q, reference=null_ref, visual=null_target) for q in queries]
    null_after = [forward(q, membership[p], null_ref, null_target) for q, p in renamed]
    return {"coverage": coverage, "original": original, "rename": renamed_scores,
            "permuted_detections": permuted, "visual_null_original": null_before,
            "visual_null_rename": null_after}


def run_archive(paths, output, cache, cohorts, frozen):
    root = paths.output
    state_lock = read(root / "selection-lock.json")
    tally = order_control(cohorts)
    rows = {}
    clocks = {}
    for seed in SEEDS:
        for arm in ("E2", "E4"):
            start = perf_counter()
            identifier = f"D-{arm}-{seed}"
            folder = root / identifier
            state = folder / "checkpoint.pt"
            assert sha256_file(state) == state_lock["checkpoints"][identifier]["sha256"]
            weights = load(state)
            architecture = PROTOCOL["arms"][arm][1]
            model = ContextOnly(architecture, root / "code/legacy-cls", **PROTOCOL["model"]).eval().to(DEVICE)
            model.load_state_dict(weights["model"])
            model.requires_grad_(False)
            selection = state_lock["checkpoints"][identifier]
            for name, cohort in cohorts.items():
                text = QueryTextCache(root / f"text-{name}", pointer_binding=True)
                result = []
                for qid, spec in cohort["rows"].items():
                    if spec["paired"] is None:
                        continue
                    pair = spec["paired"]
                    queries = (spec["positive"], pair["negative"])
                    item = old_pair(model, cache, text, queries, frozen[name, seed], qid, spec)
                    item.update({"sample_id": qid, "component": spec["component"], "kind": pair["kind"],
                                 "category": spec["category"], "primary": spec["primary"],
                                 "order_original": order_margin(tally, *queries),
                                 "order_renamed": order_margin(tally, *(joint_rename(q)[0] for q in queries)),
                                 "original_order": [list(ordinal(q)[1]) for q in queries],
                                 "renamed_order": [list(ordinal(joint_rename(q)[0])[1]) for q in queries]})
                    result.append(item)
                rows[f"{name}/{identifier}"] = result
                print("Archive replay", name, identifier, len(result), flush=True)
            clocks[identifier] = {"seconds": perf_counter() - start,
                                  "parameters": sum(p.numel() for p in model.parameters()),
                                  "checkpoint": selection}
    return {"rows": rows, "timing": clocks}


class Native:
    def __init__(self, paths, output, cache, cohorts):
        self.cache = cache
        crop = cache.crop_index
        scene = load(paths.scene / "index.pt")
        assert scene["image_ids"] == crop["image_ids"]
        assert crop["body"].ndim == 2 and crop["body"].shape[-1] == 768
        assert scene["global_features"].shape == (len(crop["image_ids"]), 768)
        self.body = F.normalize(crop["body"].float(), dim=-1).to(DEVICE)
        self.global_images = F.normalize(scene["global_features"].float(), dim=-1).to(DEVICE)
        self.offsets = cache.offsets.to(DEVICE)
        prompts = set()
        for cohort in cohorts.values():
            for spec in cohort["rows"].values():
                for query in [spec["positive"]] + ([spec["paired"]["negative"]] if spec["paired"] else []):
                    parsed, _ = extract(query)
                    if parsed is not None:
                        prompts.update((*parsed.captions, parsed.full))
                    if spec["paired"]:
                        prompts.add(query["final_change"].casefold())
        self.prompts = sorted(prompts)
        self.index = {text: i for i, text in enumerate(self.prompts)}
        self.vectors_path = output / "native-text.pt"
        if self.vectors_path.exists():
            row = load(self.vectors_path)
            assert row["texts"] == self.prompts and row["revision"] == SIGLIP_REVISION
            self.vectors, self.parameters = row["vectors"], row["parameters"]
        else:
            self.vectors, self.parameters = native_text(self.prompts)
            save_torch({"texts": self.prompts, "vectors": self.vectors, "revision": SIGLIP_REVISION,
                        "model": SIGLIP_MODEL, "parameters": self.parameters}, self.vectors_path)
        assert self.vectors.shape == (len(self.prompts), 768) and self.vectors.isfinite().all()
        self.vectors = self.vectors.to(DEVICE)

    def text(self, captions):
        return self.vectors[[self.index[c] for c in captions]]

    def views(self, images, slots):
        images, slots = images.long().to(DEVICE), slots.long().to(DEVICE)
        valid = slots.ge(0)
        rows = (self.offsets[images, None] + slots.clamp_min(0)).clamp_max(len(self.body) - 1)
        crops = self.body[rows].masked_fill(~valid[..., None], 0)
        return crops, self.global_images[images], valid

    def score(self, parsed, images, slots):
        crops, scene, valid = self.views(images, slots)
        predicates = self.text(parsed.captions)[None].expand(len(slots), -1, -1)
        full = self.text([parsed.full]).expand(len(slots), -1)
        return native_controls(predicates, full, crops, scene, valid)


def native_pair(native, fixed, qid, spec):
    pair = spec["paired"]
    image = torch.tensor([native.cache.by_id[pair["target"]]])
    row, assignment, coverage = locate(fixed, qid, pair["target"], image[0])
    queries = (spec["positive"], pair["negative"])
    score_global = native.text([q["final_change"].casefold() for q in queries])
    score_global = (score_global * native.global_images[image.to(DEVICE)]).sum(-1).tolist()
    parsed = [extract(q)[0] for q in queries]
    slots, eligible = single_slots(row["membership"], assignment)
    counts = ((row["membership"] > 0)[None] & (assignment >= 0)[:, None]).sum(-1)
    support = bool(all(parsed)) and bool(eligible[0]) and bool(slots[0].ge(0).any()) and coverage > 0
    output = {"sample_id": qid, "component": spec["component"], "primary": spec["primary"],
              "category": spec["category"], "kind": pair["kind"], "global_raw": score_global,
              "coverage": coverage, "subject_matched_counts": counts[0].tolist(),
              "slots": slots[0].tolist(), "supported_text": bool(all(parsed)),
              "matched_support": support, "complete": support and bool(slots[0].ge(0).all())}
    if not all(parsed):
        return output

    def values(captions, assigned):
        scored = [native.score(text, image, assigned) for text in captions]
        return {"arms": {arm: [float(r[0][arm][0]) for r in scored] for arm in ARMS},
                "matrix": [r[1][0].tolist() for r in scored]}

    output["predicted"] = values(parsed, slots if support else torch.full_like(slots, -1))
    if support:
        renamed = [joint_rename(q) for q in queries]
        rename_slots = slots[:, renamed[0][1]]
        output["rename"] = values([extract(q)[0] for q, _ in renamed], rename_slots)
        output["appearance_swap"] = values(parsed, slots.flip(-1))
    if spec["oracle"] is not None:
        oracle = torch.tensor([spec["oracle"]])
        output["oracle"] = values(parsed, oracle)
        renamed = [joint_rename(q) for q in queries]
        output["oracle_rename"] = values([extract(q)[0] for q, _ in renamed], oracle[:, renamed[0][1]])
    return output


def run_native(output, native, cohorts, frozen):
    clock = {}
    zeros = True
    for name, cohort in cohorts.items():
        for seed in SEEDS:
            start = perf_counter()
            fixed = frozen[name, seed]
            shape = fixed["base"].shape
            h = torch.zeros((len(ARMS), *shape))
            a = torch.zeros((*shape, 2, 2))
            use = torch.zeros(shape, dtype=torch.bool)
            slots_all = torch.full((*shape, 2), -1, dtype=torch.int16)
            records = []
            for i, qid in enumerate(fixed["sample_ids"]):
                spec = cohort["rows"][qid]
                if spec["paired"] is not None:
                    records.append(native_pair(native, fixed, qid, spec))
                parsed, _ = extract(spec["positive"])
                if parsed is None:
                    continue
                row = fixed["rows"][qid]
                slots, eligible = single_slots(row["membership"], row["assignment"][:shape[1]])
                valid = (eligible & slots.ge(0).any(-1) & row["coverage"][:shape[1]].gt(0))
                use[i] = valid
                count = len(parsed.captions)
                if not valid.any():
                    continue
                images, slots = row["targets"][:shape[1]][valid], slots[valid]
                slots_all[i, valid, :count] = slots.short()
                scores, compatibility = native.score(parsed, images, slots)
                h[:, i, valid] = torch.stack([scores[arm].cpu() for arm in ARMS])
                a[i, valid, :count, :count] = compatibility.cpu()
                # Compare numerics and rankings across different inference chunks.
                if zeros and len(images) > 64:
                    chunks = [native.score(parsed, im, sl) for im, sl in zip(images.split(64), slots.split(64), strict=True)]
                    assert torch.equal(compatibility, torch.cat([m for _, m in chunks]))
                    assert all(torch.equal(v, torch.cat([s[k] for s, _ in chunks])) for k, v in scores.items())
                    zeros = False
            assert not h[:, ~use].any() and not a[~use].any()
            np.savez_compressed(output / f"native-{name}-{seed}.npz", h=h.numpy(), matrix=a.numpy(),
                                supported=use.numpy(), slots=slots_all.numpy())
            write_json(output / f"binding-{name}-{seed}.json", records)
            clock[f"{name}/{seed}"] = {"seconds": perf_counter() - start, "eligible_candidates": int(use.sum()),
                                       "verified_text_pairs": len(records)}
            print("Native", name, seed, clock[f"{name}/{seed}"], flush=True)
    return clock


@torch.inference_mode()
def run(args):
    configure_determinism()
    torch.set_num_threads(2)
    paths = Paths(args.root, args.scratch, args.prior)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    detections = DetectionCache(paths.detections)
    d_lock = load_lock(paths)
    crop = check_crop(paths, detections, d_lock)
    cohorts, frozen = proposal(paths, output)
    cache = Evidence(paths, {"crop4"})
    state = {"runtime": numerical_runtime(DEVICE), "cache_seconds": perf_counter() - started,
             "detection_id": detections.cache_id, "image_count": len(detections.image_ids),
             "body_count": len(crop["body"]), "scene_index_sha256": sha256_file(paths.scene / "index.pt"),
             "crop_index_sha256": sha256_file(paths.crops / "index.pt")}
    if args.phase in ("archive", "both"):
        write_json(output / "archive-binding.json", run_archive(paths, output, cache, cohorts, frozen))
    if args.phase in ("native", "both"):
        start = perf_counter()
        native = Native(paths, output, cache, cohorts)
        state.update({"native_text_seconds": perf_counter() - start,
                      "siglip_revision": SIGLIP_REVISION,
                      "native_text_parameters": native.parameters,
                      "native_text_sha256": sha256_file(native.vectors_path)})
        state["native_time"] = run_native(output, native, cohorts, frozen)
    state.update({"seconds": perf_counter() - started, "peak_gpu_bytes": torch.cuda.max_memory_allocated()})
    write_json(output / f"gpu-{args.phase}.json", state)


def load_lock(paths):
    path = paths.identity / "expanded-results/lock.json"
    if not path.is_file():
        path = paths.old_scratch / "expanded/results/lock.json"
    return read(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "scratch", "prior", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--phase", choices=("archive", "native", "both"), default="both")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
