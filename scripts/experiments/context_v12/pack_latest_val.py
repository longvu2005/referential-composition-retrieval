"""Rebuild the FAFA body evidence that can affect bounded VAL AP or top-1."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from objectives import install_base
from pack_native import pack as pack_native
from pilot import V11_BOUNDED
from train_pilot import atomic_torch, make_model, read_checkpoint

from rcr.common.data import inference_sample, load_rcr_data, split_samples
from rcr.proposed.cache.store import GalleryCache
from rcr.proposed.matching import PersonMatching
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.scores import fafa_binding_scores


def relevant_positions(row):
    """A bounded residual cannot cross a positive or the top rank past this gap."""
    base = row["s0"]
    gap = 2 * V11_BOUNDED.gain + 1e-5
    near_positive = ((base[:, None] - base[row["full"]][None]).abs() <= gap).any(1)
    near_top = base >= base.max() - gap
    return (
        ((near_positive | near_top) & (row["coverage"] > 0) & base.isfinite())
        .nonzero()
        .flatten()
    )


def selected_crops(row, sample, cache, model):
    image = cache.by_id[sample["query_image_id"]]
    people = cache.person_row(image)
    expected = row["ref"]["query"]
    encoded = model.encode_semantic(people.float())
    error = (expected[:, None] - encoded[None]).abs().amax(-1)
    matches = error <= 3e-5
    if not (matches.sum(1) == 1).all():
        raise ValueError(f"Reference crop order is ambiguous for {row['sample']}")
    selected = matches.nonzero()[:, 1]
    if not (selected[1:] > selected[:-1]).all():
        raise ValueError(f"Reference crop order changed for {row['sample']}")
    return cache.native_queries([sample], len(people))[:, :, selected]


def global_crop_lookup(rows, shared, cache, model):
    """Decode portable crop IDs by their image, box and frozen feature."""
    images = torch.full((len(shared["boxes"]),), -1, dtype=torch.long)
    for row in rows:
        positions, slots = (row["assignment"] >= 0).nonzero(as_tuple=True)
        crops = row["assignment"][positions, slots].long()
        targets = row["target_ids"][positions].long()
        if not ((images[crops] < 0) | (images[crops] == targets)).all():
            raise ValueError("A portable crop ID refers to different images")
        images[crops] = targets
    lookup = torch.full_like(images, -1)
    used = (images >= 0).nonzero().flatten().tolist()
    by_image = {}
    for i in used:
        by_image.setdefault(int(images[i]), []).append(i)
    for image, ids in by_image.items():
        boxes = cache._scene_boxes(image)
        candidates = (shared["boxes"][ids, None] == boxes[None]).all(-1)
        if not (candidates.sum(1) == 1).all():
            features = model.encode_semantic(cache.person_row(image).float())
            error = (
                (shared["semantic"][ids, None].float() - features[None]).abs().amax(-1)
            )
            candidates &= error < 0.003
        if not (candidates.sum(1) == 1).all():
            raise ValueError(f"Portable crop IDs cannot be resolved for image {image}")
        lookup[ids] = cache.person_offsets[image] + candidates.nonzero()[:, 1]
    return lookup


def fafa_body(row, positions, sample, cache, model, bank, lookup):
    ids = row["assignment"][positions].long()
    assigned = lookup[ids.clamp_min(0)].masked_fill(ids < 0, -1)
    if not torch.equal(ids >= 0, assigned >= 0):
        raise ValueError("The portable crop lookup lost an assigned person")
    if not len(assigned):
        return torch.empty(*assigned.shape, bank.shape[-1], dtype=torch.float16), 0.0
    reference = selected_crops(row, sample, cache, model)
    output = []
    largest = 0.0
    for chunk, ids in zip(positions.split(48), assigned.split(48), strict=True):
        members = row["ref"]["membership"][None].expand(len(chunk), -1, -1)
        subjects = row["ref"]["subjects"][None].expand(len(chunk), -1)
        coverage = row["coverage"][chunk]
        matches = PersonMatching(
            ids,
            members,
            subjects,
            (members * (ids >= 0)[:, None]).sum(-1),
            coverage,
        )
        values, body = fafa_binding_scores(
            reference.expand(len(chunk), -1, -1, -1),
            torch.empty(0),
            matching=matches,
            k=model.fda_k,
            missing_penalty=model.fine_matching["missing_penalty"],
            aligned_targets=torch.from_numpy(bank[ids.clamp_min(0).numpy()]),
            return_body=True,
        )
        largest = max(largest, (values - row["binding"][chunk]).abs().max().item())
        output.append(body.half())
    return torch.cat(output), largest


def verify_sparse(row, positions, values):
    residual = V11_BOUNDED.residual(values, row["coverage"])
    full = (row["s0"] + residual).argsort(descending=True, stable=True)
    sparse = torch.zeros_like(residual)
    sparse[positions] = residual[positions]
    ranked = (row["s0"] + sparse).argsort(descending=True, stable=True)
    if full[0] != ranked[0] or not torch.equal(row["full"][full], row["full"][ranked]):
        raise ValueError(
            f"Sparse evaluation can change AP or top-1 for {row['sample']}"
        )


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = perf_counter()
    checkpoint = read_checkpoint(args.run / "best.pt")
    model = make_model(RCRModel, checkpoint, "cpu")
    native = args.prior / "_work/cache"
    cache = GalleryCache(
        native,
        scene_root=args.repo / "cache/scene",
        detection_root=args.repo / "cache/detections",
        query_root=args.repo / "cache/person-queries",
        lru_mib=64,
        native_lru_mib=0,
        mmap_shards=True,
    )
    for key in ("cache_id", "scene_cache_id", "detection_cache_id"):
        if getattr(cache, key) != checkpoint[key]:
            raise ValueError(f"Frozen cache {key} differs from the checkpoint")
    data = load_rcr_data(args.repo / "dataset/data/final")
    public = {r["sample_id"]: inference_sample(r) for r in split_samples(data, "val")}
    rows = read_checkpoint(args.pack / "val_all.pt")
    shared = read_checkpoint(args.pack / "shared_val.pt")
    lookup = global_crop_lookup(rows, shared, cache, model)
    install_base(rows)
    rankings = read_checkpoint(args.run / "selected/val/rankings.pt")
    assert rankings["sample_ids"] == [r["sample"] for r in rows]
    needed = {
        cache.image_ids[k]
        for r in rows
        for k in r["target_ids"][relevant_positions(r)].tolist()
    }
    work = args.output.parent / "val-native"
    work.mkdir(parents=True, exist_ok=True)
    index = work / "index.pt"
    if not index.exists():
        index.symlink_to((native / "index.pt").resolve())
    pack_native(args.repo / "cache/person-images.tar", work, needed)
    bank = np.load(work / "native.npy", mmap_mode="r")
    assert bank.shape[0] == int(cache.person_offsets[-1])
    result, max_error, candidates = {}, 0.0, 0
    binding_outliers = {}
    for i, row in enumerate(rows):
        positions = relevant_positions(row)
        candidates += len(positions)
        for h in (rankings["context"][i], row["old_h"], row["new_h"]):
            verify_sparse(row, positions, h)
        body, error = fafa_body(
            row, positions, public[row["sample"]], cache, model, bank, lookup
        )
        max_error = max(error, max_error)
        if error > 8e-4:
            binding_outliers[row["sample"]] = error
        if max_error > 0.05 or len(binding_outliers) > 5:
            raise ValueError(
                f"Reconstructed FAFA binding differs at {row['sample']}: {error}"
            )
        result[row["sample"]] = dict(
            positions=positions,
            body=body,
            latest_h=rankings["context"][i].clone(),
        )
        if (i + 1) % 256 == 0:
            print(f"Rebuilt {i + 1}/{len(rows)} VAL shortlists", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch(
        args.output,
        dict(
            rows=result,
            candidates=candidates,
            max_binding_error=max_error,
            binding_outliers=binding_outliers,
            seconds=perf_counter() - started,
        ),
    )
    print(
        f"Packed {candidates} relevant candidates with FDA error {max_error}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "prior", "run", "pack", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    run(parser.parse_args())
