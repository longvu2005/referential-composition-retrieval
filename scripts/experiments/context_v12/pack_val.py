"""Rebuild v12 inference inputs for the archived, complete validation shortlist."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import prepare as previous
import torch
from expand_train import active_crops, merge_crops
from prepare_mining import read, sibling_contrasts, val_contrasts
from train_pilot import legacy_model_cls

from rcr.common.data import (
    inference_samples,
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_samples,
)
from rcr.dataset.audit import negative_exclusions
from rcr.proposed.cache.store import GalleryCache
from rcr.proposed.nn.encoders import encode_query_text
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.sampling import identity_candidate_pools


def rank_archives(args, data, samples, gallery):
    old, new = [
        read(run / "selected/val/rankings.pt") for run in (args.v11_run, args.v12_run)
    ]
    for run in (old, new):
        if (
            run["sample_ids"] != [s["sample_id"] for s in samples]
            or run["gallery_ids"] != gallery
            or run["provenance"]["validation_sha256"] != split_fingerprint(data, "val")
        ):
            raise ValueError(
                "The archived shortlist differs from the canonical VAL split"
            )
    for key in (
        "coarse_topm",
        "coarse_topm_scores",
        "binding_subject_mean",
        "coverage",
    ):
        if not torch.equal(old[key], new[key]):
            raise ValueError(f"v11 and v12 share different frozen {key} values")
    return old, new


def match_targets(evidence, query, target_ids, slots):
    """Rebuild predicted matches without replaying frozen FDA scores."""
    from dataclasses import replace

    query = replace(
        query,
        identity=query.identity[:, slots],
        membership=query.membership[:, :, slots],
    )
    rows, mask = evidence.crop_rows(target_ids)
    matching = evidence.base.match_target(
        query.repeat_candidates(len(target_ids)), evidence.identity[rows], None, mask
    )
    local = matching.indices
    if rows.shape[1]:
        assigned = rows.gather(1, local.clamp_min(0)).masked_fill(local < 0, -1)
    else:
        assigned = torch.full_like(local, -1)
    return assigned.int(), matching.coverage


def replay_row(
    evidence,
    ref,
    query,
    selected,
    sample,
    index,
    gallery_global,
    gallery_lookup,
    same_id,
    old,
    new,
    with_fafa,
):
    slots = new["coarse_topm"][index].long()
    targets = gallery_global[slots]
    if with_fafa:
        match = evidence.target_evidence(query, targets, selected)
        assignment, coverage, body = (
            match["assignment"],
            match["coverage"],
            match["body"],
        )
    else:
        assignment, coverage = match_targets(evidence, query, targets, selected)
        body = torch.empty(*assignment.shape, 0, dtype=torch.float16)
    archived_coverage = new["coverage"][index].clone()
    error = (coverage - archived_coverage).abs().max().item()
    if error > 2e-4:
        raise ValueError(
            f"Frozen assignment changed coverage for {sample['sample_id']}: {error}"
        )
    positives = torch.tensor([gallery_lookup[t] for t in sample["positive_image_ids"]])
    identities = torch.tensor([gallery_lookup[t] for t in same_id[sample["sample_id"]]])
    width = len(slots)
    tail = torch.isin(new["coarse_rankings"][index, width:], positives)
    row = dict(
        sample=sample["sample_id"],
        album=previous.album(sample),
        case=sample["case_type"],
        target_ids=targets.int(),
        coarse=new["coarse_topm_scores"][index].clone(),
        binding=new["binding_subject_mean"][index].clone(),
        coverage=archived_coverage,
        old_h=old["context"][index].clone(),
        new_h=new["context"][index].clone(),
        full=torch.isin(slots, positives),
        same=torch.isin(slots, identities),
        tail=tail.nonzero().flatten() + width + 1,
        positives=len(positives),
        assignment=assignment,
        body=body,
        ref=ref,
    )
    return row, error


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = perf_counter()
    root = args.prior / "inputs"
    data = load_rcr_data(args.repo / "dataset/data/final")
    samples = split_samples(data, "val")
    gallery = split_image_ids(data, "val")
    old, new = rank_archives(args, data, samples, gallery)
    identity = identity_candidate_pools(data, samples, gallery)
    legacy_cls = legacy_model_cls(args.prior / "source/legacy")
    ckpt = read(root / "v12.pt")
    model = previous.make_model(RCRModel, ckpt, full=True)
    legacy = previous.make_model(legacy_cls, read(root / "v11.pt"), full=True)
    cache_root = args.prior / "_work/cache"
    cache = GalleryCache(
        cache_root,
        scene_root=args.repo / "cache/scene",
        detection_root=args.repo / "cache/detections",
        query_root=args.repo / "cache/person-queries",
        lru_mib=128,
        native_lru_mib=0,
        mmap_shards=True,
    )
    for field in ("cache_id", "detection_cache_id", "scene_cache_id"):
        if ckpt[field] != getattr(cache, field):
            raise ValueError(f"The cache does not match v12 for {field}")
    evidence = previous.FrozenEvidence(
        cache, model, legacy, None, cache_root / "native.npy"
    )
    gallery_global = torch.tensor([cache.by_id[n] for n in gallery])
    gallery_lookup = {n: i for i, n in enumerate(gallery)}

    # Reuse the packed original prompts where available and encode the remainder.
    cached_text = read(root / "text.pt")["features"]
    tokenizer, encoder = previous.load_official_text(
        args.clip, ckpt, args.v12_run / "tokenizer"
    )
    previous.batch_frozen_clip(encoder)

    def encode(public):
        unseen = [r for r in public if r["sample_id"] not in cached_text]
        if unseen:
            values = encode_query_text(unseen, tokenizer, encoder, "cpu")
            for i, row in enumerate(unseen):
                cached_text[row["sample_id"]] = {
                    k: v[i].clone() for k, v in values.items()
                }
        return previous.stack_text([cached_text[r["sample_id"]] for r in public])

    grouped = defaultdict(list)
    for i, row in enumerate(samples):
        grouped[len(row["subjects"])].append(i)
    output, max_error = {}, 0.0
    for group in grouped.values():
        group.sort(
            key=lambda i: int(
                evidence.counts[cache.by_id[samples[i]["query_image_id"]]]
            )
        )
        for begin in range(0, len(group), 16):
            indices = group[begin : begin + 16]
            public = inference_samples([samples[i] for i in indices])
            refs = torch.tensor([cache.by_id[r["query_image_id"]] for r in public])
            scene, people, boxes, mask = cache.load(refs)
            txt = encode(public)
            query = model.encode_query(
                scene,
                people,
                boxes,
                patch_hw=cache.patch_hw,
                query_person_mask=mask,
                tau_bg=-2.0,
                fafa_query=(
                    cache.native_queries(public, people.shape[1])
                    if args.fafa_body
                    else None
                ),
                **{k: v for k, v in txt.items() if k != "change_global"},
            )
            semantic = model.encode_semantic(people.masked_fill(~mask[..., None], 0))
            for b, i in enumerate(indices):
                part = query.select(b)
                selected = part.membership[0].any(0).nonzero().flatten()
                ref = previous.pack_reference(
                    part,
                    semantic[b],
                    {k: v[b : b + 1] for k, v in txt.items()},
                    selected,
                )
                output[i], error = replay_row(
                    evidence,
                    ref,
                    part,
                    selected,
                    samples[i],
                    i,
                    gallery_global,
                    gallery_lookup,
                    identity,
                    old,
                    new,
                    args.fafa_body,
                )
                max_error = max(error, max_error)
                if len(output) % 128 == 0:
                    print(
                        f"Packed {len(output)}/{len(samples)} VAL shortlists",
                        flush=True,
                    )
    rows = [output[i] for i in range(len(samples))]
    original = [
        r
        for name in ("train", "dev", "confirm")
        for r in read(args.prior / f"_work/{name}.pt")[0]
    ]
    shared = merge_crops(
        read(root / "shared.pt"), active_crops(original), evidence, rows
    )
    blocked = negative_exclusions(samples)
    by_id = {r["sample_id"]: r for r in samples}
    pairs, _ = sibling_contrasts(samples, blocked)
    contrasts = val_contrasts(rows, cache.image_ids, by_id, pairs, blocked)
    previous.save(args.output / "val_all.pt", rows)
    previous.save(args.output / "shared_val.pt", shared)
    previous.save(
        args.output / "val_protocol.pt",
        dict(
            val_sha256=split_fingerprint(data, "val"),
            queries=len(samples),
            gallery_size=len(gallery),
            max_coverage_error=max_error,
            contrasts=contrasts,
            fafa_body=args.fafa_body,
        ),
    )
    print(
        json.dumps(
            dict(
                queries=len(rows),
                gallery=len(gallery),
                contrasts=len(contrasts),
                max_coverage_error=max_error,
                seconds=perf_counter() - start,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "prior", "output", "clip", "v11-run", "v12-run"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fafa-body", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
