"""Fill gaps in the training pool with original, reviewed train queries."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import prepare as previous
import torch
from objectives import base_score
from prepare_mining import file_hash, read, sibling_contrasts, train_metadata
from train_pilot import legacy_model_cls

from rcr.common.data import load_rcr_data, split_image_ids, split_samples
from rcr.dataset.audit import negative_exclusions
from rcr.proposed.cache.store import GalleryCache
from rcr.proposed.nn.encoders import encode_query_text
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.ranking import normalize_fusion_scores
from rcr.proposed.sampling import annotation_candidate_pools


def choose_extra(train, original, archive, natural, num_per_case):
    """Prefer recoverable original two-direction contrasts, then fill rare cases."""
    rng = np.random.default_rng(137203)
    names = set(r["sample"] for r in original)
    rare = ("GROUP", "DUAL", "RELATIONAL")
    additions = []
    for case in rare:
        candidates = [
            r
            for r in train
            if r["case_type"] == case
            and r["sample_id"] not in names
            and archive[r["sample_id"]]["positive_scores"]
            and archive[r["sample_id"]]["negative_scores"]
        ]
        rng.shuffle(candidates)
        candidates.sort(
            key=lambda r: (
                -len(
                    natural.get(r["sample_id"], ())
                    & archive[r["sample_id"]]["negative_scores"].keys()
                )
            )
        )
        additions.extend(candidates[:num_per_case])
    return additions


def expanded_trim(row, rng, img_names, natural):
    valid = row["coarse"].isfinite() & (row["coverage"] > 0) & row.pop("reviewed")
    pos = (row["full"] & valid).nonzero().flatten()
    sem = (row["same"] & ~row["full"] & valid).nonzero().flatten()
    rej = (~row["same"] & valid).nonzero().flatten()
    if len(pos) == 0 or len(sem) == 0:
        return None
    s0 = base_score(row["binding"], row["coverage"], row["coarse"])
    order = s0.argsort(descending=True, stable=True)
    ranks = order.argsort()
    near = (s0[:, None] - s0[pos][None]).abs().amin(1)
    natural_ids = natural.get(row["sample"], ())
    sibling = torch.tensor(
        [img_names[i] in natural_ids for i in row["target_ids"].tolist()],
        dtype=torch.bool,
    )
    manual = [
        sem[sibling[sem]],
        sem[ranks[sem].argsort(stable=True)[:26]],
        sem[near[sem].argsort(stable=True)[:18]],
        rej[ranks[rej].argsort(stable=True)[:16]],
        rej[(near[rej] + 0.18 * (1 - row["coverage"][rej])).argsort(stable=True)[:12]],
    ]
    picked = torch.cat([pos, *manual]).unique()
    remainder = torch.cat((sem, rej))
    remainder = remainder[~torch.isin(remainder, picked)]
    kept = (
        torch.cat((picked, remainder[rng.permutation(len(remainder))[:10]]))
        .sort()
        .values
    )

    row["s0"] = s0[kept]
    row["coarse_z"] = normalize_fusion_scores(row["coarse"], row["coarse"].isfinite())[
        kept
    ]
    row["base_rank"] = ranks[kept]
    row["ranked_full"] = row["full"][order]
    for key in (
        "body",
        "assignment",
        "target_ids",
        "coarse",
        "binding",
        "coverage",
        "full",
        "same",
    ):
        row[key] = row[key][kept].contiguous()
    return row


def active_crops(rows):
    return torch.cat(
        [r["assignment"][r["assignment"] >= 0].long() for r in rows]
    ).unique()


def merge_crops(shared, old_global_rows, evidence, refreshed):
    if len(old_global_rows) != len(shared["semantic"]):
        raise ValueError("Existing packed crop lookup differs")
    if not torch.equal(evidence.boxes[old_global_rows], shared["boxes"]):
        raise ValueError("Rebuilt boxes differ from the frozen v12 pack")
    extra = active_crops(refreshed)
    extra = extra[~torch.isin(extra, old_global_rows)]
    combined = torch.cat((old_global_rows, extra))
    lookup = torch.full((len(evidence.boxes),), -1, dtype=torch.int32)
    lookup[combined] = torch.arange(len(combined), dtype=torch.int32)
    for row in refreshed:
        indices = row["assignment"].long()
        row["assignment"] = lookup[indices.clamp_min(0)].masked_fill(indices < 0, -1)
    return {
        **shared,
        "boxes": torch.cat((shared["boxes"], evidence.boxes[extra])),
        "semantic": torch.cat((shared["semantic"], evidence.semantic[extra].half())),
        "heads": torch.cat((shared["heads"], evidence.head[extra].half())),
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root = args.prior / "inputs"
    data = load_rcr_data(args.repo / "dataset/data/final")
    train = split_samples(data, "train")
    by_id = {r["sample_id"]: r for r in train}
    gallery = split_image_ids(data, "train")
    blocked = negative_exclusions(train)
    _, natural = sibling_contrasts(train, blocked)
    original = read(root / "train.pt")
    manifest = read(args.output / "mining.pt")
    archive = json.loads((args.v12_run / "hard_negatives.json").read_text())["pools"]
    cache_dir = args.prior / "_work/cache"
    img_names = read(cache_dir / "index.pt")["image_ids"]
    additions = choose_extra(train, original, archive, natural, args.per_case)
    replace = [
        by_id[r["sample"]]
        for r in original
        if r["case"] != "INDIVIDUAL"
        and not manifest["train"][r["sample"]]["natural"].any()
        and bool(
            natural.get(r["sample"], set())
            & archive[r["sample"]]["negative_scores"].keys()
        )
    ]
    chosen = additions + replace
    print(
        "Preparing original TRAIN queries",
        dict(Counter(r["case_type"] for r in chosen)),
        f"including {len(replace)} existing queries with a broader candidate pool",
        flush=True,
    )
    wanted = {r["sample_id"] for r in chosen} | {r["sample"] for r in original}
    same, partial = annotation_candidate_pools(
        data, [by_id[sid] for sid in wanted], gallery
    )

    ckpt = read(root / "v12.pt")
    legacy_cls = legacy_model_cls(args.prior / "source/legacy")
    legacy = previous.make_model(legacy_cls, read(root / "v11.pt"), full=True)
    base = previous.make_model(RCRModel, ckpt, full=True)
    cache = GalleryCache(
        cache_dir,
        scene_root=args.repo / "cache/scene",
        detection_root=args.repo / "cache/detections",
        query_root=args.repo / "cache/person-queries",
        lru_mib=128,
        native_lru_mib=0,
        mmap_shards=True,
    )
    if cache.cache_id != ckpt["cache_id"]:
        raise ValueError("FAFA cache differs from v12")
    evidence = previous.FrozenEvidence(
        cache, base, legacy, None, cache_dir / "native.npy"
    )
    texts = read(root / "text.pt")["features"]
    tokenizer, encoder = previous.load_official_text(
        args.clip, ckpt, args.v12_run / "tokenizer"
    )
    previous.batch_frozen_clip(encoder)

    def encode(public):
        packed = []
        for row in public:
            sample_id = row["sample_id"]
            if sample_id in texts:
                packed.append(texts[sample_id])
            else:
                item = encode_query_text([row], tokenizer, encoder, "cpu")
                packed.append({key: tensor[0] for key, tensor in item.items()})
        return previous.stack_text(packed)

    previous.negative_exclusions = lambda _rows: blocked
    previous.trim_train = lambda row, rng: expanded_trim(row, rng, img_names, natural)
    rebuilt, _ = previous.make_examples(
        chosen, encode, evidence, gallery, same, None, None
    )
    if not rebuilt:
        raise ValueError("The expanded train pool is empty")
    original_rows = [
        r
        for name in ("train", "dev", "confirm")
        for r in read(args.prior / f"_work/{name}.pt")[0]
    ]
    shared = merge_crops(
        read(root / "shared.pt"), active_crops(original_rows), evidence, rebuilt
    )
    new_by_id = {r["sample"]: r for r in rebuilt}
    updated = [new_by_id.pop(r["sample"], r) for r in original]
    updated.extend(new_by_id.values())
    metadata = train_metadata(
        updated, img_names, by_id, same, partial, blocked, natural
    )
    provenance = {
        **manifest["provenance"],
        "train_queries": len(updated),
        "train_expanded": {
            "queries_by_case": dict(Counter(r["case"] for r in updated)),
            "added_queries": len(updated) - len(original),
            "recomputed_queries": len(rebuilt),
            "known_sibling_negatives_by_case": {
                case: sum(
                    int(metadata[r["sample"]]["natural"].sum())
                    for r in updated
                    if r["case"] == case
                )
                for case in sorted({r["case"] for r in updated})
            },
            "pairs": sum(len(r["full"]) for r in updated),
            "v12_hard_negatives_sha256": file_hash(
                args.v12_run / "hard_negatives.json"
            ),
        },
    }
    previous.save(args.output / "train_expanded.pt", updated)
    previous.save(args.output / "shared_expanded.pt", shared)
    previous.save(
        args.output / "mining_expanded.pt",
        dict(train=metadata, contrasts=manifest["contrasts"], provenance=provenance),
    )
    print(json.dumps(provenance["train_expanded"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "prior", "output", "clip", "v12-run"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--per-case", type=int, default=60)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
