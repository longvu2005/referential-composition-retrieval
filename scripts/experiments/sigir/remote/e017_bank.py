"""E017 infrastructure: reusable evidence bank of the frozen D pipeline (TRAIN-pg3 and VAL).

E010 rebuilt the whole TRAIN pipeline in memory for every fit. This script runs
it once with the same code path and keeps, for every query and Top-500
candidate, the *indices* of the evidence instead of three fixed scalars: the
reference people chosen by the predicted grounding, the eight image people
closest in identity, their identity similarities and the frozen image scores.
Any person-level evidence (Subject view against a crop, a learned readout, a
pair of people, geometry) is then computed on the GPU from the crop bank.

Nothing here depends on labels except the TRAIN Full Positive mask and its
count, which only serve as supervision and for the TRAIN metric.

Version 2 (directory rcr-sigir-e017b) also keeps the predicted membership
probability of every reference person, keeps the four most probable people when
the grounding selects more (version 1 kept the first four in slot order, as E010
did), and stores the singular and plural sentence of single-Subject queries.

Version 3 (--singular-selector --val-pipeline --compact, directory
rcr-sigir-e022) changes the grounding itself (see e022_grounding.py): every
singular Subject description is decoded by the learned selector. The base score
and the Top-500 change, so the pipeline also runs on canonical VAL instead of
reading the archived outputs, and the bank carries the evaluator labels of the
new rankings (Top-500 and coarse tail). Compact storage keeps the slot of each
image person; similarities are recomputed by the lab.

Output (in --output, a directory in /dev/shm): bank-<seed>.pt, common.pt.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import capture_train_grounded as G  # noqa: E402
from capture_train import album_groups  # noqa: E402

from rcr.common.config import load_config  # noqa: E402
from rcr.common.data import (  # noqa: E402
    load_rcr_data,
    required_identity_ids,
    split_image_ids,
    split_inputs,
    split_samples,
)
from rcr.common.runtime import configure_determinism  # noqa: E402
from rcr.proposed.cache.build import cache_paths  # noqa: E402
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options  # noqa: E402
from rcr.proposed.conditions import query_prompts  # noqa: E402
from rcr.proposed.identity import crop_representation, identity_similarity  # noqa: E402
from rcr.proposed.nn.model import RCRModel  # noqa: E402
from rcr.proposed.ranking import retrieve_rankings  # noqa: E402
from rcr.proposed.retrieve import load_checkpoint  # noqa: E402
from scripts.experiments.context_reasoner.baseline import native_prompts  # noqa: E402
from scripts.experiments.context_reasoner.diagnose import album_components  # noqa: E402

DEV = torch.device("cuda")
REFS, PEOPLE = 4, 8
# E042: every grounded member of every Subject (no cap); target people are all detections
# of the candidate image (recoverable from cand and count), so nothing per person is stored.
REFS_ALL = 128


class Reader:
    """Indices of the pair evidence of Top-500 candidates for one D checkpoint."""

    compact = False

    def __init__(self, cache, model, text_index):
        crops = cache.crops
        self.offsets, self.by_id, self.text_index = (
            cache.offsets,
            cache.by_id,
            text_index,
        )
        self.reps = crop_representation(
            crops.body, crops.head, cache.head_valid.bool(), model.identity_weights
        ).to(DEV)

    @torch.inference_mode()
    def read(self, out, public, image_index):
        top = out["coarse_topm"].long()
        queries, m = top.shape
        row = {
            "cand": torch.zeros(queries, m, dtype=torch.int32),
            "count": torch.zeros(queries, m, dtype=torch.int16),
            "components": out["components"].float().cpu(),
            "refs": torch.full((queries, REFS), -1, dtype=torch.int32),
            "ref_subject": torch.full((queries, REFS), -1, dtype=torch.int8),
            "text": torch.full((queries,), -1, dtype=torch.int32),
            "picked": torch.zeros(queries, m, PEOPLE, dtype=torch.int32),
            "good": torch.zeros(queries, m, PEOPLE, dtype=torch.bool),
            "sim": torch.zeros(queries, m, REFS, PEOPLE, dtype=torch.float16),
            "linked": torch.full((queries, m, REFS), -1, dtype=torch.int32),
            # predicted membership probability of each kept reference person, the
            # number of people the grounding selected, and the singular and plural
            # sentence of a single-Subject query
            "ref_weight": torch.zeros(queries, REFS),
            "members": torch.zeros(queries, dtype=torch.int16),
            "text_alt": torch.full((queries, 2), -1, dtype=torch.int32),
            "refs_all": torch.full((queries, REFS_ALL), -1, dtype=torch.int32),
            "ref_subject_all": torch.full((queries, REFS_ALL), -1, dtype=torch.int8),
            "ref_weight_all": torch.zeros(queries, REFS_ALL, dtype=torch.float16),
        }
        for b, sample in enumerate(public):
            images = image_index[top[b]]
            start = self.offsets[images]
            count = self.offsets[images + 1] - start
            row["cand"][b], row["count"][b] = images.int(), count.short()
            subjects = len(sample["subjects"])
            entry = self.text_index.get(sample["sample_id"])
            if subjects not in (1, 2) or entry is None:
                continue
            owner = out["membership"][b, :subjects].gt(0)
            text = (
                entry["pair"]
                if "pair" in entry
                else entry["single"][int(owner[0].sum() > 1)]
            )
            chosen = owner.nonzero()
            probability = out["membership"][b, :subjects].float()[chosen[:, 0], chosen[:, 1]]
            row["members"][b] = len(chosen)
            if len(chosen) > REFS_ALL:
                raise ValueError(f"{len(chosen)} grounded people exceed REFS_ALL")
            if text >= 0 and len(chosen):
                first_all = int(self.offsets[self.by_id[sample["query_image_id"]]])
                row["refs_all"][b, : len(chosen)] = (first_all + chosen[:, 1]).int().cpu()
                row["ref_subject_all"][b, : len(chosen)] = chosen[:, 0].to(torch.int8).cpu()
                row["ref_weight_all"][b, : len(chosen)] = probability.half().cpu()
            if "single" in entry:
                row["text_alt"][b] = torch.tensor(entry["single"], dtype=torch.int32)
            if len(chosen) > REFS:  # keep the most probable people (E010 kept the first)
                kept = probability.topk(REFS).indices.sort().values
                chosen, probability = chosen[kept], probability[kept]
            if text < 0 or not len(chosen):
                continue
            first = int(self.offsets[self.by_id[sample["query_image_id"]]])
            ref_rows = (first + chosen[:, 1]).to(DEV)
            slot = torch.arange(max(1, int(count.max())))
            ok = (slot[None] < count[:, None]).to(DEV)
            rows = (start[:, None] + slot).to(DEV).masked_fill(~ok, 0)
            sim = identity_similarity(
                "qd,td->qt",
                self.reps[ref_rows],
                self.reps[rows.flatten()],
                body_head=True,
            )
            sim = (
                sim.view(len(chosen), m, -1)
                .permute(1, 0, 2)
                .masked_fill(~ok[:, None], -2.0)
            )
            keep = sim.amax(1).topk(min(PEOPLE, sim.shape[-1]), dim=-1).indices
            width, r = keep.shape[1], len(chosen)
            good = ok.gather(1, keep)
            a = sim.gather(2, keep[:, None].expand(-1, r, -1))
            linked = out["matched_indices"][b][:, chosen[:, 1]].long()
            row["refs"][b, :r] = ref_rows.int().cpu()
            row["ref_weight"][b, :r] = probability.cpu()
            row["ref_subject"][b, :r] = chosen[:, 0].to(torch.int8).cpu()
            row["text"][b] = int(text)
            row["picked"][b, :, :width] = (
                keep if self.compact else rows.gather(1, keep)
            ).int().cpu()  # compact: slot inside the image (valid people come first)
            row["good"][b, :, :width] = good.cpu()
            row["sim"][b, :, :r, :width] = (a * good[:, None, :]).half().cpu()
            row["linked"][b, :, :r] = torch.where(
                linked >= 0, start[:, None] + linked, linked
            ).int()
        if self.compact:
            row["picked"] = row["picked"].to(torch.int16)
            row["components"] = row["components"].half()
            for key in ("good", "sim", "linked"):
                del row[key]
        return row


def labelled(data, samples, gallery, top, ranking=None):
    """Evaluator labels of a ranking: Full Positives and same-identity images."""
    position = {image: k for k, image in enumerate(gallery)}
    holder = {}
    for image, k in position.items():
        for box in data.gt_head_boxes_by_image.get(image, []):
            holder.setdefault(box["identity_id"], set()).add(k)
    full_all = torch.zeros(len(samples), len(gallery), dtype=torch.bool)
    same_all = torch.zeros_like(full_all)
    for b, sample in enumerate(samples):
        wanted = [position[p] for p in sample["positive_image_ids"] if p in position]
        full_all[b, wanted] = True
        people = [holder.get(i, set()) for i in required_identity_ids(sample)]
        same = set.intersection(*people) if people else set()
        same = same - {position.get(sample["query_image_id"])}
        same_all[b, list(same)] = True
    out = {
        "full": full_all.gather(1, top),
        "same": same_all.gather(1, top),
        "total": full_all.sum(1).float(),
    }
    if ranking is not None:
        tail = ranking[:, top.shape[1] :]
        out.update(tail_full=full_all.gather(1, tail), tail_same=same_all.gather(1, tail))
    return out


def all_prompts(args, samples, cache):
    """Native prompt vectors of TRAIN and VAL queries; missing ones encoded in memory."""
    from rcr.proposed.nn.encoders import NativeTextCache, encode_native_text

    prompts = NativeTextCache(args.native_text_cache)
    known = NativeTextCache(args.reuse_native)
    wanted = {t for row in samples for t in query_prompts(row) if t}
    if args.singular_selector:
        import e022_grounding

        wanted |= {
            text
            for row in e022_grounding.single_rows(samples, cache).values()
            for variants in row["texts"]
            for text in variants
        }
    missing = sorted(t for t in wanted if t not in prompts)
    reused = [t for t in missing if t in known]
    fresh = [t for t in missing if t not in known]
    vectors = [prompts.vectors]
    if reused:
        vectors.append(known.get(reused).float())
    if fresh:
        vectors.append(encode_native_text(fresh, DEV).float())
    for text in reused + fresh:
        prompts.rows[text] = len(prompts.texts)
        prompts.texts.append(text)
    prompts.vectors = torch.cat(vectors)
    print("prompts: reused", len(reused), "encoded", len(fresh), flush=True)
    return prompts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "final-dir",
        "detection-cache",
        "crop-cache",
        "scene-cache",
        "native-text-cache",
        "reuse-native",
        "config",
        "plan",
        "val-archive",
        "output",
    ):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--fifos", nargs="+", required=True)
    cli.add_argument("--chunk", type=int, default=400)
    cli.add_argument("--groups", type=int, default=3)
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--available-only", action="store_true")
    cli.add_argument("--singular-selector", action="store_true")
    cli.add_argument("--val-pipeline", action="store_true")
    cli.add_argument("--compact", action="store_true")
    # E040: one grounding mechanism for every Subject. Each Subject is a set of people;
    # the learned per-detection membership (SubjectGrounding, exclusive with background)
    # decides all of them. No selector route, no singular/plural regex parse.
    cli.add_argument("--unified-grounding", action="store_true")
    # E047: membership of every Subject from the learned membership model (e047_membership.py),
    # out-of-fold on TRAIN, fit on all TRAIN for VAL. Only the membership matrix changes; the
    # route metadata that D's A4 component reads (eligible, selector confidence) stays as in v3,
    # so the bank isolates the effect of membership.
    cli.add_argument("--membership-file", type=Path)
    args = cli.parse_args()
    Reader.compact = args.compact
    if args.unified_grounding:
        if args.singular_selector:
            raise SystemExit("--unified-grounding excludes --singular-selector")
        from rcr.proposed import ownership

        ownership.route_rows = lambda samples, cache: {}
        print("grounding: SubjectGrounding membership for every Subject", flush=True)
    if args.singular_selector:
        import e022_grounding

        e022_grounding.install()
    if args.membership_file:
        if args.singular_selector or args.unified_grounding:
            raise SystemExit("--membership-file excludes the other grounding options")
        import dataclasses

        from rcr.proposed import ownership

        table = torch.load(str(args.membership_file), map_location="cpu")
        frozen = ownership.ground_queries

        def learned(samples, cache, *rest, **options):
            result = frozen(samples, cache, *rest, **options)
            for i, sample in enumerate(samples):
                members = table[sample["sample_id"]]["members"]  # KeyError: not covered
                membership = torch.zeros_like(result[i].membership)
                if len(members) != membership.shape[0]:
                    raise ValueError(f"{sample['sample_id']}: Subject count differs")
                for k, chosen in enumerate(members):
                    membership[k, chosen] = 1.0
                result[i] = dataclasses.replace(result[i], membership=membership)
            return result

        ownership.ground_queries = learned
        print("grounding: E047 learned membership for every Subject,", len(table), "queries", flush=True)
    torch.set_num_threads(3)
    configure_determinism()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    cfg["split"] = "train"
    cfg["runtime"] = {"device": "cuda", "deterministic": True}
    for key in (
        "final_dir",
        "detection_cache",
        "crop_cache",
        "scene_cache",
        "native_text_cache",
    ):
        cfg["data"][key] = str(getattr(args, key))
    cache_paths(cfg)
    data = load_rcr_data(args.final_dir)
    public = split_inputs(data, "train")
    labels = {row["sample_id"]: row for row in split_samples(data, "train")}
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    det = cache.detections
    torch.save(
        {
            "image_ids": list(cache.image_ids),
            "offsets": cache.offsets,
            "head_valid": cache.head_valid,
            "boxes": det.boxes,
            "head_boxes": det.head_boxes,
            "image_sizes": det.image_sizes,
        },
        str(args.output / "common.pt"),
    )
    memory = G.receive(args.fifos, cache, DEV)
    stored = cache.scene._load_item
    cache.scene._load_item = lambda index: (
        memory[index] if index in memory else stored(index)
    )
    if args.available_only:
        public = [row for row in public if cache.by_id[row["query_image_id"]] in memory]
    if args.limit:
        public = public[: args.limit]
    val_rows = split_inputs(data, "val")
    if args.val_pipeline or args.singular_selector or args.unified_grounding or args.membership_file:
        tokens = G.memory_tokens(public + (val_rows if args.val_pipeline else []), DEV)
        prompts = all_prompts(args, public + val_rows, cache)
    else:
        tokens = G.memory_tokens(public, DEV)
        prompts = native_prompts(
            args, [t for row in public for t in query_prompts(row)], DEV
        )
    text_index = json.loads((args.plan / "query-text-index.json").read_text())
    gallery_ids = split_image_ids(data, "train")
    image_part, query_part, load = album_groups(
        [labels[r["sample_id"]] for r in public], gallery_ids, args.groups
    )
    print("gallery parts", load, flush=True)
    val_public = {row["sample_id"]: row for row in val_rows}
    val_labels = {row["sample_id"]: row for row in split_samples(data, "val")}
    for path in args.checkpoints:
        checkpoint, digest = load_checkpoint(path)
        model = RCRModel.from_checkpoint(checkpoint, DEV)
        reader = Reader(cache, model, text_index)
        parts, order = [], []
        for group in range(args.groups):
            sub_gallery = [g for g, k in zip(gallery_ids, image_part) if k == group]
            position = {g: k for k, g in enumerate(sub_gallery)}
            sub_index = torch.tensor([cache.by_id[g] for g in sub_gallery])
            chosen = [k for k, g in enumerate(query_part) if g == group]
            for start in range(0, len(chosen), args.chunk):
                index = chosen[start : start + args.chunk]
                batch = [public[k] for k in index]
                out = retrieve_rankings(
                    batch,
                    cache,
                    model,
                    prompts,
                    tokens,
                    DEV,
                    gallery_ids=sub_gallery,
                    description=f"train part {group} {start}",
                    settings=cfg["retrieval"],
                )
                row = reader.read(out, batch, sub_index)
                top = out["coarse_topm"].long()
                full = torch.zeros(top.shape, dtype=torch.bool)
                total = torch.zeros(len(batch))
                for b, sample in enumerate(batch):
                    wanted = [
                        position[p]
                        for p in labels[sample["sample_id"]]["positive_image_ids"]
                        if p in position
                    ]
                    full[b] = torch.isin(top[b], torch.tensor(wanted, dtype=torch.long))
                    total[b] = len(wanted)
                row.update(
                    base=out["base_scores"].float().cpu(),
                    full=full,
                    total=total,
                    part=torch.full((len(batch),), group, dtype=torch.int8),
                    same=labelled(
                        data, [labels[s["sample_id"]] for s in batch], sub_gallery, top
                    )["same"],
                )
                parts.append(row)
                order.extend(index)
                print(
                    path.parent.name, "part", group, "done", start + len(batch),
                    "of", len(chosen), flush=True,
                )  # fmt: skip
        train = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        samples = [labels[public[k]["sample_id"]] for k in order]
        train.update(
            sample_ids=[s["sample_id"] for s in samples],
            cases=[s["case_type"] for s in samples],
            albums=np.asarray(album_components(samples)).tolist(),
        )
        seed = path.parent.name.split("-")[1]
        archive = torch.load(
            str(args.val_archive / f"val-{seed}.pt"),
            map_location="cpu",
            weights_only=True,
        )["output"]
        sub_index = torch.tensor([cache.by_id[g] for g in archive["gallery_ids"]])
        rows = [val_public[q] for q in archive["sample_ids"]]
        parts = []
        for start in range(0, len(rows), 200):
            s = slice(start, start + 200)
            piece = {
                k: archive[k][s]
                for k in ("coarse_topm", "components", "membership", "matched_indices")
            }
            parts.append(reader.read(piece, rows[s], sub_index))
        val = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        val.update(
            base=archive["base_scores"].float(), sample_ids=list(archive["sample_ids"])
        )
        if args.val_pipeline:  # the grounding changed: rank VAL again
            gallery = list(archive["gallery_ids"])
            parts, bases, rankings, tops = [], [], [], []
            for start in range(0, len(rows), args.chunk):
                batch = rows[start : start + args.chunk]
                out = retrieve_rankings(
                    batch, cache, model, prompts, tokens, DEV, gallery_ids=gallery,
                    description=f"val {start}", settings=cfg["retrieval"],
                )  # fmt: skip
                parts.append(reader.read(out, batch, sub_index))
                bases.append(out["base_scores"].float().cpu())
                rankings.append(out["coarse_rankings"].long().cpu())
                tops.append(out["coarse_topm"].long().cpu())
            fresh = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            fresh.update(base=torch.cat(bases), sample_ids=list(archive["sample_ids"]))
            ranking, top = torch.cat(rankings), torch.cat(tops)
            if not torch.equal(top, ranking[:, : top.shape[1]]):
                raise ValueError("the Top-500 is not the head of the coarse ranking")
            fresh.update(
                labelled(
                    data, [val_labels[q] for q in archive["sample_ids"]], gallery, top, ranking
                )
            )
            # Queries whose grounding did not change must reproduce the archive.
            kept = (fresh["refs"] == val["refs"]).all(1) & (fresh["text"] == val["text"])
            gap = (fresh["base"][kept] - val["base"][kept]).abs().max()
            agree = (top[kept] == archive["coarse_topm"].long()[kept]).all(1).float().mean()
            print(
                path.parent.name, "VAL queries with unchanged grounding", int(kept.sum()),
                "of", len(kept), "| max base gap", float(gap), "| same Top-500", float(agree),
                flush=True,
            )  # fmt: skip
            val = fresh
        torch.save(
            {"train": train, "val": val, "checkpoint_sha256": digest},
            str(args.output / f"bank-{seed}.pt"),
        )
        print(path.parent.name, "bank written", flush=True)
        del reader, model
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
