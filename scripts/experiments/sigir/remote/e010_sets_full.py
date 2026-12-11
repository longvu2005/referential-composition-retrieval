"""E010: deep-set referential conjunction fitted on the full TRAIN pipeline (in memory).

One process on the GPU server, no new files except a small result and model:
  1. TRAIN reference scenes arrive on FIFOs; scene/ROI evidence and Subject
     tokens are built in memory (see capture_train_grounded.py).
  2. For each D checkpoint the production pipeline ranks every TRAIN query on
     album-wise gallery parts with its own grounding, and raw pair evidence
     (reference person x image person: identity similarity, Subject view against
     body and head) is read for every Top-500 candidate. The same reading is
     taken on canonical VAL from the archived D+A4 outputs.
  3. The deep-set conjunction S = S_D + rho(pool_people phi(pair), image scores)
     is cross-fitted by album on TRAIN (selection metric: Top-500 AP against
     S_D) and fitted on all TRAIN queries; canonical VAL is then read for the
     locked candidate, its exchanged-condition test and the image-only ablation.

Usage: see the launch command in HANDOFF.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import capture_train_grounded as G  # noqa: E402
from capture_train import album_groups  # noqa: E402
from fusion_fit2 import load as load_packs  # noqa: E402
from fusion_fit2 import paired_ci, seed_mean, shortlist_ap, summarize  # noqa: E402
from person_fit import SetConjunction, pair_loss  # noqa: E402

from rcr.common.config import load_config  # noqa: E402
from rcr.common.data import (  # noqa: E402
    load_rcr_data,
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
REFS, PEOPLE, FOLDS = 4, 8, 5
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")


class Reader:
    """Raw pair evidence of Top-500 candidates for one D checkpoint."""

    def __init__(self, cache, model, views, text_index):
        crops = cache.crops
        valid = cache.head_valid.bool()
        self.offsets, self.by_id, self.text_index = (
            cache.offsets,
            cache.by_id,
            text_index,
        )
        reps = crop_representation(
            crops.body, crops.head, valid, model.identity_weights
        )
        self.reps = reps.to(DEV)
        body = F.normalize(crops.body.float(), dim=-1)
        head = torch.where(
            valid[:, None], F.normalize(crops.head.float(), dim=-1), body
        )
        self.body, self.head = body.half().to(DEV), head.half().to(DEV)
        self.views = F.normalize(views.float(), dim=-1).to(DEV)

    @torch.inference_mode()
    def read(self, out, public, image_index):
        top = out["coarse_topm"].long()
        queries, m = top.shape
        pairs = torch.zeros(queries, m, REFS, PEOPLE, 4, dtype=torch.float16)
        valid = torch.zeros(queries, m, PEOPLE, dtype=torch.bool)
        reference = torch.zeros(queries, REFS, dtype=torch.bool)
        image = torch.zeros(queries, m, 5)
        components = out["components"].float()
        for b, row in enumerate(public):
            images = image_index[top[b]]
            start = self.offsets[images]
            count = self.offsets[images + 1] - start
            image[b] = torch.cat((components[b], count.float().log1p()[:, None]), -1)
            subjects = len(row["subjects"])
            entry = self.text_index.get(row["sample_id"])
            if subjects not in (1, 2) or entry is None:
                continue
            owner = out["membership"][b, :subjects].gt(0)
            text = (
                entry["pair"]
                if "pair" in entry
                else entry["single"][int(owner[0].sum() > 1)]
            )
            chosen = owner.nonzero()[:REFS]
            if text < 0 or not len(chosen):
                continue
            view = self.views[text][chosen[:, 0].to(DEV)]
            first = int(self.offsets[self.by_id[row["query_image_id"]]])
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
            picked = rows.gather(1, keep)
            good = ok.gather(1, keep)
            mask = good[:, None, :].expand(-1, r, -1)
            a = sim.gather(2, keep[:, None].expand(-1, r, -1))

            def centred(vectors):
                value = torch.einsum("rd,mpd->mrp", view, vectors[picked].float())
                median = (
                    value[mask].median() if bool(mask.any()) else value.new_zeros(())
                )
                return 30.0 * (value - median)

            linked = out["matched_indices"][b][:, chosen[:, 1]].long().to(DEV)
            flag = (keep[:, None, :] == linked[:, :, None]).float()
            block = torch.stack((a, centred(self.body), centred(self.head), flag), -1)
            pairs[b, :, :r, :width] = (block * mask[..., None]).half().cpu()
            valid[b, :, :width] = good.cpu()
            reference[b, :r] = True
        return pairs, valid, reference, image


def fit(train, masks, columns, steps, seed, kind, stats):
    torch.manual_seed(seed)
    model = SetConjunction(columns, 5, use_people=kind == "sets").to(DEV)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    pools = [mask.nonzero().flatten() for mask in masks]
    for _ in range(steps):
        loss = 0.0
        for run, pool in zip(train, pools):
            pick = pool[torch.randperm(len(pool))[:96]]
            term = model(
                run["pairs"][pick].float().to(DEV),
                run["valid"][pick].to(DEV),
                run["reference"][pick].to(DEV),
                stats,
                run["image"][pick].to(DEV),
            )
            loss = loss + pair_loss(
                run["base"][pick].to(DEV) + term, run["full"][pick].to(DEV)
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def score(model, run, stats, exchange=False):
    out = torch.zeros_like(run["base"])
    for start in range(0, len(out), 64):
        s = slice(start, start + 64)
        pairs = run["pairs"][s].float().to(DEV)
        if exchange:  # every person gets the condition evidence of the next person
            pairs[..., 1:3] = pairs[..., 1:3].roll(1, dims=3)
        term = model(
            pairs,
            run["valid"][s].to(DEV),
            run["reference"][s].to(DEV),
            stats,
            run["image"][s].to(DEV),
        )
        out[s] = term.cpu()
    return run["base"] + out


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
        "packs",
        "val-archive",
        "output",
    ):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--fifos", nargs="+", required=True)
    cli.add_argument("--steps", type=int, default=3000)
    cli.add_argument("--chunk", type=int, default=400)
    cli.add_argument("--groups", type=int, default=3)
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--available-only", action="store_true")
    cli.add_argument("--skip-val", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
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
    memory = G.receive(args.fifos, cache, DEV)
    stored = cache.scene._load_item
    cache.scene._load_item = lambda index: (
        memory[index] if index in memory else stored(index)
    )
    if args.available_only:
        public = [row for row in public if cache.by_id[row["query_image_id"]] in memory]
    if args.limit:
        public = public[: args.limit]
    tokens = G.memory_tokens(public, DEV)
    prompts = native_prompts(
        args, [t for row in public for t in query_prompts(row)], DEV
    )
    views = torch.load(args.plan / "views.pt", map_location="cpu")["vectors"]
    text_index = json.loads((args.plan / "query-text-index.json").read_text())
    gallery_ids = split_image_ids(data, "train")
    image_part, query_part, load = album_groups(
        [labels[r["sample_id"]] for r in public], gallery_ids, args.groups
    )
    print("gallery parts", load, flush=True)
    val_public = {row["sample_id"]: row for row in split_inputs(data, "val")}
    train, val, order = [], [], None
    for path in args.checkpoints:
        checkpoint, _ = load_checkpoint(path)
        model = RCRModel.from_checkpoint(checkpoint, DEV)
        reader = Reader(cache, model, views, text_index)
        parts = {
            k: [] for k in ("pairs", "valid", "reference", "image", "base", "full")
        }
        sequence = []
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
                pairs, valid, reference, image = reader.read(out, batch, sub_index)
                top = out["coarse_topm"].long()
                full = torch.zeros(top.shape, dtype=torch.bool)
                for b, row in enumerate(batch):
                    wanted = [
                        position[p]
                        for p in labels[row["sample_id"]]["positive_image_ids"]
                        if p in position
                    ]
                    full[b] = torch.isin(top[b], torch.tensor(wanted, dtype=torch.long))
                for key, value in zip(
                    parts,
                    (
                        pairs,
                        valid,
                        reference,
                        image,
                        out["base_scores"].float().cpu(),
                        full,
                    ),
                ):
                    parts[key].append(value)
                sequence.extend(index)
                print(
                    path.parent.name,
                    "part",
                    group,
                    "done",
                    start + len(batch),
                    "of",
                    len(chosen),
                    flush=True,
                )
        if order is None:
            order = sequence
        assert order == sequence
        train.append({k: torch.cat(v) for k, v in parts.items()})
        if not args.skip_val:
            seed = path.parent.name.split("-")[1]
            archive = torch.load(
                str(args.val_archive / f"val-{seed}.pt"),
                map_location="cpu",
                weights_only=True,
            )["output"]
            sub_index = torch.tensor([cache.by_id[g] for g in archive["gallery_ids"]])
            parts = {k: [] for k in ("pairs", "valid", "reference", "image")}
            rows = [val_public[q] for q in archive["sample_ids"]]
            for start in range(0, len(rows), 200):
                s = slice(start, start + 200)
                piece = {
                    k: archive[k][s]
                    for k in (
                        "coarse_topm",
                        "components",
                        "membership",
                        "matched_indices",
                    )
                }
                for key, value in zip(parts, reader.read(piece, rows[s], sub_index)):
                    parts[key].append(value)
            val.append(
                {
                    **{k: torch.cat(v) for k, v in parts.items()},
                    "base": archive["base_scores"].float(),
                }
            )
            print(path.parent.name, "canonical VAL read", flush=True)
        del reader, model
        torch.cuda.empty_cache()
    samples = [labels[public[k]["sample_id"]] for k in order]
    cases = np.array([s["case_type"] for s in samples])
    albums = album_components(samples)
    # Standardize with TRAIN statistics only.
    flat = torch.cat([r["image"].flatten(0, 1) for r in train])
    mean, std = flat.mean(0), flat.std(0).clamp_min(1e-6)
    for run in (*train, *val):
        run["image"] = (run["image"] - mean) / std
    stats_by = {}
    for columns in ((0, 1, 2), (0, 1, 2, 3)):
        rows = []
        for run in train:
            pair = run["valid"][:, :, None, :] & run["reference"][:, None, :, None]
            rows.append(run["pairs"][pair][:, list(columns)].float())
        flat = torch.cat(rows)
        stats_by[columns] = (flat.mean(0).to(DEV), flat.std(0).clamp_min(1e-6).to(DEV))
    report = {
        "steps": args.steps,
        "train_queries": len(order),
        "people": PEOPLE,
        "references": REFS,
        "arms": {},
    }
    unique = sorted(set(albums.tolist()))
    fold = np.array([unique.index(a) % FOLDS for a in albums])
    arms = {
        "LOCKED: deep set on raw pairs + image scores, no assignment flag": (
            (0, 1, 2),
            "sets",
        ),
        "ablation: image scores only": ((0, 1, 2), "image"),
        "variant: with the assignment flag (TRAIN cross-fit only)": (
            (0, 1, 2, 3),
            "sets",
        ),
    }
    everything = [torch.ones(len(order), dtype=torch.bool) for _ in train]
    packs = None if args.skip_val else load_packs(str(args.packs), "val")
    models = {}
    for name, (columns, kind) in arms.items():
        stats = stats_by[columns]
        gains = np.zeros(len(order))
        for k in range(FOLDS):
            keep, held = torch.tensor(fold != k), torch.tensor(fold == k)
            model = fit(train, [keep, keep], columns, args.steps, 0, kind, stats)
            for run in train:
                new = shortlist_ap(score(model, run, stats)[held], run["full"][held])
                old = shortlist_ap(run["base"][held], run["full"][held])
                gains[fold == k] += (new - old) / len(train)
        entry = {
            "train_crossfit_top500_ap_delta": {
                "all": paired_ci(gains, albums),
                **{c: round(100 * float(gains[cases == c].mean()), 3) for c in CASES},
            }
        }
        print(name, json.dumps(entry), flush=True)
        if packs is not None and not name.startswith("variant"):
            reference = seed_mean(packs, [p["base_locked"] for p in packs])
            pooled, mixed, per_seed = [], [], []
            for seed in (0, 7, 21):
                model = fit(train, everything, columns, args.steps, seed, kind, stats)
                models[f"{name} seed {seed}"] = {
                    k: v.cpu() for k, v in model.state_dict().items()
                }
                pooled.append(
                    seed_mean(packs, [score(model, run, stats) for run in val])
                )
                mixed.append(
                    seed_mean(
                        packs, [score(model, run, stats, exchange=True) for run in val]
                    )
                )
                per_seed.append(summarize(pooled[-1], packs[0]["cases"])["full_map"])
            for tag, rows in (
                ("val", pooled),
                ("val, condition exchanged between people", mixed),
            ):
                mean_q = {k: np.mean([p[k] for p in rows], 0) for k in rows[0]}
                row = summarize(mean_q, packs[0]["cases"])
                for key, label in (
                    ("full_ap", "delta_full"),
                    ("id_r1", "delta_id_r1"),
                    ("same_id_ap", "delta_same_id"),
                ):
                    row[label] = paired_ci(
                        mean_q[key] - reference[key], packs[0]["albums"]
                    )
                for case in CASES:
                    use = packs[0]["cases"] == case
                    row[f"delta_{case}"] = paired_ci(
                        (mean_q["full_ap"] - reference["full_ap"])[use],
                        packs[0]["albums"][use],
                    )
                entry[tag] = row
            entry["val_full_map_by_fit_seed"] = per_seed
            print(name, "VAL", json.dumps(entry["val"]), flush=True)
        report["arms"][name] = entry
        args.output.write_text(json.dumps(report, indent=1))
    torch.save(
        {
            "models": models,
            "image_stats": (mean, std),
            "pair_stats": {str(k): [s.cpu() for s in v] for k, v in stats_by.items()},
        },
        str(args.output.with_suffix(".pt")),
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
