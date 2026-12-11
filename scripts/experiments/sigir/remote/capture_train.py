"""Frozen D pipeline on canonical TRAIN with annotated reference membership.

Runs the production ranking path (coarse order, Top-500, partial Hungarian,
fine identity components) of one D checkpoint on every TRAIN query over the
17,000-image TRAIN gallery. Grounding is replaced by the annotated membership of
the reference image (TRAIN reference ROIs are not cached), so the A4 route is
disabled and the saved score is S_D. Only tensors needed to fit and audit the
conjunction are kept.

Run from the frozen source snapshot:
  python capture_train.py --config ... --final-dir ... --detection-cache ...
      --crop-cache ... --scene-cache ... --native-text-cache <new dir>
      --reuse-native <existing bank> --checkpoint ... --output train-<seed>.pt
"""

import argparse
from pathlib import Path

import torch

from rcr.common.config import load_config
from rcr.common.data import load_rcr_data, split_image_ids, split_inputs, split_samples
from rcr.common.runtime import configure_determinism
from rcr.proposed.cache.build import cache_paths
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.conditions import query_prompts
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.ownership import Ownership
from rcr.proposed.ranking import retrieve_rankings
from rcr.proposed.retrieve import load_checkpoint
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.baseline import native_prompts

KEEP = (
    "coarse_topm",
    "components",
    "base_scores",
    "coverage",
    "matched_identity",
    "complete_support",
)


def annotated_membership(sample, cache, data):
    reference = cache.by_id[sample["query_image_id"]]
    geometry = cache.detections.load_geometry(reference)
    heads = data.gt_head_boxes_by_image.get(sample["query_image_id"], [])
    labels = align_identities(geometry, heads, settings={"head_iou": 0.5})
    membership = torch.zeros(len(sample["subjects"]), len(labels))
    for s, subject in enumerate(sample["subjects"]):
        wanted = set(subject["identity_ids"])
        for k, label in enumerate(labels):
            membership[s, k] = float(label in wanted)
    return membership


def album_groups(samples, gallery_ids, groups):
    """Split the gallery into ``groups`` parts of similar size along album components.

    Albums linked by a query (reference, target, positives) stay together, so
    every query keeps its own albums in its part. Returns the part of each
    gallery image and of each query.
    """
    parent = {}

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    album = lambda image: image.split("_", 1)[0]  # noqa: E731
    for image in gallery_ids:
        parent.setdefault(album(image), album(image))
    for sample in samples:
        linked = sorted(
            {
                album(i)
                for i in (
                    sample["query_image_id"],
                    sample["target_image_id"],
                    *sample["positive_image_ids"],
                )
            }
        )
        for a in linked:
            parent.setdefault(a, a)
        for a in linked[1:]:
            parent[root(a)] = root(linked[0])
    size = {}
    for image in gallery_ids:
        size[root(album(image))] = size.get(root(album(image)), 0) + 1
    load, part = [0] * groups, {}
    for component, count in sorted(size.items(), key=lambda kv: (-kv[1], kv[0])):
        k = min(range(groups), key=lambda g: load[g])
        part[component] = k
        load[k] += count
    images = [part[root(album(image))] for image in gallery_ids]
    queries = [part.get(root(album(s["query_image_id"])), 0) for s in samples]
    return images, queries, load


def pad(tensors, value):
    width = max(t.shape[-1] for t in tensors)
    return torch.cat(
        [
            torch.nn.functional.pad(t, (0, width - t.shape[-1]), value=value)
            for t in tensors
        ]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "final-dir",
        "detection-cache",
        "crop-cache",
        "scene-cache",
        "native-text-cache",
        "reuse-native",
        "checkpoint",
        "config",
        "output",
    ):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--threads", type=int, default=3)
    cli.add_argument("--chunk", type=int, default=400)
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--groups", type=int, default=1)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    configure_determinism()
    device = torch.device(args.device)
    cfg = load_config(args.config)
    cfg["split"] = "train"
    cfg["runtime"] = {"device": str(device), "deterministic": True}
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
    if args.limit:
        public = public[: args.limit]
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)

    def require(gallery, references):
        """Ownership is supplied, so reference ROIs are not read."""
        gallery = torch.as_tensor(gallery, dtype=torch.long)
        cache.crops.require(gallery, "gallery images")
        cache.scene.require(gallery, label="gallery images")
        cache.crops.require(
            torch.as_tensor(sorted(set(references))), "reference images"
        )

    cache.require = require
    texts = [text for row in public for text in query_prompts(row)]
    prompts = native_prompts(args, texts, device)
    checkpoint, digest = load_checkpoint(args.checkpoint)
    model = RCRModel.from_checkpoint(checkpoint, device)
    gallery_ids = split_image_ids(data, "train")
    position = {image: k for k, image in enumerate(gallery_ids)}
    image_part, query_part, load = album_groups(
        [labels[row["sample_id"]] for row in public], gallery_ids, args.groups
    )
    print("gallery parts", load, flush=True)
    parts = {key: [] for key in KEEP}
    members, matched, minimum, positions, order = [], [], [], [], []
    for group in range(args.groups):
        sub_gallery = [g for g, k in zip(gallery_ids, image_part) if k == group]
        to_global = torch.tensor([position[g] for g in sub_gallery])
        chosen = [k for k, g in enumerate(query_part) if g == group]
        for start in range(0, len(chosen), args.chunk):
            index = chosen[start : start + args.chunk]
            batch = [public[k] for k in index]
            ownership = [
                Ownership(
                    annotated_membership(labels[row["sample_id"]], cache, data),
                    "annotated",
                    False,
                )
                for row in batch
            ]
            rows = []
            out = retrieve_rankings(
                batch,
                cache,
                model,
                prompts,
                None,
                device,
                gallery_ids=sub_gallery,
                description=f"train part {group} {start}",
                settings=cfg["retrieval"],
                ownership=ownership,
                collect=rows,
            )
            # Positions refer to the full TRAIN gallery list.
            out["coarse_topm"] = to_global[out["coarse_topm"].long()].int()
            out["query_image_indices"] = to_global[out["query_image_indices"].long()]
            for key in KEEP:
                parts[key].append(out[key].cpu())
            owner = out["membership"].gt(0).any(1)
            keep = owner.float().argsort(dim=1, descending=True, stable=True)[:, :16]
            mask = owner.gather(1, keep)
            member = out["membership"].gather(
                2, keep[:, None].expand(-1, out["membership"].shape[1], -1)
            )
            link = out["matched_indices"].gather(
                2, keep[:, None].expand(-1, out["matched_indices"].shape[1], -1)
            )
            if int(owner.sum(1).max()) > 16:
                raise ValueError("a Subject set has more than 16 reference people")
            members.append((member * mask[:, None]).flatten(0, 1))
            matched.append(
                link.masked_fill(~mask[:, None], -1).flatten(0, 1).to(torch.int16)
            )
            minimum.append(torch.stack([row["minimum"] for row in rows]).cpu())
            positions.append(out["query_image_indices"])
            order.extend(index)
            print(
                "part", group, "done", start + len(batch), "of", len(chosen), flush=True
            )
    public = [public[k] for k in order]
    queries = sum(len(p) for p in parts["base_scores"])
    subjects = max(len(labels[row["sample_id"]]["subjects"]) for row in public)
    top = parts["coarse_topm"][0].shape[1]
    membership = pad(members, 0.0)
    # Chunks may hold fewer Subjects than the split maximum: rebuild [Q, S, K].
    counts = [m.shape[0] // len(p) for m, p in zip(members, parts["base_scores"])]
    rows, offset = [], 0
    for count, part in zip(counts, parts["base_scores"]):
        block = membership[offset : offset + count * len(part)].view(
            len(part), count, -1
        )
        rows.append(torch.nn.functional.pad(block, (0, 0, 0, subjects - count)))
        offset += count * len(part)
    result = {key: torch.cat(value) for key, value in parts.items()}
    result.update(
        sample_ids=[row["sample_id"] for row in public],
        gallery_ids=list(gallery_ids),
        query_image_indices=torch.cat(positions),
        membership=torch.cat(rows),
        matched_indices=pad(matched, -1).view(queries, top, -1),
        minimum_similarity=torch.cat(minimum),
        score_config={"recipe": model.recipe, "calibration": model.calibration},
        checkpoint_sha256=digest,
        ownership="annotated reference membership (head IoU 0.5)",
        gallery_parts=args.groups,
        gallery_part_of_query=[query_part[k] for k in order],
    )
    torch.save(result, args.output)
    print({k: tuple(v.shape) for k, v in result.items() if hasattr(v, "shape")})


if __name__ == "__main__":
    main()
