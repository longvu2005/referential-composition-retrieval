"""Build frozen coarse Top-K banks from D + A4 routes and learned member sets."""

from dataclasses import replace
from pathlib import Path

import torch

from rcr.common.albums import album_components
from rcr.common.config import load_config
from rcr.common.data import (
    split_image_ids,
    split_inputs,
    split_samples,
)
from rcr.evaluation.evaluate import (
    _identity_image_index,
    positive_sets,
    validate_gallery,
    validate_ranking,
)
from rcr.proposed.coarse import ownership
from rcr.proposed.coarse.conditions import query_prompts
from rcr.proposed.coarse.model import RCRModel
from rcr.proposed.coarse.ranking import retrieval_settings, retrieve_rankings
from rcr.proposed.coarse.retrieve import (
    check_checkpoint_inputs,
    check_validation_selection,
    load_checkpoint,
)
from rcr.proposed.evidence import load, save, validate_splits
from rcr.proposed.features.encoders import (
    NativeTextCache,
    QueryTextCache,
    encode_native_text,
)
from rcr.proposed.features.store import GalleryCache, gallery_cache_options


def album_groups(samples, gallery_ids, groups):
    """Greedily balance connected album components across TRAIN partitions."""
    if groups < 1:
        raise ValueError("evidence.bank.groups must be positive")
    components = album_components(
        samples, [*gallery_ids, *[s["query_image_id"] for s in samples]]
    )
    gallery_components = components[: len(gallery_ids)]
    query_components = components[len(gallery_ids) :]
    size = {}
    for a in gallery_components:
        size[a] = size.get(a, 0) + 1
    loads, part = [0] * groups, {}
    for component, count in sorted(size.items(), key=lambda kv: (-kv[1], kv[0])):
        k = min(range(groups), key=lambda g: loads[g])
        part[component] = k
        loads[k] += count
    return (
        [part[a] for a in gallery_components],
        [part.get(a, 0) for a in query_components],
        loads,
    )


def labelled(data, samples, gallery, top, ranking=None):
    """The evaluator's Full and same-identity labels in coarse order."""
    position = {image: k for k, image in enumerate(gallery)}
    gallery_set = validate_gallery(gallery)
    holder = _identity_image_index(
        gallery,
        {
            image: {
                box["identity_id"] for box in data.gt_head_boxes_by_image.get(image, [])
            }
            for image in gallery
        },
    )
    full = torch.zeros(len(samples), len(gallery), dtype=torch.bool)
    same = torch.zeros_like(full)
    for b, sample in enumerate(samples):
        positives, accepted = positive_sets(sample, holder)
        full[b, [position[p] for p in positives]] = True
        same[b, [position[p] for p in accepted]] = True
        indices = top[b].tolist()
        if len(set(indices)) != len(indices) or any(
            i < 0 or i >= len(gallery) for i in indices
        ):
            raise ValueError("Top-K must contain unique valid gallery indices")
        if sample["query_image_id"] in [gallery[i] for i in indices]:
            raise ValueError("Top-K cannot contain the query image")
        if ranking is not None:
            indices = ranking[b].tolist()
            if any(i < 0 or i >= len(gallery) for i in indices):
                raise ValueError("coarse ranking contains an invalid gallery index")
            validate_ranking(
                [gallery[i] for i in indices],
                gallery_set,
                sample["query_image_id"],
                sample["sample_id"],
            )
            if not torch.equal(top[b], ranking[b, : top.shape[1]]):
                raise ValueError("Top-K must be the head of the coarse ranking")
    out = {
        "full": full.gather(1, top),
        "same": same.gather(1, top),
        "total": full.sum(1).float(),
    }
    if ranking is not None:
        tail = ranking[:, top.shape[1] :]
        out.update(tail_full=full.gather(1, tail), tail_same=same.gather(1, tail))
    return out


def learned_owners(samples, cache, model, tokens, prompts, members, device, settings):
    original = ownership.ground_queries(
        samples,
        cache,
        tokens,
        prompts,
        model.selector,
        model.selector_null,
        model.grounding,
        device,
        query_batch_size=settings["query_batch_size"],
        selector_batch_size=settings["selector_batch_size"],
    )
    result = []
    for sample, owner in zip(samples, original, strict=True):
        chosen = members[sample["sample_id"]]["members"]
        matrix = torch.zeros_like(owner.membership)
        if len(chosen) != matrix.shape[0]:
            raise ValueError(f"{sample['sample_id']}: Subject count differs")
        seen = set()
        for s, slots in enumerate(chosen):
            if any(k < 0 or k >= matrix.shape[1] or k in seen for k in slots) or len(
                set(slots)
            ) != len(slots):
                raise ValueError(
                    f"{sample['sample_id']}: invalid or overlapping member slots"
                )
            seen.update(slots)
            matrix[s, slots] = 1.0
        result.append(replace(owner, membership=matrix))
    return result


def read(out, samples, cache, width):
    index = torch.tensor([cache.by_id[g] for g in out["gallery_ids"]])
    top = out["coarse_topm"].long().cpu()
    cand = index[top]
    row = {
        "cand": cand.int(),
        "count": cache.counts[cand].short(),
        "components": out["components"].cpu().half(),
        "base": out["base_scores"].cpu().float(),
        "refs_all": torch.full((len(samples), width), -1, dtype=torch.int32),
        "ref_subject_all": torch.full((len(samples), width), -1, dtype=torch.int8),
        "ref_weight_all": torch.zeros(len(samples), width, dtype=torch.float16),
    }
    for b, sample in enumerate(samples):
        membership = out["membership"][b, : len(sample["subjects"])].cpu()
        chosen = membership.gt(0).nonzero()
        if len(chosen) > width:
            raise ValueError(
                "grounded reference count exceeds evidence.bank.reference_width"
            )
        n = len(chosen)
        first = cache.offsets[cache.by_id[sample["query_image_id"]]]
        row["refs_all"][b, :n] = (first + chosen[:, 1]).int()
        row["ref_subject_all"][b, :n] = chosen[:, 0].to(torch.int8)
        row["ref_weight_all"][b, :n] = membership[chosen[:, 0], chosen[:, 1]].half()
    return row


def reference_scenes(cfg, data, cache, samples, device):
    """Fill missing reference ROIs in memory using the coarse lossless path."""
    from PIL import Image

    from rcr.proposed.evidence.patches import modules
    from rcr.proposed.features.encoders import ImageEncoder
    from rcr.proposed.features.scene import _LetterboxProcessor, scene_regions

    missing = sorted(
        {
            cache.by_id[s["query_image_id"]]
            for s in samples
            if not cache.scene.roi_available[cache.by_id[s["query_image_id"]]]
        }
    )
    if not missing:
        return
    image_cfg = cfg["image_encoder"]
    processor, backbone = modules(cfg, device)
    processor = _LetterboxProcessor(processor, image_cfg["scene_size"])
    encoder = ImageEncoder(backbone).to(device).eval()
    stored, memory = cache.scene._load_item, {}
    batch_size = cfg["evidence"]["bank"]["scene_batch_size"]
    with torch.inference_mode():
        for start in range(0, len(missing), batch_size):
            indices = missing[start : start + batch_size]
            images = []
            for i in indices:
                with Image.open(data.image_path(cache.image_ids[i])) as source:
                    image = source.convert("RGB")
                if image.size != cache.geometry(i)["image_size"]:
                    raise ValueError(f"image size changed for {cache.image_ids[i]}")
                images.append(image)
            patches, globals_, _ = encoder(
                processor(images, "pt")["pixel_values"].to(device)
            )
            for i, patch, global_ in zip(
                indices, patches.float().cpu(), globals_.float().cpu(), strict=True
            ):
                row = scene_regions(patch, cache.geometry(i))
                for key in ("roi", "scene"):
                    row[key] = row[key].to(cache.scene.dtype)
                memory[i] = row
                # Existing image globals must stay bit-for-bit unchanged.
                if not cache.scene.available[i]:
                    cache.scene._global_features[i] = global_
                    cache.scene.available[i] = True
                cache.scene.roi_available[i] = True
    cache.scene._load_item = lambda index: (
        memory[index] if index in memory else stored(index)
    )


def native_prompts(cfg, samples, device):
    prompts = NativeTextCache(cfg["data"]["native_text_cache"])
    missing = prompts.missing(t for s in samples for t in query_prompts(s))
    if missing:
        fresh = encode_native_text(
            missing, device, batch_size=cfg["evidence"]["bank"]["text_batch_size"]
        )
        prompts = NativeTextCache.from_vectors(
            prompts.texts + missing,
            torch.cat((prompts.vectors, fresh.float())),
            cache_id="evidence-memory",
        )
    return prompts


@torch.inference_mode()
def build(cfg, data, splits, device):
    splits = validate_splits(cfg, splits)
    ev, settings = cfg["evidence"], retrieval_settings(cfg["retrieval"])
    params = ev["bank"]
    checkpoints = coarse_checkpoints(cfg, data, splits)
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    members = load(ev.get("membership") or cfg["grounding"]["output"])
    public = {s: split_inputs(data, s) for s in splits}
    samples = [row for s in splits for row in public[s]]
    reference_scenes(cfg, data, cache, samples, device)
    tokens = QueryTextCache(cfg["data"]["text_cache"])
    tokens.validate_samples(samples)
    prompts = native_prompts(cfg, samples, device)
    common = {
        "image_ids": list(cache.image_ids),
        "offsets": cache.offsets,
        "head_valid": cache.head_valid,
        "boxes": cache.detections.boxes,
        "head_boxes": cache.detections.head_boxes,
        "image_sizes": cache.detections.image_sizes,
    }
    folder = Path(ev["bank_dir"])
    if (folder / "common.pt").exists():
        old = load(folder / "common.pt")
        if old["image_ids"] != common["image_ids"] or any(
            not torch.equal(old[k], common[k]) for k in common if k != "image_ids"
        ):
            raise ValueError("existing bank has different gallery geometry/order")
    save(common, folder / "common.pt")
    if (
        Path(ev["crops"]).resolve()
        != (Path(cfg["data"]["crop_cache"]) / "index.pt").resolve()
    ):
        save({"body": cache.crops.body, "head": cache.crops.head}, ev["crops"])
    for seed, (checkpoint, digest) in checkpoints.items():
        check_checkpoint_inputs(checkpoint, cfg, cache, tokens, prompts)
        model = RCRModel.from_checkpoint(checkpoint, device)
        model.recipe = {**model.recipe, "top_m": params["top_k"]}
        path = folder / f"bank-{seed}.pt"
        stored = load(path) if path.exists() else {}
        if stored and stored["checkpoint_sha256"] != digest:
            raise ValueError("existing bank uses a different coarse checkpoint")
        for split in splits:
            rows, parts, order = public[split], [], []
            labels = {s["sample_id"]: s for s in split_samples(data, split)}
            gallery = split_image_ids(data, split)
            if split == "train":
                image_part, query_part, _ = album_groups(
                    [labels[s["sample_id"]] for s in rows], gallery, params["groups"]
                )
            else:
                image_part, query_part = [0] * len(gallery), [0] * len(rows)
            for group in range(params["groups"] if split == "train" else 1):
                sub = [
                    g for g, p in zip(gallery, image_part, strict=True) if p == group
                ]
                chosen = [i for i, p in enumerate(query_part) if p == group]
                for start in range(0, len(chosen), params["chunk_size"]):
                    batch = [
                        rows[i] for i in chosen[start : start + params["chunk_size"]]
                    ]
                    owners = learned_owners(
                        batch, cache, model, tokens, prompts, members, device, settings
                    )
                    out = retrieve_rankings(
                        batch,
                        cache,
                        model,
                        prompts,
                        tokens,
                        device,
                        gallery_ids=sub,
                        ownership=owners,
                        settings=settings,
                        description=f"evidence {split} {seed} {group}",
                    )
                    top, ranking = (
                        out["coarse_topm"].cpu().long(),
                        out["coarse_rankings"].cpu().long(),
                    )
                    if not torch.equal(top, ranking[:, : top.shape[1]]):
                        raise ValueError("Top-K is not the head of the coarse ranking")
                    row = read(out, batch, cache, params["reference_width"])
                    row["query"] = torch.tensor(
                        [cache.by_id[s["query_image_id"]] for s in batch]
                    )
                    if split != "train":
                        index = torch.tensor([cache.by_id[g] for g in sub])
                        row["tail_cand"] = index[ranking[:, top.shape[1] :]].int()
                    row.update(
                        labelled(
                            data,
                            [labels[s["sample_id"]] for s in batch],
                            sub,
                            top,
                            ranking if split != "train" else None,
                        )
                    )
                    parts.append(row)
                    order.extend(s["sample_id"] for s in batch)
            if not parts:
                raise ValueError(f"no {split} queries")
            # Tiny album parts can have different K; never invent candidates.
            if len({p["cand"].shape[1] for p in parts}) != 1:
                raise ValueError(
                    "album galleries have unequal Top-K widths; "
                    "lower evidence.bank.top_k"
                )
            stored[split] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            stored[split]["sample_ids"] = order
            stored[split]["gallery"] = torch.tensor([cache.by_id[g] for g in gallery])
            stored[split]["cases"] = [labels[s]["case_type"] for s in order]
            stored[split]["albums"] = album_components(
                [labels[s] for s in order]
            ).tolist()
        stored["checkpoint_sha256"] = digest
        save(stored, path)
        # Stage-2 fitting must never deserialize held-out bank rows/labels.
        for split in splits:
            save(stored[split], folder / f"bank-{seed}-{split}.pt")


def coarse_checkpoints(cfg, data, splits):
    """Verify all TEST checkpoint bindings before a builder writes any outputs."""
    checkpoints = {}
    for seed in cfg["rerank"]["coarse_seeds"]:
        path = Path(str(cfg["rerank"]["coarse_checkpoint"]).format(seed=seed))
        checkpoint, digest = load_checkpoint(path)
        if "test" in splits:
            selected = path.parent / "selected.yaml"
            if not selected.is_file():
                raise ValueError(
                    "TEST bank requires the coarse stage's validation-selected "
                    "selected.yaml"
                )
            check_validation_selection(
                load_config(selected), digest, checkpoint["recipe"], data
            )
        checkpoints[seed] = checkpoint, digest
    return checkpoints
