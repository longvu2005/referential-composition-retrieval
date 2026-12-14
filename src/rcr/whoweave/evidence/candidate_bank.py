"""Build frozen S_init-order banks, caption/count features and learned member sets."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from rcr.common.albums import album_components
from rcr.common.config import load_config
from rcr.common.data import (
    split_image_ids,
    split_inputs,
    split_samples,
)
from rcr.common.protocol import active_seeds
from rcr.evaluation.evaluate import (
    _identity_image_index,
    positive_sets,
    validate_gallery,
    validate_ranking,
)
from rcr.whoweave import bank_schema
from rcr.whoweave.coarse.conditions import query_prompts
from rcr.whoweave.coarse.membership import (
    ReferenceMembershipPredictions,
    load_reference_membership,
)
from rcr.whoweave.coarse.model import CoarseRetrievalModel
from rcr.whoweave.coarse.ranking import retrieve_rankings
from rcr.whoweave.coarse.retrieve import (
    check_checkpoint_inputs,
    check_validation_selection,
    load_checkpoint,
)
from rcr.whoweave.evidence import (
    load_evidence_artifact,
    save_evidence_artifact,
    validate_bank_features,
    validate_splits,
)
from rcr.whoweave.features.encoders import (
    PooledTextCache,
    encode_native_text,
)
from rcr.whoweave.features.store import GalleryCache, gallery_cache_options

if TYPE_CHECKING:
    from rcr.common.data import RCRData


def partition_album_components(
    samples: list[dict], gallery_ids: list[str], groups: int
) -> tuple[list, list, list]:
    """Greedily balance connected album components across TRAIN partitions."""
    if groups < 1:
        raise ValueError(
            "evidence.candidate_bank.train_gallery_partitions must be positive"
        )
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


def candidate_labels(
    data: RCRData,
    samples: list[dict],
    gallery: list,
    top: Tensor,
    ranking: Tensor | None = None,
) -> dict[str, Tensor]:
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
        "full_positive_mask": full.gather(1, top),
        "id_positive_mask": same.gather(1, top),
        "num_full_positives": full.sum(1).float(),
    }
    if ranking is not None:
        tail = ranking[:, top.shape[1] :]
        out.update(
            tail_full_positive_mask=full.gather(1, tail),
            tail_id_positive_mask=same.gather(1, tail),
        )
    return out


def pack_candidate_bank(
    out: dict, samples: list[dict], cache: GalleryCache, width: int
) -> dict[str, Tensor]:
    """Pack Top-K image/person and reference-member evidence into bank tensors."""
    index = torch.tensor([cache.by_id[g] for g in out["gallery_ids"]])
    top = out["shortlist_indices"].long().cpu()
    cand = index[top]
    counts = cache.counts[cand]
    row = {
        "public_subject_counts": torch.tensor(
            [len(s["subjects"]) for s in samples], dtype=torch.int8
        ),
        "candidate_image_indices": cand.int(),
        "candidate_detection_counts": counts.short(),
        # Preserve the bank's FP16 caption round-trip and FP32 count transform.
        "image_features": torch.stack(
            (out["z_caption"].cpu().half().float(), counts.float().log1p()),
            -1,
        ),
        "reference_detection_rows": torch.full(
            (len(samples), width), -1, dtype=torch.int32
        ),
        "reference_subject_indices": torch.full(
            (len(samples), width), -1, dtype=torch.int8
        ),
        "reference_membership_weights": torch.zeros(
            len(samples), width, dtype=torch.float16
        ),
    }
    for b, sample in enumerate(samples):
        membership = out["reference_membership"][b, : len(sample["subjects"])].cpu()
        chosen = membership.gt(0).nonzero()
        if len(chosen) > width:
            raise ValueError(
                "grounded reference count exceeds "
                "evidence.candidate_bank.reference_capacity"
            )
        n = len(chosen)
        first = cache.offsets[cache.by_id[sample["query_image_id"]]]
        row["reference_detection_rows"][b, :n] = (first + chosen[:, 1]).int()
        row["reference_subject_indices"][b, :n] = chosen[:, 0].to(torch.int8)
        row["reference_membership_weights"][b, :n] = membership[
            chosen[:, 0], chosen[:, 1]
        ].half()
    return row


def native_prompts(
    cfg: dict, samples: list[dict], device: str | torch.device
) -> PooledTextCache:
    """Read caption prompts, encoding only missing public texts."""
    prompts = PooledTextCache(cfg["data"]["pooled_text_cache"])
    missing = prompts.missing(t for s in samples for t in query_prompts(s))
    if missing:
        fresh = encode_native_text(
            missing,
            device,
            batch_size=cfg["evidence"]["candidate_bank"]["text_batch_size"],
        )
        prompts = PooledTextCache.from_vectors(
            prompts.texts + missing,
            torch.cat((prompts.vectors, fresh.float())),
            cache_id="evidence-memory",
        )
    return prompts


@torch.inference_mode()
def build_candidate_banks(
    cfg: dict,
    data: RCRData,
    splits: tuple[str, ...] | list[str],
    device: str | torch.device,
) -> None:
    """Build frozen evidence for the requested public query splits."""
    splits = validate_splits(cfg, splits)
    ev = cfg["evidence"]
    params = ev["candidate_bank"]
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    checkpoints = load_coarse_checkpoints(cfg, data, splits, memberships=memberships)
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    public = {s: split_inputs(data, s) for s in splits}
    samples = [row for s in splits for row in public[s]]
    load_reference_membership(samples, cache, memberships)
    prompts = native_prompts(cfg, samples, device)
    common = {
        "image_ids": list(cache.image_ids),
        "offsets": cache.offsets,
        "head_valid": cache.head_valid,
        "boxes": cache.detections.boxes,
        "head_boxes": cache.detections.head_boxes,
        "image_sizes": cache.detections.image_sizes,
    }
    folder = Path(ev["candidate_bank_dir"])
    if (folder / "gallery-geometry.pt").exists():
        old = load_evidence_artifact(folder / "gallery-geometry.pt")
        if old["image_ids"] != common["image_ids"] or any(
            not torch.equal(old[k], common[k]) for k in common if k != "image_ids"
        ):
            raise ValueError("existing bank has different gallery geometry/order")
    save_evidence_artifact(common, folder / "gallery-geometry.pt")
    if (
        Path(ev["crop_vectors_path"]).resolve()
        != (Path(cfg["data"]["crop_cache"]) / "index.pt").resolve()
    ):
        save_evidence_artifact(
            {"body": cache.crops.body, "head": cache.crops.head},
            ev["crop_vectors_path"],
        )
    for seed, (checkpoint, digest) in checkpoints.items():
        check_checkpoint_inputs(checkpoint, cfg, cache, prompts)
        model = CoarseRetrievalModel.from_checkpoint(checkpoint, memberships)
        if model.scoring["shortlist_size"] != params["top_k"]:
            raise ValueError("bank Top-K differs from VAL selection")
        path = folder / f"candidate-bank-seed-{seed}.pt"
        stored = load_evidence_artifact(path) if path.exists() else {}
        for retained in ("train", "val"):
            if retained in stored:
                validate_bank_features(stored[retained])
        if stored and stored["coarse_checkpoint_sha256"] != digest:
            raise ValueError("existing bank uses a different coarse checkpoint")
        for split in splits:
            if split in stored:
                memberships.check_evidence(stored[split], f"retained {split} bank")
                continue
            rows, parts, order = public[split], [], []
            labels = (
                None
                if split == "test"
                else {s["sample_id"]: s for s in split_samples(data, split)}
            )
            gallery = split_image_ids(data, split)
            if split == "train":
                image_part, query_part, _ = partition_album_components(
                    [labels[s["sample_id"]] for s in rows],
                    gallery,
                    params["train_gallery_partitions"],
                )
            else:
                image_part, query_part = [0] * len(gallery), [0] * len(rows)
            partition_report = []
            for group in range(
                params["train_gallery_partitions"] if split == "train" else 1
            ):
                sub = [
                    g for g, p in zip(gallery, image_part, strict=True) if p == group
                ]
                chosen = [i for i, p in enumerate(query_part) if p == group]
                for i in chosen if split == "train" else []:
                    positives = set(labels[rows[i]["sample_id"]]["positive_image_ids"])
                    if missing := positives - set(sub):
                        raise ValueError(
                            f"Full positives outside TRAIN partition: {sorted(missing)}"
                        )
                partition_report.append(
                    {
                        "partition": group,
                        "queries": len(chosen),
                        "gallery_images": len(sub),
                    }
                )
                for start in range(0, len(chosen), params["query_chunk_size"]):
                    batch = [
                        rows[i]
                        for i in chosen[start : start + params["query_chunk_size"]]
                    ]
                    out = retrieve_rankings(
                        batch,
                        cache,
                        model,
                        prompts,
                        device,
                        gallery_ids=sub,
                    )
                    top, ranking = (
                        out["shortlist_indices"].cpu().long(),
                        out["rankings"].cpu().long(),
                    )
                    if not torch.equal(top, ranking[:, : top.shape[1]]):
                        raise ValueError("Top-K is not the head of the coarse ranking")
                    row = pack_candidate_bank(
                        out, batch, cache, params["reference_capacity"]
                    )
                    # Separate public baseline channel. Main d stays two-dimensional.
                    row["initial_z_id"] = out["initial_z_id"].cpu().float()
                    row["reference_image_indices"] = torch.tensor(
                        [cache.by_id[s["query_image_id"]] for s in batch]
                    )
                    if split != "train":
                        index = torch.tensor([cache.by_id[g] for g in sub])
                        row["tail_image_indices"] = index[
                            ranking[:, top.shape[1] :]
                        ].int()
                    if labels is not None:
                        row.update(
                            candidate_labels(
                                data,
                                [labels[s["sample_id"]] for s in batch],
                                sub,
                                top,
                                ranking if split != "train" else None,
                            )
                        )
                    row["query_partition"] = torch.full(
                        (len(batch),), group, dtype=torch.int16
                    )
                    parts.append(row)
                    order.extend(s["sample_id"] for s in batch)
            if not parts:
                raise ValueError(f"no {split} queries")
            # Tiny album parts can have different K; never invent candidates.
            if len({p["candidate_image_indices"].shape[1] for p in parts}) != 1:
                raise ValueError(
                    "album galleries have unequal Top-K widths; "
                    "lower evidence.candidate_bank.top_k"
                )
            stored[split] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            stored[split]["bank_schema"] = bank_schema()
            validate_bank_features(stored[split])
            stored[split]["sample_ids"] = order
            stored[split]["partition_statistics"] = []
            for report in partition_report if labels is not None else []:
                use = stored[split]["query_partition"] == report["partition"]
                full = stored[split]["full_positive_mask"][use]
                stored[split]["partition_statistics"].append(
                    {
                        **report,
                        "shortlist_full_positive_density": float(full.float().mean())
                        if full.numel()
                        else None,
                        "eligible_gallery_full_positive_density": float(
                            stored[split]["num_full_positives"][use].sum()
                        )
                        / max(1, int(use.sum()) * (report["gallery_images"] - 1)),
                        "trainable_lists": int((full.any(1) & ~full.all(1)).sum()),
                        "lists_without_positive": int((~full.any(1)).sum()),
                        "lists_without_negative": int(full.all(1).sum()),
                        "full_positives_outside_partition": 0,
                    }
                )
            stored[split]["gallery_image_indices"] = torch.tensor(
                [cache.by_id[g] for g in gallery]
            )
            if labels is not None:
                stored[split]["case_types"] = [labels[s]["case_type"] for s in order]
                stored[split]["album_components"] = album_components(
                    [labels[s] for s in order]
                ).tolist()
            from rcr.whoweave.evidence import EVIDENCE_FORMAT

            stored[split]["format"] = EVIDENCE_FORMAT
            stored[split]["split"] = split
            stored[split]["seed"] = seed
            stored[split]["membership_sha256"] = memberships.sha256
            stored[split]["coarse_checkpoint_sha256"] = digest
        stored["coarse_checkpoint_sha256"] = digest
        stored["seed"] = seed
        stored["membership_sha256"] = memberships.sha256
        if splits != ["test"]:
            save_evidence_artifact(
                {k: v for k, v in stored.items() if k != "test"}, path
            )
        # Stage-2 fitting must never deserialize held-out bank rows/labels.
        for split in splits:
            split_path = folder / f"candidate-bank-seed-{seed}-{split}.pt"
            if split_path.exists():
                from rcr.common.torch_io import tensor_digest

                if tensor_digest(load_evidence_artifact(split_path)) != tensor_digest(
                    stored[split]
                ):
                    raise ValueError("retained candidate split content changed")
            else:
                save_evidence_artifact(stored[split], split_path)


def load_coarse_checkpoints(
    cfg: dict,
    data: RCRData,
    splits: tuple[str, ...] | list[str],
    *,
    memberships: ReferenceMembershipPredictions | None = None,
) -> dict:
    """Verify all TEST checkpoint bindings before a builder writes any outputs."""
    validate_splits(cfg, splits)

    memberships = memberships or ReferenceMembershipPredictions.from_config(cfg)
    selection_data = data
    if "test" in splits:
        from rcr.common.data import load_rcr_data

        selection_data = load_rcr_data(
            cfg["data"]["final_dir"], cfg["data"]["image_root"], splits=("val",)
        )
    checkpoints = {}
    for seed in active_seeds(cfg):
        path = Path(
            str(cfg["evidence"]["coarse_checkpoint_template"]).format(seed=seed)
        )
        checkpoint, digest = load_checkpoint(path)
        memberships.check_checkpoint(checkpoint)
        if splits:
            selected = path.parent / "selected.yaml"
            if not selected.is_file():
                raise ValueError(
                    "bank requires the coarse stage's validation-selected selected.yaml"
                )
            check_validation_selection(
                load_config(selected), digest, checkpoint["scoring"], selection_data
            )
        checkpoints[seed] = checkpoint, digest
    return checkpoints
