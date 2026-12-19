"""Frozen APSI evidence provenance: hash consumed values by query and image
identity."""

from __future__ import annotations

from pathlib import Path

import torch

from rcr.common.protocol import active_seeds
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.ablation import reranker_evidence_class
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
from rcr.whoweave.evidence import (
    load_candidate_bank_split,
    load_crop_vectors,
    load_evidence_artifact,
    validate_splits,
)


def evidence_fingerprint(
    cfg: dict, splits: tuple[str, ...] | list[str] = ("train",)
) -> dict:
    """Hash bank tensors, used crop/sentence/patch rows and identity projections."""
    splits = validate_splits(cfg, splits)
    if splits == ["test"]:
        from rcr.whoweave.features.test_inputs import (
            test_input_config,
            verify_test_features,
        )

        cfg = test_input_config(cfg)
        verify_test_features(cfg)
    ev = cfg["evidence"]
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    common = load_evidence_artifact(
        Path(ev["candidate_bank_dir"]) / "gallery-geometry.pt"
    )
    offsets = common["offsets"].long()
    banks, identities = {}, {}
    candidates, references, sample_ids = [], [], set()
    for seed in active_seeds(cfg):
        for split in splits:
            raw = load_candidate_bank_split(cfg, seed, split)
            memberships.check_evidence(raw, f"bank {seed}/{split}")
            banks[f"{seed}/{split}"] = tensor_digest(raw)
            candidates.append(raw["candidate_image_indices"].long().flatten())
            refs = raw["reference_detection_rows"].long().flatten()
            references.append(refs[refs >= 0])
            sample_ids.update(raw["sample_ids"])
        weights = torch.load(
            str(cfg["evidence"]["coarse_checkpoint_template"]).format(seed=seed),
            map_location="cpu",
            weights_only=False,
        )
        memberships.check_checkpoint(weights)
        identities[str(seed)] = tensor_digest(weights["identity_projections"])
    candidate_images = torch.cat(candidates).unique(sorted=True)
    candidate_rows = torch.cat(
        [torch.arange(offsets[i], offsets[i + 1]) for i in candidate_images]
    )
    rows = torch.cat([candidate_rows, *references]).unique(sorted=True)
    images = torch.cat(
        (candidate_images, torch.bucketize(rows, offsets[1:], right=True))
    ).unique(sorted=True)
    geometry = {
        "image_ids": [common["image_ids"][i] for i in images],
        "images": images,
        "offsets": torch.stack((offsets[images], offsets[images + 1]), -1),
        "head_valid": common["head_valid"][rows],
        "candidate_detection_rows": rows,
        "boxes": common["boxes"][rows],
    }
    crops = load_crop_vectors(cfg)
    from rcr.whoweave.evidence.condition_sentences import load_sentences

    vectors, index = load_sentences(cfg)
    memberships.check_evidence(index, "condition sentence index")
    index = index["sample_to_encoding_row"]
    fingerprint = {
        "splits": splits,
        "candidate_banks": banks,
        "identity_projections": identities,
        "gallery_geometry": tensor_digest(geometry),
        "crop_vectors": tensor_digest(
            {key: crops[key][rows] for key in ("body", "head")}
        ),
        "condition_sentences": tensor_digest(
            {
                sid: vectors[index[sid]] if sid in index else None
                for sid in sorted(sample_ids)
            }
        ),
    }
    context = reranker_evidence_class(cfg).context_files(cfg)
    if "scene_tokens" in context:
        patches = load_evidence_artifact(context["scene_tokens"])
        slots = patches["image_to_row"][candidate_images].long()
        fingerprint["scene_tokens"] = tensor_digest(
            {
                "basis": patches["basis"],
                "images": {
                    common["image_ids"][i]: patches["coordinates"][slot]
                    if slot >= 0
                    else None
                    for i, slot in zip(candidate_images, slots, strict=True)
                },
            }
        )
        fingerprint["detection_patch_boxes"] = tensor_digest(
            load_evidence_artifact(context["detection_patch_boxes"])[
                "detection_patch_boxes"
            ][candidate_rows]
        )
    if "image_vectors" in context:
        scene = torch.load(
            context["image_vectors"], map_location="cpu", weights_only=False
        )
        fingerprint["image_vectors"] = tensor_digest(
            {
                "image_ids": [scene["image_ids"][i] for i in candidate_images],
                "vectors": scene["global_features"][candidate_images],
            }
        )
    from rcr.common.io import sha256_file
    from rcr.whoweave.evidence.fitted import phase_path

    fingerprint["role_reader"] = sha256_file(phase_path(cfg, "role-reader"))
    fingerprint["position_reader"] = sha256_file(phase_path(cfg, "position-reader"))
    if cfg["ablation"] in ("refit-views", "without-cross-fitting"):
        fingerprint["role_reader_refit"] = sha256_file(
            phase_path(cfg, "role-reader-refit")
        )
    return fingerprint
