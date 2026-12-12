"""Frozen evidence: compare compare_candidate_banks, Subject-view and patch values by
public identity.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from rcr.common.protocol import active_seeds
from rcr.whoweave.evidence import (
    load_condition_index,
    load_crop_vectors,
    load_evidence_artifact,
)


def agreement(a: Tensor, b: Tensor) -> dict:
    """Exact numerical agreement for two tensors with the same shape."""
    if a.shape != b.shape:
        return {"shape": [list(a.shape), list(b.shape)], "exact": False}
    equal = a == b
    return {
        "exact": bool(equal.all()),
        "fraction": float(equal.float().mean()) if a.numel() else 1.0,
    }


def gap(a: Tensor, b: Tensor) -> float | None:
    """Maximum absolute FP32 gap, or None for different tensor shapes."""
    if a.shape != b.shape:
        return None
    value = 0.0
    for x, y in zip(a.split(64), b.split(64), strict=True):
        if x.numel():
            value = max(value, float((x.float() - y.float()).abs().max()))
    return value


def compare_candidate_banks(
    cfg: dict, root: str | Path, splits: tuple[str, ...] | list[str]
) -> dict:
    """Compare frozen identity correspondence + Bound Hybrid Context banks by sample
    and gallery identity.
    """
    ev = cfg["evidence"]
    common = load_evidence_artifact(
        Path(ev["candidate_bank_dir"]) / "gallery-geometry.pt"
    )
    old = load_evidence_artifact(root / "gallery-geometry.pt")
    out = {
        "gallery_exact": common["image_ids"] == old["image_ids"],
        "common": {
            k: agreement(common[k], old[k])
            for k in common
            if k not in ("image_ids", "format")
        },
        "runs": {},
    }
    if not out["gallery_exact"]:
        return out  # Global detection indices cannot be compared safely.
    crops = ev.get("comparison", {}).get("crop_vectors_path")
    if crops:
        new_crop, old_crop = (
            load_crop_vectors(cfg),
            load_evidence_artifact(crops),
        )
        out["crop_max_abs"] = {
            k: gap(new_crop[k], old_crop[k]) for k in ("body", "head")
        }
    for seed in active_seeds(cfg):
        new, old = (
            load_evidence_artifact(
                Path(ev["candidate_bank_dir"]) / f"candidate-bank-seed-{seed}.pt"
            ),
            load_evidence_artifact(root / f"candidate-bank-seed-{seed}.pt"),
        )
        for split in splits:
            a, b = new[split], old[split]
            index = {sid: i for i, sid in enumerate(b["sample_ids"])}
            missing = [s for s in a["sample_ids"] if s not in index]
            stats = {
                "query_order_exact": a["sample_ids"] == b["sample_ids"],
                "missing_queries": missing,
            }
            out["runs"][f"{seed}/{split}"] = stats
            if missing:
                continue
            rows = torch.tensor([index[s] for s in a["sample_ids"]])
            stats["top_k"] = agreement(
                a["candidate_image_indices"], b["candidate_image_indices"][rows]
            )
            stats["base_max_abs"] = gap(
                a["correspondence_base_scores"], b["correspondence_base_scores"][rows]
            )
            stats["components_max_abs"] = gap(
                a["correspondence_components"], b["correspondence_components"][rows]
            )
            stats["labels"] = {
                k: agreement(a[k], b[k][rows])
                for k in (
                    "full_positive_mask",
                    "id_positive_mask",
                    "num_full_positives",
                    "tail_full_positive_mask",
                    "tail_id_positive_mask",
                )
                if k in a
            }
            stats["candidate_detection_counts"] = agreement(
                a["candidate_detection_counts"], b["candidate_detection_counts"][rows]
            )
            # Storage width is a capacity, not part of grounded-set semantics.
            for key, padding in (
                ("reference_detection_rows", -1),
                ("reference_subject_indices", -1),
                ("reference_membership_weights", 0),
            ):
                x, y = a[key], b[key][rows]
                width = max(x.shape[1], y.shape[1])
                x, y = (
                    F.pad(x, (0, width - x.shape[1]), value=padding),
                    F.pad(y, (0, width - y.shape[1]), value=padding),
                )
                stats[key] = agreement(x, y)
    return out


def compare_condition_views(
    cfg: dict, root: str | Path, splits: tuple[str, ...] | list[str]
) -> dict:
    """Compare frozen condition views by sample identity."""
    ev = cfg["evidence"]
    a, b = (
        load_evidence_artifact(ev["condition_views_path"])["vectors"],
        load_evidence_artifact(root / "condition-views.pt")["vectors"],
    )
    index = load_condition_index(ev["condition_view_index_path"])[
        "sample_to_encoding_row"
    ]
    old_path = root / "condition-view-index.json"
    old = load_condition_index(old_path)["sample_to_encoding_row"]
    # Select by the canonical split files, never by sample-id spelling.
    wanted = []
    for split in splits:
        wanted.extend(
            (Path(cfg["data"]["final_dir"]) / "splits" / f"{split}.txt")
            .read_text()
            .split()
        )
    ids = [s for s in wanted if index.get(s, -1) >= 0 and old.get(s, -1) >= 0]
    out = {
        "queries": len(ids),
        "missing_fresh": [s for s in wanted if index.get(s, -1) < 0],
        "missing_reference": [s for s in wanted if old.get(s, -1) < 0],
    }
    if ids:
        x, y = a[[index[s] for s in ids]], b[[old[s] for s in ids]]
        cosine = F.cosine_similarity(x.float(), y.float(), dim=-1)
        out.update(
            max_abs=gap(x, y),
            cosine_min=cosine.amin(0).tolist(),
            cosine_mean=cosine.mean(0).tolist(),
        )
    return out


def compare_scene_tokens(
    cfg: dict, root: str | Path, splits: tuple[str, ...] | list[str]
) -> dict:
    """Compare frozen APSI coordinates, basis and geometry."""
    ev = cfg["evidence"]
    a, b = (
        load_evidence_artifact(ev["scene_tokens_path"]),
        load_evidence_artifact(root / "scene-tokens.pt"),
    )
    valid = a["image_to_row"] >= 0
    covered = valid & (b["image_to_row"] >= 0)
    x, y = a["basis"], b["basis"]
    out = {
        "image_coverage": agreement(valid, b["image_to_row"] >= 0),
        "compared_images": int(covered.sum()),
        "missing_reference_images": int((valid & (b["image_to_row"] < 0)).sum()),
        "basis_max_abs": gap(x, y),
    }
    if x.shape == y.shape:
        sign = (x * y).sum(0).sign()
        sign[sign == 0] = 1
        out["basis_sign_aligned_max_abs"] = gap(x, y * sign)
        out["basis_min_principal_cosine"] = float(torch.linalg.svdvals(x.T @ y).min())
        maximum, aligned = 0.0, 0.0
        for rows in covered.nonzero().flatten().split(64):
            z, old = (
                a["coordinates"][a["image_to_row"][rows]],
                b["coordinates"][b["image_to_row"][rows]],
            )
            maximum = max(maximum, gap(z, old))
            aligned = max(aligned, gap(z, old * sign))
        out.update(z_max_abs=maximum, z_sign_aligned_max_abs=aligned)
    old_geometry = (
        ev.get("comparison", {}).get("detection_patch_boxes_path")
        or root / "detection-patch-boxes.pt"
    )
    out["geometry_max_abs"] = gap(
        load_evidence_artifact(ev["detection_patch_boxes_path"])[
            "detection_patch_boxes"
        ],
        load_evidence_artifact(old_geometry)["detection_patch_boxes"],
    )
    return out


def compare(
    part: str, cfg: dict, root: str | Path, splits: tuple[str, ...] | list[str]
) -> dict:
    """Dispatch a frozen-evidence comparison against a reference directory."""
    return {
        "reference": str(root),
        **{
            "candidate-bank": compare_candidate_banks,
            "condition-views": compare_condition_views,
            "scene-tokens": compare_scene_tokens,
        }[part](cfg, root, splits),
    }
