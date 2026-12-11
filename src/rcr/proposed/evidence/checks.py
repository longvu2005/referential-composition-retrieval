"""Compare evidence tensors by query and image identity and report numerical
agreement."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.proposed.evidence import load


def agreement(a, b):
    if a.shape != b.shape:
        return {"shape": [list(a.shape), list(b.shape)], "exact": False}
    equal = a == b
    return {
        "exact": bool(equal.all()),
        "fraction": float(equal.float().mean()) if a.numel() else 1.0,
    }


def gap(a, b):
    if a.shape != b.shape:
        return None
    value = 0.0
    for x, y in zip(a.split(64), b.split(64), strict=True):
        if x.numel():
            value = max(value, float((x.float() - y.float()).abs().max()))
    return value


def bank(cfg, root, splits):
    ev = cfg["evidence"]
    common = load(Path(ev["bank_dir"]) / "common.pt")
    old = load(root / "common.pt")
    out = {
        "gallery_exact": common["image_ids"] == old["image_ids"],
        "common": {k: agreement(common[k], old[k]) for k in common if k != "image_ids"},
        "runs": {},
    }
    if not out["gallery_exact"]:
        return out  # Global detection indices cannot be compared safely.
    crops = ev.get("check", {}).get("crops")
    if crops:
        new_crop, old_crop = load(ev["crops"]), load(crops)
        out["crop_max_abs"] = {
            k: gap(new_crop[k], old_crop[k]) for k in ("body", "head")
        }
    for seed in cfg["rerank"]["coarse_seeds"]:
        new, old = (
            load(Path(ev["bank_dir"]) / f"bank-{seed}.pt"),
            load(root / f"bank-{seed}.pt"),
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
            stats["top_k"] = agreement(a["cand"], b["cand"][rows])
            stats["base_max_abs"] = gap(a["base"], b["base"][rows])
            stats["components_max_abs"] = gap(a["components"], b["components"][rows])
            stats["labels"] = {
                k: agreement(a[k], b[k][rows])
                for k in ("full", "same", "total", "tail_full", "tail_same")
                if k in a
            }
            stats["count"] = agreement(a["count"], b["count"][rows])
            # Storage width is a capacity, not part of grounded-set semantics.
            for key, padding in (
                ("refs_all", -1),
                ("ref_subject_all", -1),
                ("ref_weight_all", 0),
            ):
                x, y = a[key], b[key][rows]
                width = max(x.shape[1], y.shape[1])
                x, y = (
                    F.pad(x, (0, width - x.shape[1]), value=padding),
                    F.pad(y, (0, width - y.shape[1]), value=padding),
                )
                stats[key] = agreement(x, y)
    return out


def views(cfg, root, splits):
    ev = cfg["evidence"]
    a, b = load(ev["views"])["vectors"], load(root / "views.pt")["vectors"]
    index = json.loads(Path(ev["views_index"]).read_text())
    old_path = root / "index.json"
    old = json.loads(old_path.read_text())
    # Select by the canonical split files, never by sample-id spelling.
    wanted = []
    for split in splits:
        wanted.extend(
            (Path(ev["final_dir"]) / "splits" / f"{split}.txt").read_text().split()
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


def patches(cfg, root, splits):
    ev = cfg["evidence"]
    a, b = load(ev["patches"]), load(root / "z.pt")
    valid = a["slot"] >= 0
    covered = valid & (b["slot"] >= 0)
    x, y = a["basis"], b["basis"]
    out = {
        "coverage": agreement(valid, b["slot"] >= 0),
        "compared_images": int(covered.sum()),
        "missing_reference_images": int((valid & (b["slot"] < 0)).sum()),
        "basis_max_abs": gap(x, y),
    }
    if x.shape == y.shape:
        sign = (x * y).sum(0).sign()
        sign[sign == 0] = 1
        out["basis_sign_aligned_max_abs"] = gap(x, y * sign)
        out["basis_min_principal_cosine"] = float(torch.linalg.svdvals(x.T @ y).min())
        maximum, aligned = 0.0, 0.0
        for rows in covered.nonzero().flatten().split(64):
            z, old = a["z"][a["slot"][rows]], b["z"][b["slot"][rows]]
            maximum = max(maximum, gap(z, old))
            aligned = max(aligned, gap(z, old * sign))
        out.update(z_max_abs=maximum, z_sign_aligned_max_abs=aligned)
    old_geometry = ev.get("check", {}).get("geometry") or root / "geometry.pt"
    out["geometry_max_abs"] = gap(
        load(ev["geometry"])["geometry"], load(old_geometry)["geometry"]
    )
    return out


def compare(part, cfg, root, splits):
    return {"reference": str(root), **globals()[part](cfg, root, splits)}
