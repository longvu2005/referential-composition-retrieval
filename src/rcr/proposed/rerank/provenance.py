"""Content provenance of the split slices consumed by stage 2.

Storage row numbers for views and patches may change when another split is
appended. Hash their values by query/image identity, independently of that layout.
"""

import json
from pathlib import Path

import torch

from rcr.common.torch_io import tensor_digest
from rcr.proposed.ablation import evidence_class
from rcr.proposed.evidence import load, load_bank_split, validate_splits


def evidence_fingerprint(cfg, splits=("train",)):
    """Hash bank tensors, used crop/view/patch rows and identity projections."""
    splits = validate_splits(cfg, splits)
    ev = cfg["evidence"]
    common = load(Path(ev["bank_dir"]) / "common.pt")
    offsets = common["offsets"].long()
    banks, identities = {}, {}
    candidates, references, sample_ids = [], [], set()
    for seed in cfg["rerank"]["coarse_seeds"]:
        for split in splits:
            raw = load_bank_split(cfg, seed, split)
            banks[f"{seed}/{split}"] = tensor_digest(raw)
            candidates.append(raw["cand"].long().flatten())
            refs = raw["refs_all"].long().flatten()
            references.append(refs[refs >= 0])
            sample_ids.update(raw["sample_ids"])
        weights = load(str(cfg["rerank"]["coarse_checkpoint"]).format(seed=seed))
        identities[str(seed)] = tensor_digest(weights["identity"])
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
        "rows": rows,
    }
    crops = load(ev["crops"])
    views = load(ev["views"])["vectors"]
    index = json.loads(Path(ev["views_index"]).read_text())
    fingerprint = {
        "splits": splits,
        "banks": banks,
        "identity": identities,
        "common": tensor_digest(geometry),
        "crops": tensor_digest({key: crops[key][rows] for key in ("body", "head")}),
        "views": tensor_digest(
            {
                sid: views[index[sid]] if sid in index else None
                for sid in sorted(sample_ids)
            }
        ),
    }
    context = evidence_class(cfg).context_files(cfg)
    if "patches" in context:
        patches = load(context["patches"])
        slots = patches["slot"][candidate_images].long()
        fingerprint["patches"] = tensor_digest(
            {
                "basis": patches["basis"],
                "images": {
                    common["image_ids"][i]: patches["z"][slot] if slot >= 0 else None
                    for i, slot in zip(candidate_images, slots, strict=True)
                },
            }
        )
        fingerprint["geometry"] = tensor_digest(
            load(context["geometry"])["geometry"][candidate_rows]
        )
    if "scene" in context:
        scene = load(context["scene"])
        fingerprint["scene"] = tensor_digest(
            {
                "image_ids": [scene["image_ids"][i] for i in candidate_images],
                "vectors": scene["global_features"][candidate_images],
            }
        )
    return fingerprint
