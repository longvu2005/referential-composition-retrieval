"""Compare in-memory reference scene/ROI evidence with stored VAL shards (cosine)."""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.config import load_config
from rcr.common.data import load_rcr_data
from rcr.proposed.cache.build import cache_paths
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options

sys.path.insert(0, str(Path(__file__).parent))
from capture_train_grounded import receive  # noqa: E402

cli = argparse.ArgumentParser()
for flag in ("final-dir", "detection-cache", "crop-cache", "scene-cache", "config"):
    cli.add_argument(f"--{flag}", type=Path, required=True)
cli.add_argument("--fifos", nargs="+", required=True)
args = cli.parse_args()
cfg = load_config(args.config)
cfg["split"] = "val"
cfg["runtime"] = {"device": "cuda", "deterministic": True}
for key in ("final_dir", "detection_cache", "crop_cache", "scene_cache"):
    cfg["data"][key] = str(getattr(args, key))
cfg["data"]["native_text_cache"] = "/nonexistent"
cache_paths(cfg)
cache = GalleryCache(**gallery_cache_options(cfg))
cache.validate_gallery(load_rcr_data(args.final_dir).gallery_ids)
memory = receive(args.fifos, cache, torch.device("cuda"))
rows = []
for index, new in memory.items():
    path = Path(args.scene_cache) / "features" / f"{index}.pt"
    if not path.is_file():
        continue
    old = torch.load(str(path), map_location="cpu", weights_only=True)
    for key in ("roi", "scene"):
        a, b = old[key].float().flatten(0, -2), new[key].float().flatten(0, -2)
        keep = a.norm(dim=-1) > 0
        cos = F.cosine_similarity(a[keep], b[keep], dim=-1)
        rows.append(
            (
                key,
                float(cos.min()),
                float(cos.mean()),
                float((a - b).abs().max()),
                float(a.abs().max()),
            )
        )
    for key in ("roi_mask", "scene_mask", "boxes", "heads", "head_valid"):
        assert torch.equal(old[key], new[key]), key
for key in ("roi", "scene"):
    part = [r for r in rows if r[0] == key]
    print(
        key,
        "images",
        len(part),
        "min cosine %.6f mean cosine %.6f max abs diff %.4f at max magnitude %.1f"
        % (
            min(r[1] for r in part),
            sum(r[2] for r in part) / len(part),
            max(r[3] for r in part),
            max(r[4] for r in part),
        ),
    )
