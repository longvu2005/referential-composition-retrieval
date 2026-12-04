"""Package only the original train/VAL scene evidence needed by the pilot."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import torch
from prepare_mining import file_hash, read

from rcr.common.data import load_rcr_data, split_image_ids
from rcr.proposed.cache.scene import SceneCache


def pack(repo, prior, output, train=None, val=None, base_scenes=None):
    torch.set_num_threads(2)
    root = prior / "inputs"
    shared = read(root / "shared.pt")
    scene_path = repo / "cache/scene"
    sha256 = file_hash(scene_path / "index.pt")
    if sha256 != shared["scene_index_sha256"]:
        raise ValueError("Local scene cache differs from the frozen pilot")
    cache = SceneCache(scene_path, mmap_shards=True)
    gallery_hash = hashlib.sha256("\n".join(cache.image_ids).encode()).hexdigest()
    if (
        gallery_hash != shared["gallery_digest"]
        or cache.cache_id != shared["scene_cache_id"]
    ):
        raise ValueError("Local scene order or cache identity differs from the pilot")

    data = load_rcr_data(repo / "dataset/data/final")
    scenes = []
    split_counts = {}
    inputs = (
        [("val", "val", val)]
        if val
        else [
            ("train", "train", train or root / "train.pt"),
            ("dev", "val", root / "dev.pt"),
            ("confirm", "val", root / "confirm.pt"),
        ]
    )
    for cohort, split, path in inputs:
        rows = read(path)
        ids = torch.cat(
            [r["target_ids"][(r["assignment"] >= 0).any(1)].long() for r in rows]
        ).unique()
        gallery = set(split_image_ids(data, split))
        if not {cache.image_ids[i] for i in ids.tolist()} <= gallery:
            raise ValueError(f"A scene falls outside the {split} gallery")
        scenes.append(ids)
        split_counts[cohort] = len(ids)
    ids = torch.cat(scenes).unique()
    if base_scenes:
        existing = read(base_scenes)
        if existing["scene_index_sha256"] != sha256:
            raise ValueError(
                "Scene packs cannot be combined across different cache indices"
            )
        ids = ids[~torch.isin(ids, existing["ids"])]
    shape = (len(ids), cache.patch_hw[0] * cache.patch_hw[1], cache.scene_dim)
    values = torch.empty(shape, dtype=torch.float16)
    print(f"Packing {len(ids)} original train/VAL target scenes", flush=True)
    start = perf_counter()

    def load(chunk):
        return torch.stack([cache._load_item(i)["scene"] for i in chunk])

    with ThreadPoolExecutor(max_workers=8) as executor:
        batches = (part.tolist() for part in ids.split(48) if len(part))
        for offset, batch in enumerate(executor.map(load, batches)):
            values[offset * 48 : offset * 48 + len(batch)].copy_(batch)
            if offset % 40 == 39:
                print(f"Packed {(offset + 1) * 48}/{len(ids)} scenes", flush=True)
    tmp = output.with_suffix(".part")
    torch.save(
        dict(
            ids=ids,
            values=values,
            scene_index_sha256=sha256,
            gallery_digest=gallery_hash,
        ),
        tmp,
    )
    tmp.replace(output)
    print(
        json.dumps(
            dict(
                rows=len(ids),
                fold_counts=split_counts,
                gib=output.stat().st_size / 2**30,
                seconds=perf_counter() - start,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "prior", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--base-scenes", type=Path)
    args = parser.parse_args()
    pack(args.repo, args.prior, args.output, args.train, args.val, args.base_scenes)
