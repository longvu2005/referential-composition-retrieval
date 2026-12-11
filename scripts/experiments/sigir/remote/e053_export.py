"""E053 export: person-level grounding supervision for the lab, in the bank's TRAIN query order.

For every TRAIN query of the bank (labels: TRAIN only; VAL gets no labels): the Subject description
vectors (dataset schema split of the selection sentence, frozen SigLIP 2, E047 order), the global crop
rows of the reference image's detections, and the annotated membership (S x K) when every annotated
identity aligns to a detection. Padded tensors, so the lab can gather any batch on the GPU.

Usage: python e053_export.py <run> <mine> <bank_dir> <out.pt>
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))


def main():
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data, sample_selection_texts, split_inputs, split_samples
    from rcr.proposed.cache.build import cache_paths
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options

    from capture_train import annotated_membership

    run, mine, bank_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    cfg = load_config("configs/proposed.yaml")
    cfg["split"] = "train"
    for key, value in (("final_dir", run / "inputs/dataset/data/final"), ("detection_cache", run / "inputs/cache/detections"),
                       ("crop_cache", mine / "crops-train-val"), ("scene_cache", run / "inputs/scene-rois"),
                       ("native_text_cache", mine / "native-train")):  # fmt: skip
        cfg["data"][key] = str(value)
    cache_paths(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"])
    public = {r["sample_id"]: r for split in ("train", "val") for r in split_inputs(data, split)}
    labels = {r["sample_id"]: r for r in split_samples(data, "train")}
    cache = GalleryCache(**gallery_cache_options(cfg))
    common = torch.load(str(bank_dir / "common.pt"), map_location="cpu", weights_only=False)
    offsets = common["offsets"].long()
    index_of = {n: k for k, n in enumerate(common["image_ids"])}
    bank = torch.load(str(bank_dir / "bank-0.pt"), map_location="cpu", weights_only=False)
    train_ids, val_ids = list(bank["train"]["sample_ids"]), list(bank["val"]["sample_ids"])
    described = torch.load(str(mine / "e047/descriptions.pt"))
    texts, vectors = described["texts"], described["vectors"]
    start, check = {}, []
    for sid in train_ids + val_ids:
        sample = public[sid]
        S = len(sample["subjects"])
        parts = sample_selection_texts(sample)
        if len(parts) != S:
            parts = [sample["final_desc"]] * S
        start[sid] = len(check)
        check.extend(parts)
    if check != texts:
        raise SystemExit("description order differs from E047")
    Q = len(train_ids)
    counts = [int(offsets[index_of[public[s]["query_image_id"]] + 1] - offsets[index_of[public[s]["query_image_id"]]]) for s in train_ids]
    K = max(counts)
    first = torch.zeros(Q, dtype=torch.long)
    count = torch.zeros(Q, dtype=torch.long)
    desc = torch.zeros(Q, 2, 768, dtype=torch.float16)
    subjects = torch.zeros(Q, 2, dtype=torch.bool)
    gold = torch.zeros(Q, 2, K, dtype=torch.bool)
    usable = torch.zeros(Q, dtype=torch.bool)
    for q, sid in enumerate(train_ids):
        sample = public[sid]
        S = len(sample["subjects"])
        image = index_of[sample["query_image_id"]]
        first[q], count[q] = int(offsets[image]), counts[q]
        if S > 2 or counts[q] == 0:
            continue
        desc[q, :S] = vectors[start[sid] : start[sid] + S].half()
        subjects[q, :S] = True
        g = annotated_membership(labels[sid], cache, data).bool()
        if g.shape[1] != counts[q]:
            raise SystemExit(f"{sid}: annotation has {g.shape[1]} detections, bank {counts[q]}")
        if bool(g.any(1).all()):
            gold[q, :S, : counts[q]] = g
            usable[q] = True
    torch.save({"sample_ids": train_ids, "first": first, "count": count, "desc": desc, "subjects": subjects,
                "gold": gold, "usable": usable, "width": K}, str(out))  # fmt: skip
    print(f"exported {Q} TRAIN queries, {int(usable.sum())} with full annotation, width {K}", flush=True)


if __name__ == "__main__":
    main()
