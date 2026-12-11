"""E047 fairness check: v3 (selector fit on TRAIN) against E047 (out-of-fold) on the TRAIN albums the
selector never fit on. The production selector holds out albums with sha256(album) % 5 == 0 (config
holdout_album_modulus 5) for epoch and NULL-offset choice only; on those albums v3 is out-of-sample.
Labels: evaluation only. Usage: python e047_fair.py <run> <mine> <out.json> <variant.pt ...>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))


def main():
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data, split_inputs, split_samples
    from rcr.proposed.cache.build import cache_paths
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.calibration import album, album_bucket

    from capture_train import annotated_membership

    run, mine, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cfg = load_config("configs/proposed.yaml")
    cfg["split"] = "train"
    for key, value in (("final_dir", run / "inputs/dataset/data/final"), ("detection_cache", run / "inputs/cache/detections"),
                       ("crop_cache", mine / "crops-train-val"), ("scene_cache", run / "inputs/scene-rois"),
                       ("native_text_cache", mine / "native-train")):  # fmt: skip
        cfg["data"][key] = str(value)
    cache_paths(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"])
    public = {r["sample_id"]: r for r in split_inputs(data, "train")}
    labels = {r["sample_id"]: r for r in split_samples(data, "train")}
    cache = GalleryCache(**gallery_cache_options(cfg))
    common = torch.load("/dev/shm/rcr-sigir-e022/common.pt", map_location="cpu")
    offsets = common["offsets"].long()
    index_of = {n: k for k, n in enumerate(common["image_ids"])}
    raw = torch.load("/dev/shm/rcr-sigir-e022/bank-0.pt", map_location="cpu", weights_only=False)["train"]
    preds = {"v3": {}}
    for b, sid in enumerate(raw["sample_ids"]):
        S = len(public[sid]["subjects"])
        first = int(offsets[index_of[public[sid]["query_image_id"]]])
        refs, subj = raw["refs"][b].long(), raw["ref_subject"][b].long()
        preds["v3"][sid] = [set((refs[(subj == k) & (refs >= 0)] - first).tolist()) for k in range(S)]
    for path in sys.argv[4:]:
        table = torch.load(path, map_location="cpu")
        preds[Path(path).stem] = {sid: [set(m) for m in table[sid]["members"]] for sid in raw["sample_ids"]}
    stats = defaultdict(lambda: defaultdict(list))
    gold_all = {}
    for sid in raw["sample_ids"]:
        label = labels[sid]
        gold = annotated_membership(label, cache, data)
        S = gold.shape[0]
        gold_sets = [set(torch.nonzero(gold[k] > 0).flatten().tolist()) for k in range(S)]
        if any(len(g) == 0 for g in gold_sets):
            continue
        gold_all[sid] = gold_sets
        bucket = "held-out albums" if album_bucket(album(public[sid]["query_image_id"]), 5) else "fit albums"
        for tag, table in preds.items():
            for k in range(S):
                g, p = gold_sets[k], table[sid][k]
                other = set().union(*[gold_sets[j] for j in range(S) if j != k]) if S > 1 else set()
                size = "1" if len(g) == 1 else "2-3" if len(g) <= 3 else "4+"
                row = (float(p == g), float(len(p & other) > 0))
                for key in (f"{label['case_type']}·{size}", "ALL"):
                    stats[tag][(bucket, key)].append(row)
    report = {tag: {f"{b} | {k}": [round(float(np.mean([r[0] for r in rows])), 4), round(float(np.mean([r[1] for r in rows])), 4), len(rows)]
                    for (b, k), rows in sorted(d.items())} for tag, d in stats.items()}  # fmt: skip
    out_path.write_text(json.dumps(report, indent=1))
    torch.save({"gold": gold_all, "v3": preds["v3"]}, str(out_path.with_suffix(".sets.pt")))
    print("done", flush=True)


if __name__ == "__main__":
    main()
