"""E046: why does the selector ground Subjects better than SubjectGrounding? (TRAIN labels only)

Membership of every Subject of every TRAIN query is compared with the annotated identities
of the reference detections (capture_train.annotated_membership), for two groundings:
    v3    bank rcr-sigir-e022: learned selector for singular descriptions (E022), the frozen
          SubjectGrounding otherwise (members capped at 4 in the bank)
    e040  bank rcr-sigir-e040: SubjectGrounding for every Subject (all members kept)
Per (query, Subject): exact set, precision, recall, and role swap (a member of the other
Subject predicted for this one), by case and by the size of the annotated Subject.

Evidence test (single-person Subjects): the raw cosine between the Subject's description
(dataset schema split, native SigLIP 2 text vector) and each reference detection's body and
head crop vectors - the selector's core evidence without its hand-made formula, cues or
regex - picks the annotated person by independent argmax, and, for two-Subject queries, by
exclusive joint decoding (the two Subjects take different people).

Usage: python e046_grounding_diag.py <run> <prior> <mine> <out.json>
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))


def size_bucket(n):
    return "1" if n == 1 else "2-3" if n <= 3 else "4+"


def main():
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data, sample_selection_texts, split_inputs, split_samples
    from rcr.proposed.cache.build import cache_paths
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.nn.encoders import encode_native_text

    from capture_train import annotated_membership

    run, prior, mine, out_path = (Path(p) for p in sys.argv[1:5])
    cfg = load_config("configs/proposed.yaml")
    cfg["split"] = "train"
    for key, value in (
        ("final_dir", run / "inputs/dataset/data/final"),
        ("detection_cache", run / "inputs/cache/detections"),
        ("crop_cache", mine / "crops-train-val"),
        ("scene_cache", run / "inputs/scene-rois"),
        ("native_text_cache", mine / "native-train"),
    ):
        cfg["data"][key] = str(value)
    cache_paths(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"])
    public = {row["sample_id"]: row for row in split_inputs(data, "train")}
    labels = {row["sample_id"]: row for row in split_samples(data, "train")}
    cache = GalleryCache(**gallery_cache_options(cfg))
    crop = torch.load(str(mine / "crops-train-val/index.pt"), map_location="cpu")
    common = torch.load("/dev/shm/rcr-sigir-e022/common.pt", map_location="cpu")
    valid = common["head_valid"].bool()
    body = F.normalize(crop["body"].float(), dim=-1)
    head = torch.where(valid[:, None], F.normalize(crop["head"].float(), dim=-1), body)
    offsets = common["offsets"].long()
    index_of = {name: k for k, name in enumerate(common["image_ids"])}

    banks = {}
    for tag, path, all_key in (("v3", "/dev/shm/rcr-sigir-e022", ""), ("e040", "/dev/shm/rcr-sigir-e040", "_all")):
        raw = torch.load(f"{path}/bank-0.pt", map_location="cpu", weights_only=False)["train"]
        banks[tag] = {
            "where": {s: k for k, s in enumerate(raw["sample_ids"])},
            "refs": raw[f"refs{all_key}"].long(),
            "subject": raw[f"ref_subject{all_key}"].long(),
            "members": raw["members"].long() if "members" in raw else None,
        }

    stats = defaultdict(lambda: defaultdict(list))
    descriptions, evidence_rows = [], []
    for sid, sample in public.items():
        label = labels[sid]
        case = label["case_type"]
        gold = annotated_membership(label, cache, data)  # (S, K) over reference detections
        first = int(offsets[index_of[sample["query_image_id"]]])
        S = gold.shape[0]
        gold_sets = [set(torch.nonzero(gold[k] > 0).flatten().tolist()) for k in range(S)]
        if any(len(g) == 0 for g in gold_sets):
            continue  # an annotated identity not matched to a detection: skip the query
        for tag, bank in banks.items():
            b = bank["where"].get(sid)
            if b is None:
                continue
            refs, subj = bank["refs"][b], bank["subject"][b]
            pred = [set((refs[(subj == k) & (refs >= 0)] - first).tolist()) for k in range(S)]
            for k in range(S):
                g, p = gold_sets[k], pred[k]
                other = set().union(*[gold_sets[j] for j in range(S) if j != k]) if S > 1 else set()
                key = f"{case} | size {size_bucket(len(g))}"
                stats[tag][key].append((
                    float(p == g),
                    len(p & g) / len(p) if p else 0.0,
                    len(p & g) / len(g),
                    float(len(p & other) > 0),
                    float(len(p) == 0),
                ))  # fmt: skip
        texts = sample_selection_texts(sample)
        if all(len(g) == 1 for g in gold_sets) and len(texts) == S:
            evidence_rows.append((sid, case, first, [next(iter(g)) for g in gold_sets], len(descriptions), S,
                                  int(offsets[index_of[sample["query_image_id"]] + 1] - first)))  # fmt: skip
            descriptions.extend(texts)

    print("encoding", len(descriptions), "descriptions", flush=True)
    vectors = F.normalize(encode_native_text(descriptions, torch.device("cpu")).float(), dim=-1)
    evidence = defaultdict(list)
    for sid, case, first, golds, start, S, count in evidence_rows:
        rows = torch.arange(first, first + count)
        text = vectors[start : start + S]  # (S, 768)
        score = 0.8 * (text @ body[rows].T) + 0.2 * (text @ head[rows].T)  # (S, K) body-weighted cosine
        independent = score.argmax(-1).tolist()
        hit_ind = [float(independent[k] == golds[k]) for k in range(S)]
        if S == 2 and count >= 2:
            pair = score[0][:, None] + score[1][None, :]
            pair.fill_diagonal_(float("-inf"))
            j1, j2 = divmod(int(pair.argmax()), count)
            hit_joint = [float(j1 == golds[0]), float(j2 == golds[1])]
        else:
            hit_joint = hit_ind
        for tag, bank in banks.items():
            b = bank["where"].get(sid)
            if b is None:
                continue
            refs, subj = bank["refs"][b], bank["subject"][b]
            for k in range(S):
                p = set((refs[(subj == k) & (refs >= 0)] - first).tolist())
                evidence[(case, tag)].append(float(p == {golds[k]}))
        for k in range(S):
            evidence[(case, "cosine argmax")].append(hit_ind[k])
            evidence[(case, "cosine joint")].append(hit_joint[k])

    report = {"membership": {}, "evidence_single_person": {}}
    for tag, groups in stats.items():
        report["membership"][tag] = {
            key: dict(zip(("exact", "precision", "recall", "role_swap", "empty"),
                          [round(float(np.mean(v)), 4) for v in zip(*rows)]), n=len(rows))  # fmt: skip
            for key, rows in sorted(groups.items())
        }
    for (case, tag), values in sorted(evidence.items()):
        report["evidence_single_person"].setdefault(case, {})[tag] = (round(float(np.mean(values)), 4), len(values))
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
