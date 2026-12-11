"""Why does the v3 selector separate the two Subjects from bystanders better than E050? Ablate the
frozen production selector (no retraining) on the TRAIN albums it never fit on (sha256 % 5 == 0).

Selector logits = 18 (0.8 cos_body + 0.2 cos_head) + 1.6 cue        (base; cue from the regex parse)
                + MLP([10 cos (2 prompt variants x body/head), absolute geometry (9), cue features (3)])
                + 4 cos(L t, V [body; head])                          (bilinear, rank 48)
decoded jointly over the parsed slots with private NULLs. Variants: full; no cue (cue features set to
0 in the base and the MLP); no MLP calibration; no bilinear; full prompt only (no position-free
variant); base only (cosines + cue, nothing learned); cosine only. Subjects with one annotated person;
a NULL counts as a miss. Also accuracy by the number of people in the image.
Labels: diagnosis only. Usage: python e050_v3_ablate.py <run> <prior> <mine> <out.json>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))


def main():
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data, split_inputs, split_samples
    from rcr.proposed.cache.build import cache_paths
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.calibration import album, album_bucket
    from rcr.proposed.conditions import selectors
    from rcr.proposed.nn.encoders import NativeTextCache, encode_native_text
    from rcr.proposed.nn.model import RCRModel
    from rcr.proposed.nn.selector import baseline_scores, cue_features, joint_decode
    from rcr.proposed.ownership import selector_inputs
    from rcr.proposed.retrieve import load_checkpoint

    from capture_train import annotated_membership

    run, prior, mine, out_path = (Path(p) for p in sys.argv[1:5])
    device = torch.device("cpu")
    torch.set_num_threads(6)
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
    raw = torch.load("/dev/shm/rcr-sigir-e022/bank-0.pt", map_location="cpu", weights_only=False)["train"]
    rows, meta = [], []
    for sid in raw["sample_ids"]:
        sample = public[sid]
        parsed = selectors(sample)
        image = cache.by_id[sample["query_image_id"]]
        if parsed is None or not int(cache.counts[image]):
            continue
        gold = annotated_membership(labels[sid], cache, data).bool()
        if gold.shape[0] != len(parsed):
            continue
        rows.append({"image": image, "texts": [p for p, _ in parsed], "cues": [c for _, c in parsed]})
        meta.append((sid, labels[sid]["case_type"], gold, album_bucket(album(sample["query_image_id"]), 5)))
    prompts = NativeTextCache(mine / "native-train")
    wanted = sorted({t for r in rows for v in r["texts"] for t in v})
    missing = [t for t in wanted if t not in prompts.rows]
    saved = Path("/dev/shm/e050_v3_prompts.pt")
    if missing and saved.exists() and torch.load(str(saved))["texts"] == missing:
        fresh = torch.load(str(saved))["vectors"]
        for t in missing:
            prompts.rows[t] = len(prompts.texts)
            prompts.texts.append(t)
        prompts.vectors = torch.cat((prompts.vectors, fresh.float()))
        missing = []
    if missing:
        fresh = encode_native_text(missing, device)
        torch.save({"texts": missing, "vectors": fresh}, str(saved))
        for t in missing:
            prompts.rows[t] = len(prompts.texts)
            prompts.texts.append(t)
        prompts.vectors = torch.cat((prompts.vectors, fresh.float()))
    print(len(rows), "selector queries;", len(missing), "prompts encoded", flush=True)
    checkpoint, _ = load_checkpoint(prior / "checkpoints/seed-0/best.pt")
    model = RCRModel.from_checkpoint(checkpoint, device)
    sel, null = model.selector.eval(), float(model.selector_null)

    def logits_of(text, visual, geometry, ranks, cues, no_cue=False, no_calib=False, no_bil=False, full_only=False, cos_only=False):
        if full_only:
            text = text[:, :, :1].expand_as(text)
        cosine = torch.einsum("brtd,bpvd->brptv", text, visual)
        body, head = cosine.unbind(-1)
        head = torch.where(geometry[:, None, :, 8, None].bool(), head, body)
        cosine = torch.stack((body, head), -1)
        cue = cue_features(cues, geometry, ranks)
        if no_cue or cos_only:
            cue = torch.zeros_like(cue)
        base = baseline_scores(cosine, cue)
        if cos_only:
            return base
        absolute = geometry[:, None].expand(-1, text.shape[1], -1, -1)
        out = base
        if not no_calib:
            out = out + sel.calibration(torch.cat((cosine.flatten(-2) * 10, absolute, cue), -1)).squeeze(-1)
        if not no_bil and hasattr(sel, "language"):
            language = F.normalize(sel.language(text.mean(-2)), dim=-1)
            vision = F.normalize(sel.vision(visual.flatten(-2)), dim=-1)
            out = out + 4 * torch.einsum("brd,bpd->brp", language, vision)
        return out

    variants = {"full": {}, "no cue": {"no_cue": True}, "no MLP calibration": {"no_calib": True}, "no bilinear": {"no_bil": True},
                "full prompt only": {"full_only": True}, "no cue, no MLP": {"no_cue": True, "no_calib": True},
                "base (cos + cue)": {"no_calib": True, "no_bil": True}, "cosine only": {"cos_only": True}}  # fmt: skip
    hits = {v: defaultdict(list) for v in variants}
    with torch.no_grad():
        for start in range(0, len(rows), 128):
            chunk, info = rows[start : start + 128], meta[start : start + 128]
            inputs, valid, active = selector_inputs(chunk, cache, prompts, device)
            for name, flags in variants.items():
                logits = logits_of(*inputs, **flags)
                choices, _, _ = joint_decode(logits, logits.new_tensor(null), valid, active)
                for i, (sid, case, gold, held) in enumerate(info):
                    people = int(valid[i].sum())
                    size = "2" if people <= 2 else "3-4" if people <= 4 else "5-8" if people <= 8 else "9+"
                    for k in range(gold.shape[0]):
                        if int(gold[k].sum()) != 1:
                            continue
                        ok = float(choices[i, k] >= 0 and bool(gold[k, int(choices[i, k])]))
                        group = "DUAL+REL" if case in ("DUAL", "RELATIONAL") else case
                        bucket = "held-out" if held else "fit"
                        hits[name][f"{bucket} | {group}"].append(ok)
                        if group == "DUAL+REL":
                            hits[name][f"{bucket} | DUAL+REL | people {size}"].append(ok)
    report = {name: {k: [round(float(np.mean(v)), 4), len(v)] for k, v in sorted(d.items())} for name, d in hits.items()}
    out_path.write_text(json.dumps(report, indent=1))
    keys = ["held-out | INDIVIDUAL", "held-out | DUAL+REL", "held-out | DUAL+REL | people 3-4", "held-out | DUAL+REL | people 5-8"]
    for name, d in report.items():
        print(f"{name:22s}", "  ".join(f"{k.replace('held-out | ', '')}: {d.get(k, ['-'])[0]}" for k in keys), flush=True)


if __name__ == "__main__":
    main()
