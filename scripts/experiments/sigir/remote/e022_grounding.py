"""E022: one grounding rule for singular Subjects.

The frozen pipeline sends a query to the learned, candidate-relative selector
only when it has exactly two singular Subject descriptions; a query with one
singular description falls back to SubjectGrounding, which scores every
reference person against the background on its own and keeps all people above
its threshold. On TRAIN that fallback keeps the annotated person alone in 30%
of the INDIVIDUAL queries, and its probabilities rank the annotated person at
chance among the people it keeps (E020 diagnosis).

``install`` makes the rule uniform: every singular description (one or two per
query) is decoded by the same selector with the same joint MAP and NULL; a tie
or a NULL keeps the frozen fallback, as the two-description route already does.
No module is retrained and the parser that recognises a singular description
is the production one (``conditions.selectors``).

Run as a script, it measures on TRAIN how often each rule returns the annotated
reference person of a one-description query (labels: diagnosis only).
"""

import dataclasses
import sys
from pathlib import Path

import torch

from rcr.proposed import ownership
from rcr.proposed.conditions import selectors
from rcr.proposed.nn.encoders import encode_native_text

ORIGINAL = ownership.ground_queries


def single_rows(samples, cache):
    """Selector requests of the queries with one singular Subject description."""
    rows = {}
    for i, sample in enumerate(samples):
        parsed = selectors(sample)
        image = cache.by_id[sample["query_image_id"]]
        if parsed is None or len(parsed) != 1 or not int(cache.counts[image]):
            continue
        rows[i] = {
            "image": image,
            "texts": [prompts for prompts, _ in parsed],
            "cues": [cue for _, cue in parsed],
        }
    return rows


def extend_prompts(prompts, samples, cache, device):
    """Add the native vectors of one-description selector prompts, in memory only."""
    wanted = {
        text
        for row in single_rows(samples, cache).values()
        for variants in row["texts"]
        for text in variants
    }
    missing = sorted(t for t in wanted if t not in prompts)
    if missing:
        fresh = encode_native_text(missing, device)
        for text in missing:
            prompts.rows[text] = len(prompts.texts)
            prompts.texts.append(text)
        prompts.vectors = torch.cat((prompts.vectors, fresh.float()))
    print("selector prompts added in memory:", len(missing), flush=True)
    return prompts


def install():
    """Route one-description queries through the selector (see module docstring)."""

    def ground(samples, cache, text_cache, prompts, selector, selector_null, grounding,
               device, **options):  # fmt: skip
        result = ORIGINAL(
            samples, cache, text_cache, prompts, selector, selector_null, grounding,
            device, **options,
        )  # fmt: skip
        rows = single_rows(samples, cache)
        keys = list(rows)
        decoded = ownership.selector_predictions(
            [rows[i] for i in keys], cache, prompts, selector, selector_null, device,
            options.get("selector_batch_size", 128),
        )  # fmt: skip
        for i, (slots, _, tied) in zip(keys, decoded, strict=True):
            if tied or slots[0] < 0:
                continue  # the frozen fallback stays, as on the two-description route
            membership = torch.zeros_like(result[i].membership)
            membership[0, slots[0]] = 1
            result[i] = dataclasses.replace(result[i], membership=membership)
        return result

    ownership.ground_queries = ground


def main():
    """TRAIN diagnosis of both rules on one-description queries."""
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data, split_inputs, split_samples
    from rcr.proposed.cache.build import cache_paths
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.nn.encoders import NativeTextCache
    from rcr.proposed.nn.model import RCRModel
    from rcr.proposed.retrieve import load_checkpoint

    run, prior, mine = (Path(p) for p in sys.argv[1:4])
    device = torch.device("cuda")
    cfg = load_config("configs/proposed.yaml")
    cfg["split"] = "train"
    cfg["runtime"] = {"device": "cuda", "deterministic": True}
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
    public = split_inputs(data, "train")
    labels = {row["sample_id"]: row for row in split_samples(data, "train")}
    cache = GalleryCache(**gallery_cache_options(cfg))
    prompts = extend_prompts(NativeTextCache(mine / "native-train"), public, cache, device)
    rows = single_rows(public, cache)
    keys = list(rows)
    sys.path.insert(0, str(Path(__file__).parent))
    from capture_train import annotated_membership

    for seed in (0, 21):
        checkpoint, _ = load_checkpoint(prior / f"checkpoints/seed-{seed}/best.pt")
        model = RCRModel.from_checkpoint(checkpoint, device)
        decoded = ownership.selector_predictions(
            [rows[i] for i in keys], cache, prompts, model.selector, model.selector_null,
            device, 128,
        )  # fmt: skip
        bank = torch.load(f"/dev/shm/rcr-sigir-e017b/bank-{seed}.pt", map_location="cpu")["train"]
        where = {sample_id: k for k, sample_id in enumerate(bank["sample_ids"])}
        stats = {}
        for i, (slots, confidence, tied) in zip(keys, decoded, strict=True):
            sample = public[i]
            label = labels[sample["sample_id"]]
            gold = annotated_membership(label, cache, data)[0].gt(0).nonzero().flatten().tolist()
            if len(gold) != 1:
                continue
            k = where[sample["sample_id"]]
            first = int(cache.offsets[rows[i]["image"]])
            kept = bank["refs"][k]
            kept_slots = (kept[kept >= 0].long() - first).tolist()
            weight = bank["ref_weight"][k][: len(kept_slots)]
            best = kept_slots[int(weight.argmax())] if kept_slots else -1
            people = min(int(cache.counts[rows[i]["image"]]), 6)
            for key in ((label["case_type"], "all"), (label["case_type"], f"{people} people")):
                row = stats.setdefault(key, [0, 0, 0, 0, 0, 0])
                row[0] += 1
                row[1] += int(slots[0] == gold[0])
                row[2] += int(tied or slots[0] < 0)
                row[3] += int(gold[0] in kept_slots)
                row[4] += int(best == gold[0])
                row[5] += int(kept_slots == gold)
        print(f"D seed {seed}: one-description queries with one annotated person (slot-level labels)")
        print("   case, people in the reference image: n | selector picks the person | tie or NULL |"
              " fallback keeps the person | fallback's most probable is the person | fallback set exact")
        for key in sorted(stats):
            n = stats[key][0]
            print(f"   {key[0]:11s} {key[1]:9s} n={n:5d} | " + " | ".join(f"{v / n:.3f}" for v in stats[key][1:]))


if __name__ == "__main__":
    main()
