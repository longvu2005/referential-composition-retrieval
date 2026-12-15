"""Fixed-shortlist Subject–condition and verified target-person exchanges."""

from collections import Counter, defaultdict
from pathlib import Path

import torch

from rcr.common.data import load_rcr_data, split_samples
from rcr.whoweave.coarse.supervision import align_identities
from rcr.whoweave.features.store import GalleryCache, gallery_cache_options
from rcr.whoweave.reader.data import strict_slots
from rcr.whoweave.reader.pairs import pair_records, replace_conditions
from rcr.whoweave.reader.public import verified_pairs
from rcr.whoweave.rerank.evaluate import score_shortlist
from rcr.whoweave.rerank.metrics import per_query_gallery_metrics
from rcr.whoweave.rerank.subset import subset_run


def exchange_hook(targets, kind):
    """Intercept crop cosines and the position lookup just before APSI.

    A detection occurs at most once per query's non-self ranking. The flattened
    candidate indices retain the query owner, even in a mixed scoring batch.
    """
    if kind not in ("crop", "context", "both"):
        raise ValueError("unknown evidence exchange")

    def exchange(module, args):
        cos, pair, ev, run, pick, index, local, owner, rows, text, sub = args
        query = pick[owner]
        perm = torch.arange(len(rows), device=rows.device)
        for q in pick.tolist():
            for left, right in targets.get(q, ()):
                a = (query == q) & (rows == left)
                b = (query == q) & (rows == right)
                if not a.any() and not b.any():
                    continue  # No usable reference member for this query.
                if a.sum() != 1 or b.sum() != 1 or local[a].item() != local[b].item():
                    raise ValueError("exchange requires two detections in one target")
                perm[a], perm[b] = perm[b].clone(), perm[a].clone()
        if kind in ("crop", "both"):
            cos = [v[perm] for v in cos]
        if kind in ("context", "both"):
            # Same candidate and condition. Changing only the position row
            # exchanges both APSI outputs before the partition-dependent gate.
            rows = rows[perm]
        return cos, pair, ev, run, pick, index, local, owner, rows, text, sub

    return exchange


def wrong_person(cfg, ev, model, stats, run, pairs, scores):
    if run["split"] != "val":
        raise PermissionError("wrong-person evidence requires VAL verified pairs")
    data = load_rcr_data(
        cfg["data"]["final_dir"], cfg["data"]["image_root"], splits=("val",), cfg=cfg
    )
    samples = {s["sample_id"]: s for s in split_samples(data, "val")}
    cache = GalleryCache(**gallery_cache_options(cfg))
    ids = {sid: q for q, sid in enumerate(run["sample_ids"])}
    unique = sorted({(p["sample_id"], p["target_image_id"]) for p in pairs})
    targets, excluded, kept = defaultdict(list), Counter(), []
    for sid, image in unique:
        q = ids[sid]
        j = cache.by_id[image]
        candidates = run["candidate_image_indices"][q].tolist()
        if j not in candidates:
            excluded["target_outside_shortlist"] += 1
            continue
        labels = align_identities(
            cache.detections.load_geometry(j),
            data.gt_head_boxes_by_image.get(image, []),
            settings=cfg["supervision"],
        )
        start, end = ev.offsets[j : j + 2].tolist()
        if ev.image_ids[j] != image or len(labels) != end - start:
            raise ValueError("target alignment differs from frozen detections")
        slots, reason = strict_slots(samples[sid], labels)
        if slots is None:
            excluded[reason] += 1
            continue
        targets[q].append(tuple(start + slot for slot in slots))
        kept.append(
            (
                q,
                candidates.index(j),
                {
                    "sample_id": sid,
                    "target_image_id": image,
                    "case": str(run["case_types"][q]),
                    "album": str(run["album_components"][q]),
                },
            )
        )
    for kind in ("context", "crop", "both"):
        if not kept:
            break
        with model.scene_interaction.register_forward_pre_hook(
            exchange_hook(targets, kind)
        ):
            changed = score_shortlist(
                ev, model, stats, run, cfg["rerank"]["evaluate"]["batch_size"]
            )
        for q, j, record in kept:
            record[f"W-{kind}_margin"] = float(scores[q, j] - changed[q, j])
    return {
        "verified_pairs": len(pairs),
        "unique_targets": len(unique),
        "eligible": len(kept),
        "exclusions": dict(excluded),
        "records": [row for _, _, row in kept],
    }


def verified_diagnostics(cfg, ev, model, stats, run, scores, base_ap):
    """Use the reader's pair definition and preserve one T edit per query/pass."""
    if run["split"] != "val":
        raise PermissionError("verified study diagnostics require VAL")
    records, excluded = pair_records(cfg, ev, model, stats, run)
    pairs = verified_pairs(
        Path(cfg["data"]["final_dir"]) / "context_pairs.jsonl",
        "val",
        set(run["sample_ids"]),
    )
    by_pair = {p["pair_id"]: p for p in pairs}
    samples = [
        ev.condition_views.samples[ev.condition_views.by_id[sid]]
        for sid in run["sample_ids"]
    ]
    lookup = {s["sample_id"]: i for i, s in enumerate(samples)}
    pending = defaultdict(list)
    for record in records:
        pending[lookup[record["sample_id"]]].append(record)
    batch = cfg["rerank"]["evaluate"]["batch_size"]
    for start in range(0, len(samples), batch):
        indices = range(start, min(start + batch, len(samples)))
        active = [q for q in indices if q in pending]
        if not active:
            continue
        sub = subset_run(run, indices)
        while active:
            edits = samples[start : start + batch]
            chosen = {q: pending[q].pop(0) for q in active}
            for q, row in chosen.items():
                edits[q - start] = {
                    **samples[q],
                    "final_change": by_pair[row["pair_id"]]["negative_change"],
                }
            other, changed = replace_conditions(cfg, ev, sub, edits)
            values = score_shortlist(other, model, stats, changed, batch)
            ap = per_query_gallery_metrics(sub, values)["full_ap"]
            for q, row in chosen.items():
                row["T_ap_change"] = float(ap[q - start] - base_ap[q])
            active = [q for q in active if pending[q]]
    return {
        "pairs": records,
        "excluded": excluded,
        "W": wrong_person(cfg, ev, model, stats, run, pairs, scores),
    }
