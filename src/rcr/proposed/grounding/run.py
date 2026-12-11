"""Train the learned set membership and ground every query.

TRAIN membership is predicted out of fold (album folds). VAL and TEST use a
model fitted on every annotated TRAIN query. Labels are read for TRAIN only.
``grounding.output`` maps sample IDs to per-Subject member slots and
probabilities, with a report beside it and the full-TRAIN model.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rcr.common.albums import album_components
from rcr.proposed.grounding.model import (
    BINS,
    GEOMETRY,
    SetMembership,
    decode,
    geometry_features,
    membership_loss,
)


def coarse_context(cfg: dict):
    """Dataset and frozen gallery caches from the shared proposed configuration."""
    from rcr.common.data import load_rcr_data
    from rcr.proposed.features.build import cache_paths
    from rcr.proposed.features.store import GalleryCache, gallery_cache_options

    cache_paths(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"])
    return cfg, data, GalleryCache(**gallery_cache_options(cfg))


def annotated_membership(sample, cache, data, head_iou):
    """Annotated Subject x reference-detection membership (TRAIN supervision)."""
    from rcr.proposed.coarse.supervision import align_identities

    reference = cache.by_id[sample["query_image_id"]]
    labels = align_identities(
        cache.detections.load_geometry(reference),
        data.gt_head_boxes_by_image.get(sample["query_image_id"], []),
        settings={"head_iou": head_iou},
    )
    membership = torch.zeros(len(sample["subjects"]), len(labels))
    for s, subject in enumerate(sample["subjects"]):
        wanted = set(subject["identity_ids"])
        for k, label in enumerate(labels):
            membership[s, k] = float(label in wanted)
    return membership


def token_states(texts, path: Path, tokens: int, device):
    """Cache frozen SigLIP 2 states: first tokens - 1 content tokens plus EOS."""
    if path.exists():
        cached = torch.load(str(path), weights_only=False)
        if cached["texts"] == texts:
            return cached
    from rcr.proposed.features.encoders import SIGLIP_EOS_ID, _native_tokenizer_model

    tokenizer, model = _native_tokenizer_model(device)
    ids = tokenizer(texts, add_special_tokens=False, truncation=False, verbose=False)[
        "input_ids"
    ]
    rows, length = [], []
    for line in ids:
        content = line[: tokens - 1]
        rows.append(content + [SIGLIP_EOS_ID] + [0] * (tokens - 1 - len(content)))
        length.append(len(content) + 1)
    states = []
    with torch.inference_mode():
        for batch in torch.tensor(rows).split(64):
            states.append(
                model(input_ids=batch.to(device)).last_hidden_state.half().cpu()
            )
    bank = {"texts": texts, "states": torch.cat(states), "length": torch.tensor(length)}
    torch.save(bank, str(path))
    return bank


def description_vectors(texts, path: Path, device):
    if path.exists():
        cached = torch.load(str(path), weights_only=False)
        if cached["texts"] == texts:
            return cached["vectors"]
    from rcr.proposed.features.encoders import encode_native_text

    vectors = F.normalize(encode_native_text(texts, device).float().cpu(), dim=-1)
    torch.save({"texts": texts, "vectors": vectors}, str(path))
    return vectors


def collate(items, device, token_bank, tokens):
    S = max(it["text"].shape[0] for it in items)
    K = max(it["body"].shape[0] for it in items)
    B = len(items)
    text = torch.zeros(B, S, 768)
    states = torch.zeros(B, S, tokens, 768)
    tmask = torch.zeros(B, S, tokens, dtype=torch.bool)
    body, head = torch.zeros(B, K, 768), torch.zeros(B, K, 768)
    geom = torch.zeros(B, K, GEOMETRY)
    subj = torch.zeros(B, S, dtype=torch.bool)
    det = torch.zeros(B, K, dtype=torch.bool)
    target = torch.zeros(B, K, dtype=torch.long)
    count = torch.zeros(B, S, dtype=torch.long)
    gold = torch.zeros(B, S, K, dtype=torch.bool)
    for b, it in enumerate(items):
        s, k = it["text"].shape[0], it["body"].shape[0]
        text[b, :s], body[b, :k], head[b, :k], geom[b, :k] = (
            it["text"],
            it["body"],
            it["head"],
            it["geom"],
        )
        rows = slice(it["text_start"], it["text_start"] + s)
        states[b, :s] = token_bank["states"][rows].float()
        tmask[b, :s] = torch.arange(tokens)[None] < token_bank["length"][rows][:, None]
        subj[b, :s], det[b, :k] = True, True
        if "gold" in it:
            for kk in range(
                s - 1, -1, -1
            ):  # a detection in two Subjects keeps the first
                target[b, :k][it["gold"][kk]] = 1 + kk
            count[b, :s] = (it["gold"].sum(1) - 1).clamp(0, BINS - 1)
            gold[b, :s, :k] = it["gold"]
    return [
        t.to(device)
        for t in (text, states, tmask, body, head, geom, subj, det, target, count, gold)
    ]


def fit(items, settings, token_bank, device):
    torch.manual_seed(settings["seed"])
    model = SetMembership(settings).to(device)
    match = [p for n, p in model.named_parameters() if n in ("A.weight", "B.weight")]
    rest = [
        p
        for n, p in model.named_parameters()
        if n not in ("A.weight", "B.weight") and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": rest},
            {"params": match, "weight_decay": settings["match_weight_decay"]},
        ],
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
    )
    rng = np.random.default_rng(settings["seed"])
    for epoch in range(settings["epochs"]):
        model.train()
        order = rng.permutation(len(items))
        total, n = 0.0, 0
        for start in range(0, len(order), settings["batch_size"]):
            batch = collate(
                [items[i] for i in order[start : start + settings["batch_size"]]],
                device,
                token_bank,
                settings["tokens"],
            )
            loss, member = membership_loss(model, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, n = total + float(member), n + 1
        print(f"  epoch {epoch + 1} membership loss {total / n:.4f}", flush=True)
    return model.eval()


@torch.no_grad()
def predict(model, items, settings, token_bank, device):
    out = []
    for start in range(0, len(items), 32):
        chunk = items[start : start + 32]
        text, states, tmask, body, head, geom, subj, det, *_ = collate(
            chunk, device, token_bank, settings["tokens"]
        )
        s, prior = model(text, states, tmask, body, head, geom, det)
        prob = model.logits(s, subj).softmax(1)[:, 1:]
        for b, it in enumerate(chunk):
            S, K = it["text"].shape[0], it["body"].shape[0]
            w = (s[b, :S, :K] - model.beta).cpu().double().numpy()
            sets = decode(w, prior[b, :S].cpu().double().numpy())
            out.append(
                {
                    "members": sets,
                    "probability": [
                        [float(prob[b, k, j]) for j in m] for k, m in enumerate(sets)
                    ],
                }
            )
    return out


def _report(result, items, train_ids, cases):
    stats = defaultdict(list)
    for sid in train_ids:
        it = items[sid]
        if "gold" not in it:
            continue
        gold = it["gold"]
        gold_sets = [
            set(torch.nonzero(gold[k]).flatten().tolist()) for k in range(gold.shape[0])
        ]
        for k, (g, p) in enumerate(
            zip(gold_sets, map(set, result[sid]["members"]), strict=True)
        ):
            other = set().union(
                *[gold_sets[j] for j in range(len(gold_sets)) if j != k]
            )
            row = (
                float(p == g),
                len(p & g) / len(p) if p else 0.0,
                len(p & g) / len(g),
                float(len(p & other) > 0),
            )
            size = "1" if len(g) == 1 else "2-3" if len(g) <= 3 else "4+"
            for key in ("ALL", f"{cases[sid]} | size {size}"):
                stats[key].append(row)
    return {
        key: dict(
            zip(
                ("exact", "precision", "recall", "role_swap"),
                [round(float(np.mean(v)), 4) for v in zip(*rows, strict=True)],
                strict=True,
            ),
            n=len(rows),
        )
        for key, rows in sorted(stats.items())
    }


def train_grounding(cfg: dict):
    from rcr.common.data import sample_selection_texts, split_inputs, split_samples

    settings = cfg["grounding"]
    predict_splits = settings["predict_splits"]
    if "train" in predict_splits:
        raise ValueError(
            "grounding.predict_splits cannot include train: "
            "preserve out-of-fold TRAIN membership"
        )
    if len(set(predict_splits)) != len(predict_splits) or set(predict_splits) - {
        "val",
        "test",
    }:
        raise ValueError(
            "grounding.predict_splits must contain distinct val/test splits"
        )
    if "test" in predict_splits and not cfg["evidence"].get("allow_test", False):
        raise PermissionError(
            "TEST is reserved for the final locked evaluation (evidence.allow_test)"
        )
    started = time.time()
    torch.set_num_threads(settings["threads"])
    device = torch.device(settings["device"])
    encoder_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coarse, data, cache = coarse_context(cfg)
    output = Path(settings["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    splits = ["train", *settings["predict_splits"]]
    public = {s: split_inputs(data, s) for s in splits}
    labels = {row["sample_id"]: row for row in split_samples(data, "train")}
    crops = cache.crops
    valid = cache.head_valid.bool()
    body_all = F.normalize(crops.body.float(), dim=-1)
    head_all = torch.where(
        valid[:, None], F.normalize(crops.head.float(), dim=-1), body_all
    )
    det = cache.detections
    items, texts = {}, []
    for split in splits:
        for sample in public[split]:
            S = len(sample["subjects"])
            parts = sample_selection_texts(sample)
            if (
                len(parts) != S
            ):  # no schema split: every Subject reads the whole selection sentence
                parts = [sample["final_desc"]] * S
            image = cache.by_id[sample["query_image_id"]]
            first, last = int(cache.offsets[image]), int(cache.offsets[image + 1])
            rows = torch.arange(first, last)
            geometry = det.load_geometry(image)
            item = {
                "text_start": len(texts),
                "body": body_all[rows],
                "head": head_all[rows],
                "geom": geometry_features(
                    geometry["boxes_pixel"],
                    geometry["head_boxes_pixel"],
                    valid[rows],
                    torch.tensor(geometry["image_size"]),
                )
                if last > first
                else torch.zeros(0, GEOMETRY),
            }
            texts.extend(parts)
            if sample["sample_id"] in labels and last > first:
                gold = annotated_membership(
                    labels[sample["sample_id"]], cache, data, settings["head_iou"]
                ).bool()
                if bool(
                    gold.any(1).all()
                ):  # every annotated identity matched to a detection
                    item["gold"] = gold
            items[sample["sample_id"]] = item
    vectors = description_vectors(
        texts, output.with_name(output.stem + "-descriptions.pt"), encoder_device
    )
    token_bank = token_states(
        texts,
        output.with_name(output.stem + "-tokens.pt"),
        settings["tokens"],
        encoder_device,
    )
    for split in splits:
        for sample in public[split]:
            item = items[sample["sample_id"]]
            item["text"] = vectors[
                item["text_start"] : item["text_start"] + len(sample["subjects"])
            ]
    print(
        f"{len(items)} queries, {len(texts)} descriptions "
        f"({time.time() - started:.0f}s)",
        flush=True,
    )

    train_ids = [s["sample_id"] for s in public["train"]]
    albums = album_components([labels[s] for s in train_ids])
    unique = sorted(set(albums.tolist()))
    fold = {
        sid: unique.index(a) % settings["folds"]
        for sid, a in zip(train_ids, albums, strict=True)
    }
    plan = [
        (
            k,
            [s for s in train_ids if fold[s] != k],
            [s for s in train_ids if fold[s] == k],
        )
        for k in range(settings["folds"])
    ]
    others = [
        s["sample_id"] for split in settings["predict_splits"] for s in public[split]
    ]
    plan.append(("all", train_ids, others))
    result, model = {}, None
    for k, fit_ids, pred_ids in plan:
        fit_items = [items[s] for s in fit_ids if "gold" in items[s]]
        print(
            f"fold {k}: fit on {len(fit_items)} queries, predict {len(pred_ids)}",
            flush=True,
        )
        model = fit(fit_items, settings, token_bank, device)
        for sid, row in zip(
            pred_ids,
            predict(model, [items[s] for s in pred_ids], settings, token_bank, device),
            strict=True,
        ):
            result[sid] = row
    torch.save(result, str(output))
    torch.save(
        {"model": model.state_dict(), "settings": settings},
        str(output.with_name(output.stem + "-model.pt")),
    )
    cases = {s: labels[s]["case_type"] for s in train_ids}
    report = {
        "out_of_fold_train": _report(result, items, train_ids, cases),
        "seconds": round(time.time() - started),
    }
    output.with_name(output.stem + "-report.json").write_text(
        json.dumps(report, indent=1)
    )
    print(json.dumps(report["out_of_fold_train"]["ALL"]), flush=True)
    return result
