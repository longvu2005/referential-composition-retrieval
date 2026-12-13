"""ReferenceSetGrounder M: album-OOF TRAIN prediction and full-TRAIN public VAL/TEST
prediction."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module

from rcr.common.albums import album_components
from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import (
    pipeline_seed,
    selection_key,
    test_access_scope,
    validation_epochs,
)
from rcr.common.provenance import (
    artifact_provenance,
    config_digest,
    record_artifact,
    source_digest,
)
from rcr.common.runtime import isolated_evaluation, numerical_runtime, seed_everything
from rcr.common.torch_io import (
    epoch_checkpoint,
    resume_epoch,
    save_torch,
    tensor_digest,
)
from rcr.common.tracking import Tracker, gpu_metrics, optimizer_metrics
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
from rcr.whoweave.grounding.model import (
    BINS,
    GEOMETRY,
    ReferenceSetGrounder,
    decode_member_sets,
    geometry_features,
    membership_loss,
)

if TYPE_CHECKING:
    from rcr.common.data import RCRData
    from rcr.whoweave.features.store import GalleryCache


def load_grounding_inputs(cfg: dict) -> tuple[dict, RCRData, GalleryCache]:
    """Dataset and frozen gallery caches from the shared whoweave configuration."""
    from rcr.common.data import load_rcr_data
    from rcr.whoweave.features.build import cache_paths
    from rcr.whoweave.features.store import GalleryCache, gallery_cache_options

    cache_paths(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"])
    return cfg, data, GalleryCache(**gallery_cache_options(cfg))


def alignment_supervision(sample, slot_labels):
    """Detection-count targets and identity coverage are distinct quantities."""
    wanted = [set(map(str, subject["identity_ids"])) for subject in sample["subjects"]]
    labels = [None if label is None else str(label) for label in slot_labels]
    gold = torch.tensor(
        [[label in group for label in labels] for group in wanted], dtype=torch.bool
    )
    gold = gold.reshape(len(wanted), len(labels))
    detected = [group & set(labels) for group in wanted]
    return gold, {
        "wanted_ids": [sorted(g) for g in wanted],
        "slot_labels": labels,
        "detected_ids": [sorted(g) for g in detected],
        "each_subject_has_aligned_detection": bool(gold.any(1).all()),
        "all_identities_aligned": all(
            g == d for g, d in zip(wanted, detected, strict=True)
        ),
        "gt_identity_count": sum(map(len, wanted)),
        "aligned_identity_count": sum(map(len, detected)),
    }


def annotated_supervision(sample, cache, data, settings):
    from rcr.whoweave.coarse.supervision import align_identities

    reference = cache.by_id[sample["query_image_id"]]
    labels = align_identities(
        cache.detections.load_geometry(reference),
        data.gt_head_boxes_by_image.get(sample["query_image_id"], []),
        settings=settings,
    )
    return alignment_supervision(sample, labels)


def annotated_membership(sample, cache, data, settings):
    """Aligned detection membership, never the annotated identity count."""
    return annotated_supervision(sample, cache, data, settings)[0].float()


def cache_description_token_states(
    texts: list[str], path: Path, tokens: int, device: str | torch.device
) -> dict:
    """Cache frozen SigLIP 2 states: first tokens - 1 content tokens plus EOS."""
    from rcr.whoweave.features.encoders import SIGLIP_REVISION

    policy = {"revision": SIGLIP_REVISION, "token_length": tokens, "dtype": "float16"}
    if path.exists():
        cached = torch.load(str(path), weights_only=False)
        if cached["texts"] == texts and cached.get("policy") == policy:
            return cached
        raise ValueError("description token cache provenance differs")
    from rcr.whoweave.features.encoders import SIGLIP_EOS_ID, _native_tokenizer_model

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
    bank = {
        "policy": policy,
        "texts": texts,
        "states": torch.cat(states),
        "token_lengths": torch.tensor(length),
    }
    torch.save(bank, str(path))
    return bank


def cache_description_vectors(
    texts: list[str], path: Path, device: str | torch.device
) -> Tensor:
    """Frozen normalized description vectors [descriptions, 768]."""
    from rcr.whoweave.features.encoders import NATIVE_TEXT_POLICY

    if path.exists():
        cached = torch.load(str(path), weights_only=False)
        if cached["texts"] == texts and cached.get("policy") == NATIVE_TEXT_POLICY:
            return cached["vectors"]
        raise ValueError("description vector cache provenance differs")
    from rcr.whoweave.features.encoders import encode_native_text

    vectors = F.normalize(encode_native_text(texts, device).float().cpu(), dim=-1)
    torch.save(
        {"texts": texts, "vectors": vectors, "policy": NATIVE_TEXT_POLICY}, str(path)
    )
    return vectors


def collate_grounding_queries(
    items: list[dict], device: str | torch.device, token_bank: dict, tokens: int
) -> list[Tensor]:
    """Pad grounding queries into text [B,S,768] and people [B,K,768]."""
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
        tmask[b, :s] = (
            torch.arange(tokens)[None] < token_bank["token_lengths"][rows][:, None]
        )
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


def fit_grounder(
    items: list[dict],
    settings: dict,
    token_bank: dict,
    device: str | torch.device,
    *,
    seed: int,
    output: Path | None = None,
    signature: str = "",
    validate=None,
    checkpoint_metadata: dict | None = None,
    tracker: Tracker | None = None,
    namespace: str = "full",
    arm: str | None = None,
) -> ReferenceSetGrounder:
    """Fit ReferenceSetGrounder on the provided TRAIN queries only."""
    from rcr.common.protocol import require_training

    require_training()
    if arm is not None:
        signature = tensor_digest({"caller_signature": signature, "grounding_arm": arm})
    seed_everything(seed)
    from rcr.whoweave.grounding.ablation import build_grounder

    model = build_grounder(settings, arm).to(device)
    match = [
        p
        for n, p in model.named_parameters()
        if n in ("description_projection.weight", "detection_projection.weight")
    ]
    rest = [
        p
        for n, p in model.named_parameters()
        if n not in ("description_projection.weight", "detection_projection.weight")
        and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": rest},
            {"params": match, "weight_decay": settings["matching_weight_decay"]},
        ],
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
    )
    rng = np.random.default_rng(seed)
    first, history, table = 0, [], []
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        if (output / "last.pt").exists():
            saved = resume_epoch(
                output / "last.pt", signature, model, optimizer, generators=(rng,)
            )
            first, history, table = (
                saved["epoch"],
                saved["history"],
                saved["selection_table"],
            )
            if tracker is not None:
                tracker.check_resume(saved.get("tracking"))
            # Recover publication interrupted after last.pt but before the snapshot/log.
            snapshot = output / f"epoch-{first}.pt"
            if first in settings["validation_epochs"] and not snapshot.exists():
                save_torch(saved, snapshot)
            write_json(output / "history.json", history)
            write_json(output / "selection.json", table)
    for epoch in range(first, settings["epochs"]):
        started, diagnostics = time.perf_counter(), []
        model.train()
        order = rng.permutation(len(items))
        total, n = 0.0, 0
        for start in range(0, len(order), settings["batch_size"]):
            batch = collate_grounding_queries(
                [items[i] for i in order[start : start + settings["batch_size"]]],
                device,
                token_bank,
                settings["token_length"],
            )
            terms = {}
            loss, member = membership_loss(model, batch, terms=terms)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, n = total + float(member), n + 1
            if tracker is not None:
                diagnostic = {
                    **terms,
                    **optimizer_metrics(optimizer, model.parameters()),
                }
                diagnostics.append(diagnostic)
                step = (
                    epoch
                    * (
                        (len(items) + settings["batch_size"] - 1)
                        // settings["batch_size"]
                    )
                    + n
                )
                tracker.step(
                    step, {**diagnostic, **gpu_metrics(device)}, namespace=namespace
                )
        history.append({"epoch": epoch + 1, "membership_loss": total / n})
        train_seconds = time.perf_counter() - started
        val_seconds, metrics = 0.0, {}
        if validate is not None and epoch + 1 in settings["validation_epochs"]:
            val_started = time.perf_counter()
            with isolated_evaluation(model, rng):
                metrics = validate(model)
            table.append({"epoch": epoch + 1, **metrics})
            val_seconds = time.perf_counter() - val_started
        if tracker is not None:
            tracker.epoch(
                epoch + 1,
                {
                    **{
                        f"train/{key}": sum(row[key] for row in diagnostics) / n
                        for key in diagnostics[0]
                    },
                    "time/train_seconds": train_seconds,
                    "time/validation_seconds": val_seconds,
                    **gpu_metrics(device),
                    **{f"val/{k}": v for k, v in metrics.items()},
                    **(
                        {
                            "selection/aligned_subject_mean_f1": metrics[
                                "aligned_subject_mean_f1"
                            ]
                        }
                        if metrics
                        else {}
                    ),
                },
                namespace=namespace,
            )
        if output is not None:
            saved = epoch_checkpoint(
                model,
                optimizer,
                epoch + 1,
                signature,
                generators=(rng,),
                seed=seed,
                history=history,
                selection_table=table,
                steps=(epoch + 1) * n,
                settings=settings,
                grounding_arm=arm,
                provenance=checkpoint_metadata or {},
                tracking=tracker.state_dict() if tracker is not None else None,
            )
            save_torch(saved, output / "last.pt")
            if epoch + 1 in settings["validation_epochs"]:
                save_torch(saved, output / f"epoch-{epoch + 1}.pt")
            write_json(output / "history.json", history)
            write_json(output / "selection.json", table)
        print(f"  epoch {epoch + 1} membership loss {total / n:.4f}", flush=True)
    return model.eval()


@torch.no_grad()
def predict_member_sets(
    model: Module,
    items: list[dict],
    settings: dict,
    token_bank: dict,
    device: str | torch.device,
) -> list[dict]:
    """Decode exclusive member sets from public reference inputs."""
    out = []
    for start in range(0, len(items), 32):
        chunk = items[start : start + 32]
        text, states, tmask, body, head, geom, subj, det, *_ = (
            collate_grounding_queries(
                chunk, device, token_bank, settings["token_length"]
            )
        )
        s, prior = model(text, states, tmask, body, head, geom, det)
        prob = model.logits(s, subj).softmax(1)[:, 1:]
        for b, it in enumerate(chunk):
            S, K = it["text"].shape[0], it["body"].shape[0]
            w = (s[b, :S, :K] - model.background_logit).cpu().double().numpy()
            if model.use_count:
                sets = decode_member_sets(w, prior[b, :S].cpu().double().numpy())
            else:
                from rcr.whoweave.grounding.model import decode_without_count

                sets = decode_without_count(w)
            out.append(
                {
                    "member_detection_indices": sets,
                    "member_probabilities": [
                        [float(prob[b, k, j]) for j in m] for k, m in enumerate(sets)
                    ],
                }
            )
    return out


def _report(result, items, query_ids, cases):
    """Detector coverage and model errors with explicit all-query denominators."""
    buckets = defaultdict(list)
    for sid in query_ids:
        item = items[sid]
        if "alignment" not in item:
            continue
        alignment = item["alignment"]
        gold = item["report_gold"]
        predictions = list(map(set, result[sid]["member_detection_indices"]))
        wanted = alignment["wanted_ids"]
        labels = alignment["slot_labels"]
        truth = [set(row.nonzero().flatten().tolist()) for row in gold]
        for k, (g, p) in enumerate(zip(truth, predictions, strict=True)):
            other = set().union(*(truth[j] for j in range(len(truth)) if j != k))
            recovered = {labels[i] for i in p} & set(wanted[k])
            f1 = 2 * len(p & g) / max(1, len(p) + len(g))
            row = {
                "f1": f1,
                "exact": float(p == g),
                "eligible": alignment["each_subject_has_aligned_detection"],
                "full": alignment["all_identities_aligned"],
                "has_alignment": bool(g),
                "aligned_ids": len(alignment["detected_ids"][k]),
                "gt_ids": len(wanted[k]),
                "recovered_ids": len(recovered),
                "cross": bool(p & other),
                "few_detections": len(labels) < len(wanted),
            }
            size = str(len(wanted[k])) if len(wanted[k]) <= 3 else "4+"
            for key in ("ALL", f"{cases[sid]} | GT size {size}"):
                buckets[key].append((sid, row))
    out = {}
    for key, values in sorted(buckets.items()):
        rows = [row for _, row in values]
        query = {sid: row for sid, row in values}
        eligible = [r for r in rows if r["eligible"]]
        full = [r for r in rows if r["full"]]

        def mean(rs, field):
            return sum(float(r[field]) for r in rs) / len(rs) if rs else None

        out[key] = {
            "queries": len(query),
            "subjects": len(rows),
            "each_subject_has_alignment_query_rate": mean(
                list(query.values()), "eligible"
            ),
            "all_identities_aligned_query_rate": mean(list(query.values()), "full"),
            "subject_has_alignment_rate": mean(rows, "has_alignment"),
            "aligned_subject_mean_f1": mean(eligible, "f1"),
            "selection_subjects": len(eligible),
            "full_identity_f1": mean(full, "f1"),
            "full_identity_exact": mean(full, "exact"),
            "full_identity_subjects": len(full),
            "aligned_identity_coverage": sum(r["aligned_ids"] for r in rows)
            / max(1, sum(r["gt_ids"] for r in rows)),
            "identity_recall_all_queries": sum(r["recovered_ids"] for r in rows)
            / max(1, sum(r["gt_ids"] for r in rows)),
            "cross_subject_assignment_rate": mean(rows, "cross"),
            "fewer_detections_than_subjects_query_rate": mean(
                list(query.values()), "few_detections"
            ),
        }
    return out


def aligned_subject_mean_f1(predictions: list[dict], items: list[dict]) -> float:
    """Mean F1 over Subjects in queries with at least one aligned detection per Subject.

    For each Subject, 2|pred ∩ gold|/(|pred|+|gold|); each Subject has equal
    weight. This does not require every GT identity to have aligned. No background.
    """
    scores = []
    for row, item in zip(predictions, items, strict=True):
        for chosen, gold in zip(
            row["member_detection_indices"], item["gold"], strict=True
        ):
            truth = set(gold.nonzero().flatten().tolist())
            predicted = set(chosen)
            scores.append(2 * len(truth & predicted) / (len(truth) + len(predicted)))
    if not scores:
        raise ValueError("membership selection needs aligned VAL Subjects")
    return float(np.mean(scores))


def grounding_folds(samples: list[dict], num_folds: int) -> tuple[dict, str]:
    """A query family is a connected reference/target/Full-positive album component."""
    components = album_components(samples)
    unique = sorted(set(components.tolist()))
    fold = {
        s["sample_id"]: unique.index(c) % num_folds
        for s, c in zip(samples, components, strict=True)
    }
    images, families = {}, {}
    for sample, family in zip(samples, components, strict=True):
        k = fold[sample["sample_id"]]
        for image in (
            sample["query_image_id"],
            sample["target_image_id"],
            *sample["positive_image_ids"],
        ):
            if image in images and images[image] != k:
                raise ValueError("OOF folds share an image ID")
            images[image] = k
        if family in families and families[family] != k:
            raise ValueError("OOF folds share a query family")
        families[family] = k
    return fold, tensor_digest({"folds": fold, "families": components.tolist()})


def _grounding_items(cfg: dict, *, test_only=False):
    """Fit album-OOF TRAIN grounding and full-TRAIN public predictions."""
    from rcr.common.data import sample_selection_texts, split_inputs, split_samples

    settings = cfg["grounding"]
    predict_splits = settings["predict_splits"]
    if "train" in predict_splits:
        raise ValueError(
            "grounding.predict_splits cannot include train: "
            "preserve out-of-fold TRAIN membership"
        )
    if predict_splits != ["val"]:
        raise ValueError(
            "grounding.predict_splits must be [val]; TEST requires locked prediction"
        )
    # Held-out inputs contain no labels. Predict VAL/TEST before coarse fitting
    # so the membership SHA stays fixed through the final TEST evaluation.
    started = time.time()
    torch.set_num_threads(settings["threads"])
    device = torch.device(settings["device"])
    encoder_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if test_only:
        from rcr.common.data import load_rcr_inputs
        from rcr.whoweave.features.store import GalleryCache, gallery_cache_options

        data = load_rcr_inputs(
            cfg["data"]["final_dir"],
            cfg["data"]["image_root"],
            splits=("test",),
            cfg=cfg,
        )
        cache = GalleryCache(**gallery_cache_options(cfg))
    else:
        _, data, cache = load_grounding_inputs(cfg)
    output = Path(settings["predictions_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    splits = ["test"] if test_only else ["train", "val"]
    public = {s: split_inputs(data, s) for s in splits}
    labels = (
        {}
        if test_only
        else {row["sample_id"]: row for s in splits for row in split_samples(data, s)}
    )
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
            if sample["sample_id"] in labels:
                gold, alignment = annotated_supervision(
                    labels[sample["sample_id"]], cache, data, cfg["supervision"]
                )
                item["report_gold"], item["alignment"] = gold, alignment
                if alignment["each_subject_has_aligned_detection"]:
                    item["gold"] = gold
            items[sample["sample_id"]] = item
    prefix = "test-" if test_only else ""
    vectors = cache_description_vectors(
        texts, output.with_name(prefix + "description-vectors.pt"), encoder_device
    )
    token_bank = cache_description_token_states(
        texts,
        output.with_name(prefix + "description-token-states.pt"),
        settings["token_length"],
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

    return data, items, public, labels, token_bank, device


def train_grounding(cfg: dict, arm=None) -> dict:
    """Full-TRAIN VAL selection first, then OOF predictions at exactly that epoch."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    if arm is not None:
        from rcr.whoweave.grounding.ablation import grounding_variant_config

        root = Path(cfg["pipeline"]["output_root"])
        if root.name != arm or root.parent.name != "grounding-ablations":
            cfg = grounding_variant_config(cfg, arm)
    with Tracker(
        cfg, Path(cfg["grounding"]["predictions_path"]).parent, "grounding"
    ) as tracker:
        return _train_grounding(cfg, tracker, arm=arm)


def _train_grounding(cfg, tracker, arm=None):
    from rcr.common.protocol import require_training

    require_training(cfg)
    settings, seed = cfg["grounding"], pipeline_seed(cfg)
    validation_epochs(settings)
    seed_everything(seed)
    data, items, public, labels, token_bank, device = _grounding_items(cfg)
    output = Path(settings["predictions_path"])
    train_ids = [s["sample_id"] for s in public["train"]]
    val_ids = [s["sample_id"] for s in public["val"]]
    val_items = [items[s] for s in val_ids if "gold" in items[s]]
    fold, fold_sha = grounding_folds(
        [labels[s] for s in train_ids], settings["num_folds"]
    )
    signature = tensor_digest(
        {
            "config": config_digest(cfg),
            "source": source_digest(),
            "train": [labels[s] for s in train_ids],
            "val": [labels[s] for s in val_ids],
            "items": items,
            "tokens": token_bank,
            "grounding_arm": arm,
            "fold_sha256": fold_sha,
            "runtime": numerical_runtime(device),
            "seed": seed,
        }
    )
    from rcr.common.data import split_fingerprint

    checkpoint_metadata = {
        "grounding_arm": arm,
        "config_digest": config_digest(cfg),
        "source_digest": source_digest(),
        "upstream_sha256": {
            "train_split": split_fingerprint(data, "train"),
            "val_split": split_fingerprint(data, "val"),
            "fold": fold_sha,
            "frozen_inputs": tensor_digest(items),
            "description_tokens": tensor_digest(token_bank),
        },
    }
    tracker.provenance(checkpoint_metadata)
    if output.exists():
        record = torch.load(output, weights_only=True, map_location="cpu")
        if record.get("signature") != signature:
            raise ValueError(
                "grounding cache provenance differs; use fresh output paths"
            )
        selection = json.loads(output.with_name("selection.json").read_text())
        selected = next(
            row
            for row in selection["table"]
            if row["epoch"] == selection["selected_epoch"]
        )
        tracker.selection(
            selected, output.with_name("reference-grounder.pt"), selection["table"]
        )
        tracker.summary(
            {"fold_sha256": fold_sha, "membership_sha256": sha256_file(output)}
        )
        return record["predictions"]
    write_json(
        output.with_name("folds.json"),
        {
            "folds": fold,
            "sha256": fold_sha,
            "image_disjoint": True,
            "family_disjoint": True,
        },
    )

    def evaluate(model):
        return {
            "aligned_subject_mean_f1": aligned_subject_mean_f1(
                predict_member_sets(model, val_items, settings, token_bank, device),
                val_items,
            ),
            "eligible_queries": len(val_items),
            "total_queries": len(val_ids),
        }

    full_dir = output.parent / "full"
    full = fit_grounder(
        [items[s] for s in train_ids if "gold" in items[s]],
        settings,
        token_bank,
        device,
        seed=seed,
        output=full_dir,
        signature=signature,
        arm=arm,
        validate=evaluate,
        checkpoint_metadata=checkpoint_metadata,
        tracker=tracker,
    )
    table = json.loads((full_dir / "selection.json").read_text())
    selected = max(table, key=lambda row: selection_key("grounding", row, row["epoch"]))
    epoch = selected["epoch"]
    full_saved = torch.load(
        full_dir / f"epoch-{epoch}.pt", map_location="cpu", weights_only=True
    )
    full.load_state_dict(full_saved["model_state_dict"])
    full.eval()
    save_torch(full_saved, output.with_name("reference-grounder.pt"))
    selected_sha = sha256_file(output.with_name("reference-grounder.pt"))
    write_json(
        output.with_name("selection.json"),
        {
            "selected_epoch": epoch,
            "checkpoint_sha256": selected_sha,
            "table": table,
            "fold_sha256": fold_sha,
        },
    )
    result = {}
    for k in range(settings["num_folds"]):
        fit_ids = [s for s in train_ids if fold[s] != k and "gold" in items[s]]
        pred_ids = [s for s in train_ids if fold[s] == k]
        if not fit_ids:
            raise ValueError("OOF fold has no training queries")
        folder = output.parent / f"fold-{k}"
        model = fit_grounder(
            [items[s] for s in fit_ids],
            settings,
            token_bank,
            device,
            seed=seed,
            output=folder,
            signature=signature,
            checkpoint_metadata=checkpoint_metadata,
            tracker=tracker,
            namespace=f"fold-{k}",
            arm=arm,
        )
        saved = torch.load(
            folder / f"epoch-{epoch}.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(saved["model_state_dict"])
        model.eval()
        result.update(
            zip(
                pred_ids,
                predict_member_sets(
                    model, [items[s] for s in pred_ids], settings, token_bank, device
                ),
                strict=True,
            )
        )
    result.update(
        zip(
            val_ids,
            predict_member_sets(
                full, [items[s] for s in val_ids], settings, token_bank, device
            ),
            strict=True,
        )
    )
    save_torch(
        {
            "format": "whoweave-reference-memberships-2",
            "seed": seed,
            "signature": signature,
            "grounding_arm": arm,
            "selected_epoch": epoch,
            "fold_sha256": fold_sha,
            "checkpoint_sha256": selected_sha,
            "predictions": result,
        },
        output,
    )
    report = {
        "out_of_fold_train": _report(
            result, items, train_ids, {s: labels[s]["case_type"] for s in train_ids}
        ),
        "validation": _report(
            result, items, val_ids, {sid: labels[sid]["case_type"] for sid in val_ids}
        ),
        "count_target": "aligned detection count: bins 1..5,6+; eligible queries only",
        "decode_fallback": (
            "when detections < Subjects, some Subjects may be empty; "
            "no strangers forced to match GT count"
        ),
        "selection": selected,
        "table": table,
    }
    write_json(output.with_name("grounding-report.json"), report)
    provenance = artifact_provenance(
        cfg, device, seeds={"pipeline": seed}, membership_sha256=sha256_file(output)
    )
    provenance["fold_sha256"] = fold_sha
    for path in (
        output,
        output.with_name("reference-grounder.pt"),
        output.with_name("selection.json"),
        output.with_name("folds.json"),
    ):
        record_artifact(path, provenance)
    tracker.selection(selected, output.with_name("reference-grounder.pt"), table)
    tracker.provenance(provenance)
    tracker.summary(
        {
            "fold_sha256": fold_sha,
            "membership_sha256": sha256_file(output),
            "oof": report["out_of_fold_train"],
        }
    )
    return result


@test_access_scope
def predict_test_grounding(cfg: dict):
    """No fitting or held-out labels; extend the immutable membership SHA chain."""
    from rcr.common.protocol import require_test_access, test_gate_record

    require_test_access(cfg)
    seed_everything(pipeline_seed(cfg))
    output = Path(cfg["grounding"]["predictions_path"])
    base = ReferenceMembershipPredictions.from_config(cfg)
    selected_path = output.with_name("reference-grounder.pt")
    selection = json.loads(output.with_name("selection.json").read_text())
    if sha256_file(selected_path) != selection["checkpoint_sha256"]:
        raise ValueError("grounding selected checkpoint changed")
    extension = output.with_name("reference-memberships-test.pt")
    if extension.exists():
        base.test_extension(cfg)
        return
    from rcr.whoweave.features.test_inputs import (
        test_input_config,
        verify_test_features,
    )

    inputs_cfg = test_input_config(cfg)
    verify_test_features(inputs_cfg)
    _, items, public, _, tokens, device = _grounding_items(inputs_cfg, test_only=True)
    saved = torch.load(selected_path, weights_only=True, map_location="cpu")
    model = ReferenceSetGrounder(cfg["grounding"]).to(device)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    ids = [s["sample_id"] for s in public["test"]]
    rows = predict_member_sets(
        model, [items[s] for s in ids], cfg["grounding"], tokens, device
    )
    save_torch(
        {
            "format": "whoweave-reference-memberships-2",
            "seed": pipeline_seed(cfg),
            "parent_sha256": base.sha256,
            "checkpoint_sha256": selection["checkpoint_sha256"],
            "predictions": dict(zip(ids, rows, strict=True)),
        },
        extension,
    )
    record_artifact(
        extension,
        {
            **artifact_provenance(
                cfg,
                device,
                seeds={"pipeline": pipeline_seed(cfg)},
                membership_sha256=base.sha256,
            ),
            "test_gate": test_gate_record(),
        },
    )
