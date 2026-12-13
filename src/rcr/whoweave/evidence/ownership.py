"""TRAIN-only SGTS position-ownership fitting; inference lives in condition_views."""

from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from rcr.common.data import load_rcr_data
from rcr.common.io import sha256_file
from rcr.common.protocol import pipeline_seed
from rcr.common.provenance import config_digest, source_digest
from rcr.common.runtime import (
    resolve_device,
    restore_rng_state,
    rng_state,
    seed_everything,
)
from rcr.common.torch_io import save_torch, tensor_digest
from rcr.common.tracking import Tracker, gpu_metrics, optimizer_metrics
from rcr.whoweave.evidence import load_candidate_bank_split, load_evidence_artifact
from rcr.whoweave.evidence.condition_views import (
    condition_encoding_plan,
    encode_condition_vectors,
    initial_ownership_weights,
    load_condition_text_encoder,
    token_ownership_features,
    tokenize,
)
from rcr.whoweave.fitted import load_phase, phase_path, publish_phase


def grouped_listwise(logits, group, labels, groups):
    """Original SGTS mean log probability of positives, averaged over valid groups."""
    top = torch.full((groups,), -1e9, device=logits.device).scatter_reduce(
        0, group, logits, "amax"
    )
    lse = (
        torch.zeros(groups, device=logits.device)
        .index_add_(0, group, (logits - top[group]).exp())
        .log()
        + top
    )
    positives = torch.zeros(groups, device=logits.device).index_add_(0, group, labels)
    loss = -torch.zeros(groups, device=logits.device).index_add_(
        0, group, (logits - lse[group]) * labels
    )
    return (loss / positives.clamp_min(1))[positives > 0].mean()


def ownership_scores(vectors, people, scene, pairs, weights, scale, *, swap=False):
    """The recovered eight cosine channels, in original SGTS order."""
    if swap:
        people = people.flip(1)
    bound = torch.einsum("nkd,nkvd->nv", vectors[:, :2], people)
    scene_k = (vectors[:, :2] * scene[:, None]).sum(-1).sum(-1)
    free = torch.einsum("nd,nkd->n", vectors[:, 2], people[:, :, 0])
    pair = torch.einsum("nd,nvd->nv", vectors[:, 2], pairs)
    return scale * (
        torch.cat((bound, scene_k[:, None], free[:, None], pair), -1) * weights
    ).sum(-1)


def fit_ownership_tensors(
    cfg, tower, ids, mention, content, rows, *, device, tracker=None, output=None
):
    """Fit nine weights plus nuisance scoring head, with a seed-local sampler."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    seed_everything(pipeline_seed(cfg))
    p = cfg["evidence"]["ownership_fit"]
    w = nn.Parameter(initial_ownership_weights(cfg, device))
    head = nn.Parameter(torch.full((8,), p["initial_head_weight"], device=device))
    scale = nn.Parameter(torch.tensor(p["initial_score_scale"], device=device))
    optimizer = torch.optim.Adam(
        [{"params": [w], "lr": p["lr"]}, {"params": [head, scale], "lr": p["head_lr"]}]
    )
    generator = torch.Generator().manual_seed(pipeline_seed(cfg))
    features = token_ownership_features(mention).to(device)
    ids, mention, content = ids.to(device), mention.to(device), content.to(device)
    # Keep frozen visual rows on CPU; gather only this step's groups onto the GPU.
    groups = torch.unique(rows["group"], sorted=True)
    if not len(groups) or not mention.any(-1).all():
        raise ValueError("ownership fitting requires two complete tokenized roles")
    for group in groups:
        labels = rows["label"][rows["group"] == group]
        if not (labels > 0).any() or not (labels == 0).any():
            raise ValueError("ownership groups require both positive and negative rows")
    history, first = [], 0
    last_diagnostics = {
        "ownership_gradient_norm": None,
        "logit_min": None,
        "logit_max": None,
    }
    signature = (
        tensor_digest(
            {
                "config": config_digest(cfg),
                "source": source_digest(),
                "seed": pipeline_seed(cfg),
                "ids": ids,
                "mention": mention,
                "content": content,
                "rows": rows,
            }
        )
        if output is not None
        else None
    )
    if output is not None and output.exists():
        saved = torch.load(output, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("ownership resume inputs/config/source differ")
        with torch.no_grad():
            for parameter, name in (
                (w, "weights"),
                (head, "scoring_weights"),
                (scale, "score_scale"),
            ):
                parameter.copy_(saved[name])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng_state(saved["rng"], generator)
        first, history = saved["steps"], saved["loss"]
        last_diagnostics = saved.get("diagnostics", last_diagnostics)
        if tracker is not None:
            tracker.check_resume(saved["tracking"])
    started = perf_counter()
    for update in range(first, p["steps"]):
        update_started = perf_counter()
        picks = groups[
            torch.randperm(len(groups), generator=generator)[: p["groups_per_step"]]
        ]
        take = torch.isin(rows["group"], picks.cpu())
        batch = {k: v[take].to(device) for k, v in rows.items()}
        texts, inverse = batch["text"].unique(return_inverse=True)
        vectors = encode_condition_vectors(
            tower,
            ids[texts],
            mention[texts],
            content[texts],
            w,
            features=features[texts],
        )[inverse]
        args = (
            vectors,
            batch["people"],
            batch["scene"],
            batch["pairs"],
            head,
            scale,
        )
        h = ownership_scores(*args)
        local = torch.unique(batch["group"], return_inverse=True)[1]
        y = batch["label"]
        loss = grouped_listwise(batch["offset"] + h, local, y, len(picks))
        listwise_value, binding_value = float(loss.detach()), 0.0
        if p["binding_weight"]:
            swapped = ownership_scores(*args, swap=True)
            binding = F.softplus(-(h - swapped)[y > 0]).mean()
            loss = loss + p["binding_weight"] * binding
            binding_value = float(binding.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if (
            w.grad is None
            or not torch.isfinite(w.grad).all()
            or not torch.isfinite(loss)
        ):
            raise FloatingPointError("ownership loss/gradient is not finite")
        last_diagnostics = {
            "ownership_gradient_norm": float(w.grad.norm()),
            "logit_min": float(h.detach().min()),
            "logit_max": float(h.detach().max()),
        }
        optimizer.step()
        history.append(float(loss.detach()))
        if tracker is not None:
            tracker.update(
                update + 1,
                {
                    "ownership/loss": history[-1],
                    "ownership/listwise_loss": listwise_value,
                    "ownership/binding_loss": binding_value,
                    "ownership/weighted_binding_loss": p["binding_weight"]
                    * binding_value,
                    **{
                        f"ownership/{k}": v
                        for k, v in optimizer_metrics(
                            optimizer, (w, head, scale)
                        ).items()
                    },
                    **{f"ownership/{k}": v for k, v in gpu_metrics(device).items()},
                    "ownership/train_seconds": perf_counter() - update_started,
                },
            )
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            save_torch(
                {
                    "signature": signature,
                    "steps": update + 1,
                    "weights": w.detach().cpu(),
                    "scoring_weights": head.detach().cpu(),
                    "score_scale": scale.detach().cpu(),
                    "optimizer": optimizer.state_dict(),
                    "loss": history,
                    "diagnostics": last_diagnostics,
                    "rng": rng_state(generator),
                    "tracking": tracker.state_dict() if tracker is not None else None,
                },
                output,
            )
    if tracker is not None:
        tracker.summary(
            {
                "ownership/fit_seconds": perf_counter() - started,
                "ownership/groups": len(groups),
                "ownership/rows": len(rows["group"]),
                "ownership/texts": len(ids),
                "ownership/updates": p["steps"],
            }
        )
    if not torch.isfinite(w).all():
        raise FloatingPointError("non-finite TRAIN ownership fit")
    return {
        "weights": w.detach().cpu(),
        "scoring_weights": head.detach().cpu(),
        "score_scale": scale.detach().cpu(),
        "optimizer": optimizer.state_dict(),
        "sampler_state": generator.get_state(),
        "loss": history,
        "diagnostics": {
            "groups": len(groups),
            "rows": len(rows["group"]),
            "updates": len(history),
            **last_diagnostics,
        },
    }


def prepare_ownership_train(cfg, data, device):
    """Reconstruct annotated two-Subject TRAIN rows from the same-seed coarse bank.

    Historical reviewed candidate plans and fitted rule-head initialization are not
    inputs. See the explicit deviations in docs/whoweave_method.md.
    """
    from rcr.common.detection import DetectionCache
    from rcr.whoweave.coarse.supervision import TrainIdentityLabels
    from rcr.whoweave.evidence.scene_inputs import letterbox_image
    from rcr.whoweave.evidence.scene_tokens import load_scene_encoder

    bank = load_candidate_bank_split(cfg, pipeline_seed(cfg), "train")
    samples = {
        s["sample_id"]: s
        for s in data.samples
        if s["sample_id"] in data.splits["train"]
    }
    common = load_evidence_artifact(
        Path(cfg["evidence"]["candidate_bank_dir"]) / "gallery-geometry.pt"
    )
    detections = DetectionCache(cfg["data"]["detection_cache"])
    labels = TrainIdentityLabels(data, detections, settings=cfg["supervision"])
    processor, vision = load_scene_encoder(cfg, device)
    vision.requires_grad_(False)
    items, groups, texts, targets, people, scenes, pairs = [], [], [], [], [], [], []
    cached = {}
    coverage = {
        "train_queries": len(bank["sample_ids"]),
        "two_subject_singleton_id_queries": 0,
        "missing_public_roles": 0,
        "aligned_distinct_candidate_rows": 0,
        "groups_without_both_labels": 0,
    }

    def encode(image_id, boxes):
        key = (image_id, tuple(tuple(b) for b in boxes))
        if key not in cached:
            with Image.open(data.image_path(image_id)) as raw:
                rgb = raw.convert("RGB")
                pictures = [letterbox_image(rgb.crop(tuple(b)), 256) for b in boxes]
            with torch.no_grad():
                pixels = processor(
                    images=pictures, do_resize=False, return_tensors="pt"
                )["pixel_values"].to(device)
                cached[key] = F.normalize(
                    vision(pixel_values=pixels).pooler_output.float(), dim=-1
                ).cpu()
        return cached[key]

    def person_boxes(box):
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        return [
            box,
            [x0 - 0.25 * w, y0 - 0.08 * h, x1 + 0.25 * w, y1 + 0.08 * h],
            [x0 - 0.15 * w, y0 - 0.05 * h, x1 + 0.15 * w, y0 + 0.58 * h],
        ]

    for q, sid in enumerate(bank["sample_ids"]):
        sample = samples[sid]
        if len(sample["subjects"]) != 2 or any(
            len(s["identity_ids"]) != 1 for s in sample["subjects"]
        ):
            continue
        coverage["two_subject_singleton_id_queries"] += 1
        item = condition_encoding_plan(sample)
        if item is None or {span[2] for span in item["spans"]} != {0, 1}:
            coverage["missing_public_roles"] += 1
            continue
        entries = []
        for image in bank["candidate_image_indices"][q].tolist():
            image_id = common["image_ids"][image]
            found = labels(detections.by_id[image_id])
            slots = [
                [
                    i
                    for i, identity in enumerate(found)
                    if identity == s["identity_ids"][0]
                ]
                for s in sample["subjects"]
            ]
            if any(len(s) != 1 for s in slots) or slots[0] == slots[1]:
                continue
            coverage["aligned_distinct_candidate_rows"] += 1
            entries.append(
                (image, [s[0] for s in slots], image_id in sample["positive_image_ids"])
            )
        if not any(e[2] for e in entries) or all(e[2] for e in entries):
            coverage["groups_without_both_labels"] += 1
            continue
        t = len(items)
        items.append(item)
        for image, slots, positive in entries:
            image_id = common["image_ids"][image]
            geometry = detections.load_geometry(detections.by_id[image_id])
            boxes = geometry["boxes_pixel"][slots].tolist()
            union = [
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
            ]
            width, height = geometry["image_size"]
            groups.append(t)
            texts.append(t)
            targets.append(float(positive))
            people.append(
                torch.stack([encode(image_id, person_boxes(b)) for b in boxes])
            )
            pairs.append(encode(image_id, person_boxes(union)))
            scenes.append(encode(image_id, [[0, 0, width, height]])[0])
    if not items:
        raise ValueError(
            "ownership needs two-Subject TRAIN groups with positives and negatives"
        )
    tokenizer, tower = load_condition_text_encoder(cfg, device)
    ids, mention, content, diagnostics = tokenize(
        items,
        tokenizer,
        cfg["architecture"]["token_length"],
        tokenizer.eos_token_id,
        return_diagnostics=True,
    )
    eligible = mention.any(-1).all(-1)
    text_index = torch.tensor(texts)
    keep = eligible[text_index]
    if not keep.any():
        raise ValueError(
            "ownership has no complete two-role TRAIN groups after tokenization"
        )
    ids, mention, content = ids[eligible], mention[eligible], content[eligible]
    remap = torch.full((len(eligible),), -1, dtype=torch.long)
    remap[eligible] = torch.arange(int(eligible.sum()))
    text_index = remap[text_index[keep]]
    with torch.no_grad():
        full = tower(ids.to(device)).float().cpu()
    group = remap[torch.tensor(groups)[keep]]
    people, scenes, pairs = [torch.stack(v)[keep] for v in (people, scenes, pairs)]
    targets = torch.tensor(targets)[keep]
    cosine = (scenes * full[text_index]).sum(-1)
    offset = torch.empty_like(cosine)
    for g in group.unique():
        use = group == g
        v = cosine[use]
        offset[use] = (v - v.mean()) / v.std(correction=0).clamp_min(1e-3)
    from rcr.common.io import write_json

    write_json(
        phase_path(cfg, "ownership").with_name("ownership-coverage.json"),
        {
            **coverage,
            "usable_fraction_of_train_queries": int(eligible.sum())
            / max(1, coverage["train_queries"]),
            "planned_groups": len(items),
            "usable_groups": int(eligible.sum()),
            "usable_rows": len(group),
            "token_diagnostics": diagnostics,
            "positive_rows": int(targets.sum()),
            "negative_rows": int((targets == 0).sum()),
        },
    )
    return (
        tower,
        ids,
        mention,
        content,
        {
            "group": group,
            "text": text_index,
            "label": targets,
            "people": people,
            "scene": scenes,
            "pairs": pairs,
            "offset": offset,
        },
    )


def fit_token_ownership(cfg):
    from rcr.common.protocol import require_training

    require_training(cfg)
    with Tracker(
        cfg, Path(cfg["evidence"]["scene_tokens_path"]).parent, "evidence"
    ) as tracker:
        return _fit_token_ownership(cfg, tracker)


def _fit_token_ownership(cfg, tracker):
    from rcr.common.protocol import require_training

    require_training(cfg)
    load_phase(cfg, "identity")
    if phase_path(cfg, "ownership").exists():
        return load_phase(cfg, "ownership")
    device = resolve_device(cfg)
    # TRAIN loader only: no VAL/TEST prediction or feature plan can enter fitting.
    data = load_rcr_data(
        cfg["data"]["final_dir"], cfg["data"]["image_root"], splits=("train",)
    )
    started = perf_counter()
    prepared = prepare_ownership_train(cfg, data, device)
    tracker.summary({"ownership/preparation_seconds": perf_counter() - started})
    tracker.provenance({"identity_sha256": sha256_file(phase_path(cfg, "identity"))})
    values = fit_ownership_tensors(
        cfg,
        *prepared,
        device=device,
        tracker=tracker,
        output=phase_path(cfg, "ownership").with_name("ownership-progress.pt"),
    )
    inputs = [
        phase_path(cfg, "identity"),
        Path(cfg["evidence"]["candidate_bank_dir"])
        / f"candidate-bank-seed-{pipeline_seed(cfg)}-train.pt",
    ]
    inputs += [
        Path(cfg["data"]["final_dir"]) / n
        for n in ("samples.jsonl", "head_boxes.jsonl", "splits/train.txt")
    ]
    return publish_phase(
        cfg,
        "ownership",
        values,
        inputs,
        tracker=tracker,
        details={
            "procedure": "SGTS-position-TRAIN-v1",
            "historical_source": (
                "ca89b63:scripts/experiments/context_general/remote/sgts.py"
            ),
            "deviations": (
                "canonical TRAIN coarse candidates, original-image native crops; "
                "neutral nuisance head; 150 steps unverified historical budget; "
                "all TRAIN groups; see owner decisions"
            ),
        },
    )
