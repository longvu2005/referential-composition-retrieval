"""Test direct relative geometry and union-region evidence for two Subjects."""

from time import perf_counter

import torch
import torch.nn.functional as F
from followup import (
    CAP,
    EPOCHS,
    RECIPROCAL_WEIGHT,
    Arm,
    baselines,
    evidence,
    numeric_features,
    ranks,
    select_heads,
    trial_models,
    write_cohort,
)
from pilot import PilotInputs, runtime, scale_for
from torch import nn
from train_pilot import legacy_model_cls, make_model, read_checkpoint, write_json

from rcr.proposed.nn.model import RCRModel

GEOMETRY = 12
ARMS = (
    Arm("two_subject_scores", "scalars"),
    Arm("relation_geometry", "geometry"),
    Arm("relation_union", "union"),
)


def spatial_features(boxes):
    """Directed offsets, relative size and overlap for ordered xyxy endpoints."""
    a, b = boxes.unbind(1)
    wa = (a[:, 2:] - a[:, :2]).clamp_min(1e-4)
    wb = (b[:, 2:] - b[:, :2]).clamp_min(1e-4)
    offset = (b[:, :2] + b[:, 2:] - a[:, :2] - a[:, 2:]) / 2
    relative = (offset / ((wa + wb) / 2)).clamp(-6, 6)
    ratio = (wb.log() - wa.log()).clamp(-5, 5)
    upper = torch.minimum(a[:, 2:], b[:, 2:])
    lower = torch.maximum(a[:, :2], b[:, :2])
    intersection = (upper - lower).clamp_min(0).prod(1, keepdim=True)
    areas = torch.stack((wa.prod(1), wb.prod(1)), dim=1)
    iou = intersection / (areas.sum(1, keepdim=True) - intersection).clamp_min(1e-8)
    return torch.cat(
        (
            offset,
            relative,
            ratio,
            intersection / areas,
            iou,
            offset.norm(dim=1, keepdim=True),
            offset.abs(),
        ),
        dim=1,
    )


def union_pool(patches, boxes, patch_hw):
    """Average scene patches by intersection area with the two-person union box."""
    h, w = patch_hw
    device = patches.device
    y, x = torch.meshgrid(
        torch.arange(h, device=device) / h,
        torch.arange(w, device=device) / w,
        indexing="ij",
    )
    low = torch.stack((x.flatten(), y.flatten()), dim=-1)
    high = low + patches.new_tensor((1 / w, 1 / h))
    start = boxes[..., :2].amin(1)[:, None]
    end = boxes[..., 2:].amax(1)[:, None]
    overlap = (
        (torch.minimum(high, end) - torch.maximum(low, start)).clamp_min(0).prod(dim=-1)
    )
    total = overlap.sum(1, keepdim=True)
    weights = overlap / total.clamp_min(1e-8)
    average = (weights[:, None] @ patches).squeeze(1)
    return torch.where(total > 0, average - patches.mean(1), torch.zeros_like(average))


@torch.no_grad()
def relation_features(data, model, row):
    device = data.device
    count = len(row["binding"])
    dim = model.reasoner.score[0].in_features
    views = torch.zeros(count, 2, dim, device=device, dtype=torch.float16)
    present = torch.zeros(count, 1, device=device, dtype=torch.bool)
    geom = torch.zeros(count, GEOMETRY, device=device)
    if len(row["ref"]["subjects"]) != 2:
        return views, present, geom
    assignment = row["assignment"].to(device).long()
    membership = row["ref"]["membership"].to(device)
    weights = (assignment >= 0)[:, None] * membership[None]
    mass = weights.sum(dim=2)
    support = (mass > 0).all(1)
    indices = support.nonzero().flatten()
    if not len(indices):
        return views, present, geom
    present[indices] = True
    aligned = data.boxes[assignment[indices].clamp_min(0)]
    endpoints = (weights[indices] / mass[indices, :, None]) @ aligned.float()
    geom[indices] = spatial_features(endpoints)
    q = data.encode([row], model)
    views[indices, 0] = F.layer_norm(q.condition[0, 0], (dim,)).half()
    for chunk in torch.arange(len(indices), device=device).split(128):
        pos = indices[chunk]
        patches = data.scene_bank[row["scene_rows"][pos.cpu()].to(device)].float()
        local = union_pool(patches, endpoints[chunk], data.patch_hw)
        # For an affine projection the bias cancels under region minus scene.
        projected = model.visual_proj(local) - model.visual_proj(
            torch.zeros_like(local)
        )
        views[pos, 1] = F.layer_norm(projected, (dim,), eps=1e-3).half()
    return views, present, geom


class RelationReadout(nn.Module):
    def __init__(self, arm, width, numeric_dim):
        super().__init__()
        self.arm = arm
        size = numeric_dim - GEOMETRY if arm.view == "scalars" else numeric_dim
        self.target = nn.Linear(size, 32)
        self.text = nn.Linear(width, 32, bias=False) if arm.view != "scalars" else None
        self.region = nn.Linear(width, 32, bias=False) if arm.view == "union" else None
        self.score = nn.Linear(32, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, tokens, present, numeric, coverage):
        if self.text is None:
            numeric = numeric[:, :-GEOMETRY]
        value = self.target(numeric)
        if self.region is not None:
            value = value + self.region(tokens[:, 1].float())
        value = F.gelu(value)
        if self.text is not None:
            value = value * (1 + self.text(tokens[:, 0].float()).tanh())
        logits = self.score(value).squeeze(1)
        return (CAP * coverage * logits.tanh()).masked_fill(~present[:, 0], 0.0)


def relation_bank(rows, features, h11, h12, stats, device):
    bank = evidence(
        rows,
        [(p[0], p[1], h) for p, h in zip(features, h12, strict=True)],
        h11,
        stats,
        device,
    )
    raw = torch.cat([p[2] for p in features])
    mean = torch.tensor(stats["geo_mean"], device=device)
    std = torch.tensor(stats["geo_std"], device=device)
    bank.numeric = torch.cat((bank.numeric, ((raw - mean) / std).clamp(-8, 8)), 1)
    return bank


def run_geometry(inputs, output, legacy, manifest, persist):
    start = perf_counter()
    device = torch.device("cuda")
    output.mkdir(parents=True, exist_ok=True)
    meta = read_checkpoint(inputs / "mining_expanded.pt")
    data = PilotInputs(inputs, device, "confirm", meta, expanded=True)
    model = make_model(RCRModel, read_checkpoint(inputs / "v12.pt"), device)
    model.requires_grad_(False)
    ckpt = read_checkpoint(inputs / "v11.pt")
    cls = legacy_model_cls(legacy)
    cls.architecture_version = ckpt["architecture_version"]
    v11 = make_model(cls, ckpt, device)
    h11, h12 = data.rank_h(v11, data.train), data.rank_h(model, data.train)
    del v11
    train_views = [relation_features(data, model, row) for row in data.train]
    dev_views = [relation_features(data, model, row) for row in data.dev]
    numeric = torch.cat(
        [
            numeric_features(r, a, b)[r["known"] & (r["coverage"] > 0)]
            for r, a, b in zip(data.train, h11, h12, strict=True)
        ]
    )
    geom = torch.cat([p[2][p[1][:, 0]] for p in train_views]).cpu()
    if not len(geom):
        raise ValueError("No two-Subject training candidates have both roles matched")
    stats = dict(
        mean=numeric.mean(0).tolist(),
        std=numeric.std(0, unbiased=False).clamp_min(0.01).tolist(),
        scale_v12=scale_for(data.train, h12),
        geo_mean=geom.mean(0).tolist(),
        geo_std=geom.std(0, unbiased=False).clamp_min(0.01).tolist(),
        numeric_dim=numeric.shape[1] + GEOMETRY,
    )
    print(
        f"Two-Subject candidates with both roles matched in TRAIN: {len(geom)}",
        flush=True,
    )
    train = relation_bank(data.train, train_views, h11, h12, stats, device)
    dev = relation_bank(
        data.dev,
        dev_views,
        [r["old_h"] for r in data.dev],
        [r["new_h"] for r in data.dev],
        stats,
        device,
    )
    selected, history, primary = select_heads(
        ARMS, RelationReadout, data, manifest, train, dev, output
    )
    lock = dict(
        selected=selected,
        stats=stats,
        hidden=train.tokens.shape[-1],
        primary=primary,
        manifest=manifest,
        cap=CAP,
        epochs=EPOCHS,
        reciprocal_weight=RECIPROCAL_WEIGHT,
        dev_albums=sorted({r["album"] for r in data.dev}),
    )
    write_json(output / "selection.json", lock)
    write_json(output / "train_history.json", history)
    persist()
    models = list(trial_models(lock, output, device, model_class=RelationReadout))
    by_cohort = {}
    for name, rows, bank, contrasts in (
        ("dev", data.dev, dev, ()),
        ("confirm", data.confirm, None, meta["contrasts"]["confirm"]),
    ):
        if bank is None:
            bank = relation_bank(
                rows,
                [relation_features(data, model, r) for r in rows],
                [r["old_h"] for r in rows],
                [r["new_h"] for r in rows],
                stats,
                device,
            )
        scores, context = baselines(rows, stats["scale_v12"])
        for key, head in models:
            scores[key], context[key] = ranks(head, bank)
        by_cohort[name] = write_cohort(
            rows, scores, context, data.weights, contrasts, name, output
        )
    del data, train, dev, train_views, dev_views, bank
    data = PilotInputs(inputs, device, "val", {})
    protocol = read_checkpoint(inputs / "val_protocol.pt")
    if protocol["val_sha256"] != lock["manifest"]["val_sha256"]:
        raise ValueError("VAL split differs from the locked pilot")
    rows = data.confirm
    scores, context = baselines(rows, stats["scale_v12"])
    for key, _ in models:
        scores[key], context[key] = [], []
    with torch.no_grad():
        for row in rows:
            views = relation_features(data, model, row)
            bank = relation_bank(
                [row], [views], [row["old_h"]], [row["new_h"]], stats, device
            )
            for key, head in models:
                s, h = bank.score(head, slice(None))
                scores[key].append(s.cpu())
                context[key].append(h.cpu())
    metrics = write_cohort(
        rows, scores, context, data.weights, protocol["contrasts"], "val", output
    )
    report = dict(
        metrics=metrics,
        pilot=by_cohort,
        val_case_weights=data.weights,
        runtime=runtime(device),
        seconds=perf_counter() - start,
        selection=lock,
        protocol={k: v for k, v in protocol.items() if k != "contrasts"},
    )
    write_json(output / "val.json", report)
    persist()
    return dict(runtime=report["runtime"], seconds=report["seconds"], primary=primary)
