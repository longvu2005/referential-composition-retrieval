"""Identity D: native SigLIP 2 crop vectors and two shared learned projections."""

import numpy as np
import torch
import torch.nn.functional as F

from rcr.proposed.contracts import IDENTITY_DIM, NATIVE_DIM
from rcr.proposed.training_run import FitLoop

IDENTITY_TRAINING_KEYS = (
    "steps",
    "lr",
    "temperature",
    "weight_decay",
    "identities",
    "crops_per_identity",
)


def identity_similarity(equation, left, right, *, body_head, normalize=False):
    """Compare aligned views. A missing head on either side selects body cosine."""
    with torch.autocast(left.device.type, enabled=False):
        left, right = left.float(), right.float()
        if not body_head:
            if normalize:
                left, right = F.normalize(left, dim=-1), F.normalize(right, dim=-1)
            return torch.einsum(equation, left, right)
        width = (left.shape[-1] - 1) // 2
        lb, lh, lv = left.split((width, width, 1), -1)
        rb, rh, rv = right.split((width, width, 1), -1)
        # Each real view is L2-normalized; an absent head is the zero vector.
        body = torch.einsum(equation, lb, rb)
        head = torch.einsum(equation, lh, rh)
        both = torch.einsum(equation, lv, rv).bool()
        return torch.where(both, (body + head) * 0.5, body)


@torch.no_grad()
def crop_representation(body, head, head_valid, weights=None):
    """Return [N, 2D+1]: normalized body, normalized head and head validity.

    Each native vector is normalized before its own view projection and the
    learned vector is normalized again. ``weights`` holds (body, head)
    ``[256, 768]`` matrices; ``None`` keeps the native 768-dimensional space.
    """
    views = []
    for i, values in enumerate((body, head)):
        values = F.normalize(values.float(), dim=-1)
        if weights is not None:
            values = F.normalize(
                F.linear(values, weights[i].to(values.device, torch.float32)), dim=-1
            )
        views.append(values)
    return torch.cat(
        (*views, head_valid[:, None].to(views[0].device, torch.float32)), dim=-1
    )


def identity_training_settings(settings):
    if not isinstance(settings, dict) or set(settings) != set(IDENTITY_TRAINING_KEYS):
        raise ValueError(
            f"train.identity requires exactly {', '.join(IDENTITY_TRAINING_KEYS)}"
        )
    for key in ("steps", "identities", "crops_per_identity"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"train.identity.{key} must be a positive integer")
    for key in ("lr", "temperature"):
        if type(settings[key]) not in (int, float) or settings[key] <= 0:
            raise ValueError(f"train.identity.{key} must be positive")
    if (
        type(settings["weight_decay"]) not in (int, float)
        or settings["weight_decay"] < 0
    ):
        raise ValueError("train.identity.weight_decay must be nonnegative")
    return dict(settings)


def identity_training_slots(slots, labels, head_valid):
    """Group labeled TRAIN slots per view; only valid heads enter the head view.

    ``slots`` follows the gallery and detector slot order. Identities with fewer
    than two crops in a view are excluded from that view.
    """
    tables = []
    for valid in (torch.ones_like(head_valid), head_valid):
        buckets = {}
        for slot in slots[valid[slots] & (labels[slots] >= 0)].tolist():
            buckets.setdefault(int(labels[slot]), []).append(slot)
        tables.append(
            [np.array(value) for value in buckets.values() if len(value) >= 2]
        )
    return tables


def train_identity_projections(
    body, head, labels, tables, seed, settings, device, *, run=None
):
    """Per-view supervised contrastive training of the two shared projections."""
    settings = identity_training_settings(settings)
    if not all(tables):
        raise ValueError("identity training needs two crops of one ID in both views")
    features = [F.normalize(view.float().to(device), dim=-1) for view in (body, head)]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    models = torch.nn.ModuleList(
        [torch.nn.Linear(NATIVE_DIM, IDENTITY_DIM, bias=False) for _ in range(2)]
    ).to(device)
    optimizer = torch.optim.AdamW(
        models.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    labels = labels.to(device)
    loop = FitLoop("identity", models, optimizer, device, run=run, generator=rng)

    def compute_loss(_):
        losses = []
        for model, values, pools in zip(models, features, tables, strict=True):
            groups = rng.choice(
                len(pools), min(settings["identities"], len(pools)), replace=False
            )
            slots = torch.as_tensor(
                np.concatenate(
                    [
                        rng.choice(
                            pools[i],
                            min(settings["crops_per_identity"], len(pools[i])),
                            replace=False,
                        )
                        for i in groups
                    ]
                ),
                device=device,
            )
            z = F.normalize(model(values[slots]), dim=-1)
            logits = z @ z.T / settings["temperature"]
            diagonal = torch.eye(len(slots), device=device, dtype=torch.bool)
            ids = labels[slots]
            positive = (ids[:, None] == ids[None, :]) & ~diagonal
            logp = logits - torch.logsumexp(
                logits.masked_fill(diagonal, -torch.inf), dim=1, keepdim=True
            )
            losses.append(
                -(logp.masked_fill(~positive, 0).sum(1) / positive.sum(1)).mean()
            )
        return torch.stack(losses).mean()

    if loop.first_epoch == 1:
        curve = loop.optimize_epoch(
            1, lambda: list(range(settings["steps"])), compute_loss
        )
        loop.finish_epoch(1, float(curve.mean()), extra={"loss": curve})
    else:
        curve = loop.extra["loss"]
    return {
        "body": models[0].weight.detach().cpu().clone(),
        "head": models[1].weight.detach().cpu().clone(),
    }, {
        "loss_first_last_20": [float(curve[:20].mean()), float(curve[-20:].mean())],
        "train_identity_counts": [len(table) for table in tables],
        "steps": settings["steps"],
    }
