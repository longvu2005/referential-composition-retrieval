"""Identity representation: native SigLIP 2 crop vectors and two shared learned
projections.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from rcr.whoweave.coarse.contracts import IDENTITY_DIM
from rcr.whoweave.coarse.training_run import FitLoop
from rcr.whoweave.features import NATIVE_DIM

if TYPE_CHECKING:
    from rcr.whoweave.coarse.training_run import TrainingRun

IDENTITY_TRAINING_KEYS = (
    "epochs",
    "validation_epochs",
    "lr",
    "temperature",
    "weight_decay",
    "max_identities_per_step",
    "crops_per_identity",
)


def identity_similarity(equation: str, left: Tensor, right: Tensor) -> Tensor:
    """Compare aligned views. A missing head on either side selects body cosine."""
    with torch.autocast(left.device.type, enabled=False):
        left, right = left.float(), right.float()
        width = (left.shape[-1] - 1) // 2
        lb, lh, lv = left.split((width, width, 1), -1)
        rb, rh, rv = right.split((width, width, 1), -1)
        # Each real view is L2-normalized; an absent head is the zero vector.
        body = torch.einsum(equation, lb, rb)
        head = torch.einsum(equation, lh, rh)
        both = torch.einsum(equation, lv, rv).bool()
        return torch.where(both, (body + head) * 0.5, body)


@torch.no_grad()
def crop_representation(
    body: Tensor, head: Tensor, head_valid: Tensor, weights: tuple[Tensor, Tensor]
) -> Tensor:
    """Return [N, 2D+1]: normalized body, normalized head and head validity.

    Each native vector is normalized before its own view projection and the
    learned vector is normalized again. ``weights`` holds (body, head)
    ``[256, 768]`` matrices.
    """
    views = []
    for i, values in enumerate((body, head)):
        values = F.normalize(values.float(), dim=-1)
        values = F.normalize(
            F.linear(values, weights[i].to(values.device, torch.float32)), dim=-1
        )
        views.append(values)
    return torch.cat(
        (*views, head_valid[:, None].to(views[0].device, torch.float32)), dim=-1
    )


def identity_training_settings(settings: dict) -> dict:
    """Validate the complete per-view contrastive optimizer configuration."""
    if not isinstance(settings, dict) or set(settings) != set(IDENTITY_TRAINING_KEYS):
        raise ValueError(
            "coarse.train.identity requires exactly "
            f"{', '.join(IDENTITY_TRAINING_KEYS)}"
        )
    for key in ("epochs", "max_identities_per_step", "crops_per_identity"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"coarse.train.identity.{key} must be a positive integer")
    for key in ("lr", "temperature"):
        if type(settings[key]) not in (int, float) or settings[key] <= 0:
            raise ValueError(f"coarse.train.identity.{key} must be positive")
    if (
        type(settings["weight_decay"]) not in (int, float)
        or settings["weight_decay"] < 0
    ):
        raise ValueError("coarse.train.identity.weight_decay must be nonnegative")
    from rcr.common.protocol import validation_epochs

    validation_epochs(settings)
    return dict(settings)


def identity_training_pools(
    slots: Tensor, labels: Tensor, head_valid: Tensor
) -> list[list[np.ndarray]]:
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
    body: Tensor,
    head: Tensor,
    labels: Tensor,
    tables: list[list[np.ndarray]],
    seed: int,
    settings: dict,
    device: str | torch.device,
    *,
    run: TrainingRun,
    validate=None,
) -> dict:
    """Per-view supervised contrastive training of the two shared projections."""
    from rcr.common.protocol import require_training

    require_training()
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
                len(pools),
                min(settings["max_identities_per_step"], len(pools)),
                replace=False,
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
        loop.loss_terms = {
            f"{name}_contrastive": float(value.detach())
            for name, value in zip(("body", "head"), losses, strict=True)
        }
        return torch.stack(losses).mean()

    import math

    counts = [len(table) for table in tables]
    steps_per_epoch = math.ceil(max(counts) / settings["max_identities_per_step"])
    run.epochs = settings["epochs"]
    curve = loop.extra.get("loss", torch.zeros(0))
    for epoch in range(loop.first_epoch, settings["epochs"] + 1):
        part = loop.optimize_epoch(
            epoch, lambda: list(range(steps_per_epoch)), compute_loss
        )
        # Resume after the last batch but before validation retains the prior curve.
        curve = torch.cat((curve, part))
        metrics = None
        if validate is not None and epoch in settings["validation_epochs"]:
            from rcr.common.runtime import isolated_evaluation

            with isolated_evaluation(models, rng):
                weights = {
                    name: m.weight.detach().cpu().clone()
                    for name, m in zip(("body", "head"), models, strict=True)
                }
                metrics = validate(epoch, weights)
        loop.finish_epoch(
            epoch, float(part.mean()), extra={"loss": curve}, validation=metrics
        )
    return {
        "body": models[0].weight.detach().cpu().clone(),
        "head": models[1].weight.detach().cpu().clone(),
    }, {
        "loss_first_last_20": [float(curve[:20].mean()), float(curve[-20:].mean())],
        "train_identity_counts": [len(table) for table in tables],
        "epochs": settings["epochs"],
        "steps_per_epoch": steps_per_epoch,
        "steps": settings["epochs"] * steps_per_epoch,
    }
