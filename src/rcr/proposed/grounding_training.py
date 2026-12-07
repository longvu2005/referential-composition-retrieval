"""Fit SubjectGrounding from aligned labels on the TRAIN split."""

import math

import torch
from torch.nn.utils.rnn import pad_sequence

from rcr.common.data import inference_sample
from rcr.proposed.matching import ownership_log_probs
from rcr.proposed.nn.grounding import SubjectGrounding


def grounding_training_settings(settings):
    keys = ("epochs", "batch_size", "lr", "weight_decay")
    if not isinstance(settings, dict) or set(settings) != set(keys):
        raise ValueError(f"train.grounding requires exactly {', '.join(keys)}")
    for key in ("epochs", "batch_size"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"train.grounding.{key} must be a positive integer")
    for key in ("lr", "weight_decay"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"train.grounding.{key} must be finite and nonnegative")
    if settings["lr"] == 0:
        raise ValueError("train.grounding.lr must be positive")
    return dict(settings)


def grounding_examples(samples, cache, labels_for):
    """Use background for known bystanders and ignore unknown or ambiguous slots."""
    examples = []
    for sample in samples:
        image = cache.by_id[sample["query_image_id"]]
        owners = {}
        for role, subject in enumerate(sample["subjects"], start=1):
            for identity in {str(pid) for pid in subject["identity_ids"]}:
                owners[identity] = -1 if identity in owners else role
        targets = torch.tensor(
            [
                -1 if identity is None else owners.get(identity, 0)
                for identity in labels_for(image)
            ],
            dtype=torch.long,
        )
        if targets.ge(0).any():
            examples.append((inference_sample(sample), image, targets))
    return examples


def grounding_loss(logits, subjects, valid, targets):
    """Balance known owner classes within each query, including background."""
    log_probs = ownership_log_probs(logits, subjects, valid)
    classes = torch.arange(log_probs.shape[1], device=logits.device)
    labels = (targets[:, None] == classes[None, :, None]) & valid[:, None]
    counts = labels.sum(dim=-1)
    per_class = -log_probs.masked_fill(~labels, 0).sum(dim=-1) / counts.clamp_min(1)
    per_query = per_class.sum(dim=-1) / counts.gt(0).sum(dim=-1).clamp_min(1)
    return per_query.sum() / labels.any(dim=(1, 2)).sum().clamp_min(1)


def fit_grounding(
    samples, cache, text_cache, labels_for, seed, config, settings, device
):
    """Initialize a new grounding model and fit it on every supervised TRAIN query."""
    settings = grounding_training_settings(settings)
    examples = grounding_examples(samples, cache, labels_for)
    if not any(targets.gt(0).any() for _, _, targets in examples):
        raise ValueError("grounding fit needs at least one aligned Subject in TRAIN")

    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = SubjectGrounding(**config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        losses = []
        batches = torch.randperm(len(examples), generator=shuffle)
        for indices in batches.split(settings["batch_size"]):
            rows, images, labels = zip(
                *(examples[i] for i in indices.tolist()), strict=True
            )
            evidence = cache.load_evidence(torch.tensor(images)).to(device)
            text = {
                key: value.to(device) for key, value in text_cache.batch(rows).items()
            }
            targets = pad_sequence(labels, batch_first=True, padding_value=-1)
            logits = model(evidence, text["selections"], text["selection_mask"])
            loss = grounding_loss(
                logits,
                text["subject_mask"],
                evidence.roi_mask.any(-1),
                targets.to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        mean_loss = float(torch.stack(losses).mean())
        if not math.isfinite(mean_loss):
            raise FloatingPointError("grounding loss became non-finite")
        history.append(mean_loss)
        print(
            f"Grounding epoch {epoch}/{settings['epochs']} loss={mean_loss:.4f}",
            flush=True,
        )

    return {
        "config": dict(config),
        "state": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
    }, {
        "queries": len(examples),
        "epochs": settings["epochs"],
        "loss": history,
    }
