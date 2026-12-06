"""Warm-up ownership/identity losses and raw context pairwise supervision."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from rcr.common.tensor_checks import check_tensor, checked
from rcr.proposed.identity import identity_similarity, select_identity_observations
from rcr.proposed.matching import ownership_log_probs


def loss_settings(config):
    defaults = {
        "grounding_weight": 1.0,
        "identity_weight": 0.1,
        "identity_temperature": 0.1,
        "context_weight": 1.0,
        "context_temperature": 0.12,
    }
    if config.keys() - defaults.keys():
        raise ValueError(
            f"unknown loss settings: {sorted(config.keys() - defaults.keys())}"
        )
    result = {**defaults, **config}
    for key, value in result.items():
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or (key.endswith("temperature") and value == 0)
        ):
            raise ValueError(f"invalid loss.{key}")
    return result


@checked
def grounding_loss(
    logits: Tensor,
    targets: Tensor,
    known: Tensor,
    subjects: Tensor | None,
    person_mask: Tensor,
    weak_negative: Tensor | None = None,
) -> Tensor:
    """Owner NLL balanced over represented known classes within each query."""
    log_prob = ownership_log_probs(logits, subjects, person_mask)
    known = known & person_mask
    positive = targets.bool()
    if subjects is not None:
        positive = positive & subjects[:, :, None]
    check_tensor(
        ~((positive.sum(1) > 1) & known).any(),
        "a known crop cannot belong to multiple Subjects",
    )
    labels = (
        torch.cat((~positive.any(1, keepdim=True), positive), dim=1) & known[:, None]
    )
    counts = labels.sum(-1)
    per_class = -log_prob.masked_fill(~labels, 0).sum(-1) / counts.clamp_min(1)
    per_query = per_class.sum(1) / (counts > 0).sum(1).clamp_min(1)
    active = known.any(1)
    if weak_negative is not None:
        excluded = weak_negative.bool() & (person_mask & ~known)[:, None]
        if subjects is not None:
            excluded = excluded & subjects[:, :, None]
        weak = excluded.any(1)
        # Background is always allowed. Log-space marginalization also works
        # when a very confident excluded role has rounded probability one.
        allowed_roles = log_prob[:, 1:].masked_fill(excluded, -torch.inf)
        allowed = torch.cat((log_prob[:, :1], allowed_roles), dim=1)
        weak_nll = -allowed.logsumexp(1).masked_fill(~weak, 0)
        per_query = per_query + 0.2 * weak_nll.sum(1) / weak.sum(1).clamp_min(1)
        active = active | weak.any(1)
    return per_query.sum() / active.sum().clamp_min(1)


def identity_loss(
    identity: Tensor, labels: Tensor, temperature=0.1, *, body_head=False
) -> Tensor:
    """Supervised contrastive loss; anchors without a positive are ignored."""
    keep = labels != -1
    # Keep a fixed tensor shape. Boolean indexing CUDA tensors would first
    # synchronize to discover the number of known observations.
    identity = identity.float().masked_fill(~keep[..., None], 0)
    if len(identity) < 2:
        return identity.sum() * 0

    similarity = (
        identity_similarity(
            "ad,td->at", identity, identity, body_head=body_head, normalize=True
        )
        / temperature
    )
    diagonal = torch.eye(len(identity), device=identity.device, dtype=torch.bool)
    valid = keep[:, None] & keep[None] & ~diagonal
    positive = labels[:, None].eq(labels[None]) & valid
    masked_similarity = similarity.masked_fill(~valid, -torch.inf)
    # Unknown/sole-known rows have no keys. A neutral denominator avoids NaN
    # gradients from logsumexp(-inf), while those rows still contribute zero.
    masked_similarity = masked_similarity.masked_fill(~valid.any(1, keepdim=True), 0)
    log_probability = masked_similarity - torch.logsumexp(
        masked_similarity, dim=1, keepdim=True
    )
    counts = positive.sum(1)
    valid = counts > 0
    per_anchor = -(
        log_probability.masked_fill(~positive, 0).sum(1) / counts.clamp_min(1)
    )
    return per_anchor.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def _identity_objective(
    model, batch, query_identity, target_identity, identity_temperature
):
    hard_count = random_count = 0
    layout = batch.get("identity_layout")
    layout = layout if layout is not None and layout.current(batch) else None
    source = layout.host if layout is not None else batch
    query_keep, target_keep = (
        source["query_identity_mask"],
        source["target_identity_mask"],
    )
    labels = [
        source["query_identity_labels"][query_keep],
        source["target_identity_labels"][target_keep],
    ]

    def take(values, indices):
        return values.index_select(0, indices.to(values.device, non_blocking=True))

    features = (
        [
            take(
                query_identity.flatten(0, 1),
                layout.positions["query_identity_mask"],
            ),
            take(
                target_identity.flatten(0, 2),
                layout.positions["target_identity_mask"],
            ),
        ]
        if layout is not None
        else [query_identity[query_keep], target_identity[target_keep]]
    )
    if "identity_sampling" in batch:
        hard, extra = select_identity_observations(
            query_identity,
            target_identity,
            batch,
            batch["identity_sampling"],
            body_head=model.body_head,
        )
        target_flat = target_identity.flatten(0, 2)
        # Index selection is detached; these gathers preserve head/projection
        # gradients. A crop present in targets needs no extra identity encode.
        features.append(take(target_flat, hard))
        target_labels = torch.full_like(source["target_identity_labels"], -1)
        target_labels.view(-1)[source["supplemental_target_indices"]] = source[
            "supplemental_target_labels"
        ]
        labels.append(target_labels.flatten()[hard])
        reused = source["extra_identity_target_indices"][extra]
        in_target = reused >= 0
        features.append(take(target_flat, reused[in_target]))
        if extra.numel():
            extra_labels = source["extra_identity_labels"][extra]
            labels.extend((extra_labels[in_target], extra_labels[~in_target]))
            outside = extra[~in_target]
            if outside.numel():
                features.append(
                    model.encode_identity(
                        take(batch["extra_identity_persons"], outside)
                    )
                )
            else:
                features.append(target_flat[:0])
        hard_count, random_count = hard.numel(), extra.numel()
    elif source.get("extra_identity_labels", labels[0][:0]).numel():
        labels.append(source["extra_identity_labels"])
        features.append(model.encode_identity(batch["extra_identity_persons"]))
        random_count = batch["extra_identity_labels"].numel()
    identity = identity_loss(
        torch.cat(features),
        torch.cat(labels).to(query_identity.device, non_blocking=True),
        identity_temperature,
        body_head=model.body_head,
    )
    return identity, hard_count, random_count


def compute_loss(model, batch, weights):
    """Stage A supervises only verified ownership and the existing ID metric."""
    logits, query_identity = model.encode_grounded_identity(
        batch["query_evidence"],
        batch["query_persons"],
        batch["query_person_mask"],
        batch["selections"],
        batch["selection_mask"],
    )
    valid_regions = batch["query_person_mask"] & batch["query_evidence"].roi_mask.any(
        -1
    )
    ground = grounding_loss(
        logits,
        batch["grounding_targets"],
        batch["query_identity_labels"] >= 0,
        batch["subject_mask"],
        valid_regions,
        batch["grounding_disjoint_heads"],
    )
    mask = batch["target_mask"]
    positions = batch["target_identity_positions"]
    projected = model.encode_identity(batch["target_identity_features"].float())
    targets = projected.new_zeros(mask.numel(), projected.shape[-1]).index_copy(
        0, positions, projected
    )
    identity, hard, extra = _identity_objective(
        model,
        batch,
        query_identity,
        targets.reshape(*mask.shape, model.identity_width),
        weights["identity_temperature"],
    )
    total = weights["grounding_weight"] * ground + weights["identity_weight"] * identity
    return total, {
        "loss": total.detach(),
        "grounding": ground.detach(),
        "identity": identity.detach(),
        "identity_hard_crops": hard,
        "identity_extra_crops": extra,
    }


def _context_scores(model, batch, device, chunk_size):
    text = {
        key: value.to(device, non_blocking=True) for key, value in batch["text"].items()
    }
    context = model.prepare_context(
        text,
        batch["reference"].to(device),
        batch["membership"].to(device, non_blocking=True),
        batch["reference_rows"].to(device),
    )

    def score(query_rows, targets, target_rows, assigned):
        return model.score_aligned_context(
            context, targets, query_rows, target_rows, assigned
        )

    logits = []
    for rows in batch["score_rows"].split(chunk_size):
        targets, inverse = rows[:, 1].unique(sorted=True, return_inverse=True)
        # Gather on CPU before transfer. Exact same-image text contrasts reuse
        # target evidence and identity indices within the chunk.
        args = (
            rows[:, 0].to(device),
            batch["target"].index_select(targets).to(device),
            inverse.to(device),
            batch["assignment"][targets][inverse].to(device),
        )
        if model.training and len(batch["score_rows"]) > chunk_size:
            logits.append(checkpoint(score, *args, use_reentrant=False))
        else:
            logits.append(score(*args))
    return torch.cat(logits)


def pairwise_context_loss(scores, pairs, temperature):
    """Use raw H for both image and verified text contrasts."""
    positive, negative, kind = pairs.unbind(-1)
    margins = scores[positive].float() - scores[negative].float()
    values = F.softplus(-margins / temperature)
    image, text = kind == 0, kind == 1

    def average(mask):
        return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)

    image_loss, text_loss = average(image), average(text)
    total = (image_loss + text_loss) / (image.any().int() + text.any().int()).clamp_min(
        1
    )
    return total, image_loss, text_loss


def compute_context_loss(model, batch, weights, device, chunk_size):
    scores = _context_scores(model, batch, device, chunk_size)
    pairs = batch["pairs"].to(device)
    context, image, text = pairwise_context_loss(
        scores, pairs, weights["context_temperature"]
    )
    loss = context * weights["context_weight"]
    return loss, {
        "loss": loss.detach(),
        "context": context.detach(),
        "image_contrast": image.detach(),
        "text_contrast": text.detach(),
        "image_pairs": (pairs[:, 2] == 0).sum(),
        "text_pairs": (pairs[:, 2] == 1).sum(),
    }
