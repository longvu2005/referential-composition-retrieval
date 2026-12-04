"""Train grounding, crop identity, coarse identity, context and global state."""

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from rcr.common.tensor_checks import check_tensor, checked
from rcr.proposed.cache.native import NativeTargetBatch
from rcr.proposed.cache.store import SceneTargetBatch
from rcr.proposed.contracts import DEFAULT_TAU_BG
from rcr.proposed.identity import identity_similarity, select_identity_observations
from rcr.proposed.matching import ownership_log_probs
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.scores import (
    CONTEXT_CENTER,
    CONTEXT_STD,
    DEFAULT_CONTEXT_WEIGHT,
    DEFAULT_COVERAGE_WEIGHT,
    bounded_context,
    identity_scores_paired,
    linear_score_components,
)

FINE_COUNT_FIELDS = (
    "fine_effective_pairs",
    "fine_effective_queries",
)


def loss_settings(config: dict) -> dict:
    """Resolve one objective; reject stale keys and invalid weights before training."""
    defaults = {
        "grounding_weight": 1.0,
        "identity_weight": 0.1,
        "coarse_weight": 1.0,
        "context_weight": 1.0,
        "context_rejection_weight": 0.0,
        "context_reciprocal_weight": 0.0,
        "context_range_weight": 0.0,
        "context_temperature": 0.1,
        "state_weight": 1.0,
        "identity_temperature": 0.1,
        "coarse_temperature": 0.1,
        "state_temperature": 0.1,
    }
    if unknown := config.keys() - defaults.keys():
        raise ValueError(f"unknown loss settings: {', '.join(sorted(unknown))}")
    settings = {**defaults, **config}
    for key, value in settings.items():
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or (value <= 0 if key.endswith("temperature") else value < 0)
        ):
            raise ValueError(
                f"invalid loss.{key}: weights must be nonnegative "
                "and temperatures positive"
            )
    if not any(
        value
        for key, value in settings.items()
        if key
        in {
            "grounding_weight",
            "identity_weight",
            "coarse_weight",
            "context_weight",
            "state_weight",
        }
    ):
        raise ValueError("at least one loss weight must be positive")
    return settings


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


def _ranking_pairs(positive: Tensor, valid: Tensor) -> Tensor:
    return (positive & valid)[:, :, None] & (~positive & valid)[:, None, :]


@checked
def retrieval_loss(
    scores: Tensor,
    positive: Tensor,
    valid_mask: Tensor | None = None,
):
    """Mean pairwise softplus per query, then mean over queries with both labels.

    Every positive must outrank every eligible negative. Positives never compete
    against one another. Invalid entries are removed before arithmetic, including
    the differentiable zero returned when no pair is available.
    """
    valid = (
        torch.ones_like(positive, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.bool()
    )
    return _pairwise_loss(scores, valid, _ranking_pairs(positive.bool(), valid))


def _pairwise_loss(scores, valid, pairs):
    scores = scores.float().masked_fill(~valid, 0)
    check_tensor(
        torch.isfinite(scores).all(), "ranking loss requires finite eligible scores"
    )
    difference = scores[:, None, :] - scores[:, :, None]
    pair_loss = F.softplus(difference).masked_fill(~pairs, 0)
    counts = pairs.sum((1, 2))
    per_query = pair_loss.sum((1, 2)) / counts.clamp_min(1)
    return per_query.sum() / (counts > 0).sum().clamp_min(1)


@checked
def rejection_hinge_loss(
    base_scores: Tensor,
    context_contribution: Tensor,
    positive: Tensor,
    valid_mask: Tensor,
    temperature: float = 0.1,
    *,
    protect_base_order: bool = False,
) -> Tensor:
    """Penalize context only when it worsens a Full Positive/wrong-ID ordering.

    ``base_scores`` is binding_scale * B + a_train * C; its entire margin is
    detached. ``context_contribution`` already includes b_train. Valid pairs,
    including zero hinges, use the same per-query reduction as retrieval_loss.
    """
    valid = valid_mask.bool()
    base = base_scores.detach().float().masked_fill(~valid, 0)
    context = context_contribution.float().masked_fill(~valid, 0)
    check_tensor(
        torch.isfinite(base).all() & torch.isfinite(context).all(),
        "rejection hinge requires finite eligible scores",
    )
    positive = positive.bool() & valid
    pairs = positive[:, :, None] & (valid & ~positive)[:, None]
    gap = base[:, :, None] - base[:, None, :]
    if protect_base_order:
        pairs = pairs & (gap > 0)
    margin = gap.clamp_min(0)
    residual = context[:, None, :] - context[:, :, None]
    pair_loss = F.relu(residual - margin).masked_fill(~pairs, 0) / temperature
    counts = pairs.sum((1, 2))
    per_query = pair_loss.sum((1, 2)) / counts.clamp_min(1)
    return per_query.sum() / (counts > 0).sum().clamp_min(1)


def reciprocal_context_loss(logits, coverage, indices):
    """Compare both images per condition and both conditions per image."""
    aa, ab, ba, bb = logits.flatten()[indices].unbind(1)
    valid = (coverage.flatten()[indices] > 0).all(1)
    gaps = torch.stack((aa - ab, bb - ba, aa - ba, bb - ab), dim=1)
    losses = F.softplus(-gaps).mean(1).masked_fill(~valid, 0)
    return losses.sum() / valid.sum().clamp_min(1)


def _context_scores(
    model,
    query,
    batch,
    patch_hw,
    batch_size,
    *,
    eligible=None,
    positions_cpu=None,
):
    """Score eligible candidates with predicted query membership and target matches."""
    queries, candidates = batch["positive_mask"].shape
    pairs = queries * candidates
    names = [
        "target_scene",
        "target_persons",
        "target_boxes",
        "target_mask",
    ]
    targets = tuple(
        batch[name]
        if isinstance(batch[name], SceneTargetBatch)
        else batch[name].flatten(0, 1)
        for name in names
    )
    native = batch["fafa_targets"]
    if isinstance(native, Tensor):
        native = native.flatten(0, 1)
    pooling = batch["fafa_pooling"]
    device = query.reference.device
    if positions_cpu is None:
        positions_cpu = (
            torch.arange(pairs)
            if eligible is None
            else eligible.detach().cpu().flatten().nonzero().flatten()
        )
    positions = positions_cpu.to(device, non_blocking=True)
    if "context_layout" in batch:
        last_column = batch["context_layout"]["widths"]
    else:
        masks_cpu = batch["target_mask"].detach().flatten(0, 1).cpu()
        last_column = (
            torch.where(masks_cpu, torch.arange(masks_cpu.shape[1]), -1).amax(1) + 1
            if masks_cpu.shape[1]
            else torch.zeros(pairs, dtype=torch.long)
        )

    def score_pairs(indices, scene, semantic, boxes, assignment, body):
        return model.score_aligned_context(
            query.index_select(indices),
            scene,
            semantic,
            boxes,
            assignment,
            patch_hw,
            body=body,
        )

    context, coverage, binding = [], [], []
    for start in range(0, len(positions_cpu), batch_size):
        cpu_rows = positions_cpu[start : start + batch_size]
        rows = positions[start : start + batch_size]
        width = int(last_column[cpu_rows].max())
        chunk = []
        for name, value in zip(names, targets, strict=True):
            if isinstance(value, SceneTargetBatch):
                chunk.append(value.load(cpu_rows).to(device, non_blocking=True).float())
                continue
            value = value if name == "target_scene" else value[:, :width]
            index = cpu_rows if value.device.type == "cpu" else rows
            chunk.append(value.index_select(0, index).to(device, non_blocking=True))
        scene, persons, boxes, mask = chunk
        if isinstance(native, NativeTargetBatch):
            native_chunk = native.select(cpu_rows, width)
        else:
            index = cpu_rows if native.device.type == "cpu" else rows
            native_chunk = native[:, :width].index_select(0, index)
        indices = rows // candidates
        selected = query.index_select(indices)
        bounded = "context_base" in batch
        with torch.autocast(device.type, enabled=False) if bounded else nullcontext():
            projected = persons.float() if bounded else persons
            semantic, target_identity = model.encode_persons(
                projected.masked_fill(~mask[..., None], 0), target_context=True
            )
        matching = model.match_target(selected, target_identity, boxes, mask)
        body = None
        if model.context_topk:
            poolings, body = model.fafa_evidence(
                selected, native_chunk, matching, return_body=True
            )
        else:
            poolings = model.fafa_evidence(selected, native_chunk, matching)
        inputs = (indices, scene, semantic, boxes, matching.indices, body)
        if len(positions_cpu) > batch_size and torch.is_grad_enabled():
            values = checkpoint(score_pairs, *inputs, use_reentrant=False)
        else:
            values = score_pairs(*inputs)
        context.append(values)
        coverage.append(matching.coverage)
        binding.append(poolings[pooling])
    shape = (queries, candidates)
    if not context:
        zero = query.reference.sum() * 0
        return (
            zero.expand(shape),
            zero.detach().expand(shape),
            zero.detach().expand(shape),
        )

    def scatter(chunks):
        values = torch.cat(chunks)
        output = values.new_zeros(pairs)
        return output.index_copy(0, positions, values).unflatten(0, shape)

    return scatter(context), scatter(coverage), scatter(binding)


def _fda_pair_error(binding: Tensor, pairs: Tensor) -> Tensor:
    """Share of eligible (positive, negative) pairs that FDA alone ranks wrong or ties.

    This is the headroom the context scorer can correct. It uses the same
    eligible pairs as the context ranking loss and carries no gradient.
    """
    wrong = (binding[:, None, :] >= binding[:, :, None]) & pairs
    return (wrong.sum() / pairs.sum().clamp_min(1)).detach()


@checked
def compute_loss(
    model: RCRModel,
    batch: dict[str, Tensor | dict | str | NativeTargetBatch],
    patch_hw: tuple[int, int],
    *,
    grounding_weight: float,
    identity_weight: float,
    coarse_weight: float,
    context_weight: float,
    state_weight: float,
    identity_temperature: float,
    coarse_temperature: float,
    state_temperature: float,
    context_rejection_weight: float = 0.0,
    context_reciprocal_weight: float = 0.0,
    context_range_weight: float = 0.0,
    context_temperature: float = 0.1,
    context_score_weight: float = DEFAULT_CONTEXT_WEIGHT,
    coverage_score_weight: float = DEFAULT_COVERAGE_WEIGHT,
    context_batch_size: int = 64,
    tau_bg: float = DEFAULT_TAU_BG,
    context_center: float = CONTEXT_CENTER,
    context_scale: float = CONTEXT_STD,
):
    """Train semantic context on covered, same-ID candidates using predicted matches."""
    if (
        context_weight
        and not {"fafa_query", "fafa_targets", "fafa_pooling"} <= batch.keys()
    ):
        raise ValueError(
            "context ranking requires native FAFA tokens in the batch; "
            "build it with fafa_pooling"
        )
    if context_weight:
        precision = (
            torch.autocast(batch["query_persons"].device.type, enabled=False)
            if "context_base" in batch
            else nullcontext()
        )
        with precision:
            query = model.encode_query(
                batch["query_scene"],
                batch["query_persons"],
                batch["query_boxes"],
                batch["selections"],
                batch["change"],
                batch["subject_pos"],
                patch_hw,
                selection_mask=batch.get("selection_mask"),
                change_mask=batch.get("change_mask"),
                query_person_mask=batch.get("query_person_mask"),
                subject_mask=batch.get("subject_mask"),
                subject_token_mask=batch.get("subject_token_mask"),
                subject_ids=batch.get("subject_ids"),
                fafa_query=batch["fafa_query"],
                tau_bg=tau_bg,
            )
        logits, query_identity = query.logits, query.identity
    else:
        # Reuse the coarse query path; warmup needs no composition or fine matching.
        mask = batch["query_person_mask"][..., None]
        logits, query_identity = model.encode_grounded_identity(
            batch["query_scene"],
            batch["query_persons"].masked_fill(~mask, 0),
            batch["query_boxes"].masked_fill(~mask, 0),
            batch["selections"],
            patch_hw,
            selection_mask=batch.get("selection_mask"),
        )
    positive = batch["positive_mask"]
    identity_positive = batch["identity_positive_mask"]
    check_tensor(
        ~(positive & ~identity_positive).any(),
        "every Full Positive must also be an identity positive",
    )
    zero = query_identity.new_zeros(())
    ground, identity, coarse, context, state = [zero] * 5
    semantic = rejection = reciprocal = logit_range = saturated = zero
    context_active = rejection_active = fda_error = zero.detach()
    fine_counts = None
    hard_count = random_count = 0
    target_identity = None
    if identity_weight or coarse_weight:
        persons = batch["target_persons"]
        if "target_layout" in batch:
            positions = batch["target_layout"]["positions"].to(
                persons.device, non_blocking=True
            )
            projected_identity = model.encode_identity(
                persons.flatten(0, 2).index_select(0, positions)
            )
            target_identity = (
                projected_identity.new_zeros(
                    (batch["target_mask"].numel(), projected_identity.shape[-1])
                )
                .index_copy(0, positions, projected_identity)
                .reshape(*batch["target_mask"].shape, projected_identity.shape[-1])
            )
        else:
            target_identity = model.encode_identity(
                persons.masked_fill(~batch["target_mask"][..., None], 0)
            )

    if grounding_weight:
        ground = grounding_loss(
            logits,
            batch["grounding_targets"],
            batch["query_identity_labels"] >= 0,
            batch.get("subject_mask"),
            batch["query_person_mask"],
            batch.get("grounding_disjoint_heads"),
        )

    if identity_weight:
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

    if coarse_weight:
        # Reuse the exact inference identity scorer without an unnecessary BxB
        # cross-query gallery. No state/relation label enters this identity task.
        with torch.autocast(query_identity.device.type, enabled=False):
            coarse_scores = identity_scores_paired(
                query_identity,
                logits.float(),
                target_identity,
                batch["target_mask"],
                body_head=model.body_head,
                query_mask=batch["query_person_mask"],
                subject_mask=batch.get("subject_mask"),
            )
        valid = batch["query_person_mask"].any(-1)[:, None] & batch["target_mask"].any(
            -1
        )
        if "subject_mask" in batch:
            valid = valid & batch["subject_mask"].any(-1)[:, None]
        coarse = (
            retrieval_loss(coarse_scores / coarse_temperature, identity_positive, valid)
            + query_identity.sum() * 0
        )

    if context_weight:
        semantic_pairs = batch.get("semantic_pair_mask")
        eligible = identity_positive
        if semantic_pairs is not None:
            eligible = semantic_pairs.any(1) | semantic_pairs.any(2)
        if context_rejection_weight:
            eligible = eligible | positive | batch["hard_identity_negative_mask"]
        raw_context, coverage, binding = _context_scores(
            model,
            query,
            batch,
            patch_hw,
            context_batch_size,
            eligible=eligible,
            positions_cpu=(
                batch["context_layout"][
                    "rejection_rows" if context_rejection_weight else "identity_rows"
                ]
                if "context_layout" in batch
                else None
            ),
        )
        bounded = "context_base" in batch
        if bounded:
            base = batch["context_base"]
            residual = bounded_context(
                raw_context,
                coverage,
                context_score_weight,
                context_center,
                context_scale,
            )
            logits = (raw_context.float() - context_center) / context_scale
            covered = eligible & (coverage > 0)
            count = covered.sum().clamp_min(1)
            saturated = ((logits.abs() >= 2) & covered).sum() / count
            if context_range_weight:
                outside = (logits.abs() - 1.5).clamp_min(0).square()
                logit_range = outside.masked_fill(~covered, 0).sum() / count
            if context_reciprocal_weight and "reciprocal_indices" in batch:
                reciprocal = reciprocal_context_loss(
                    logits, coverage, batch["reciprocal_indices"]
                )
        else:
            scores = linear_score_components(
                binding,
                raw_context,
                coverage,
                model.binding_scale,
                context_score_weight,
                coverage_score_weight,
            )
            base = (
                model.binding_scale.float() * binding.float() + scores["coverage_bonus"]
            )
            residual = scores["context_contribution"]
        valid = identity_positive & (coverage > 0)
        pairs = _ranking_pairs(positive.bool(), valid)
        if semantic_pairs is not None:
            pairs = pairs & semantic_pairs
        semantic_scores = (base.detach() + residual) / context_temperature
        semantic = _pairwise_loss(semantic_scores, valid, pairs)
        fda_error = _fda_pair_error(binding, pairs)
        counts = pairs.sum((1, 2))
        active = counts > 0
        fine_counts = torch.stack((counts, active), dim=1)
        context = (
            semantic
            + context_reciprocal_weight * reciprocal
            + context_range_weight * logit_range
        )
        context_active = active.float().mean()
        if context_rejection_weight:
            hard = batch["hard_identity_negative_mask"].bool()
            check_tensor(
                ~(hard & identity_positive).any(),
                "rejection negatives must lack required identities",
            )
            rejection_valid = (positive | hard) & (coverage > 0)
            rejection = rejection_hinge_loss(
                base,
                residual,
                positive,
                rejection_valid,
                context_temperature,
                protect_base_order=bounded,
            )
            context = context + context_rejection_weight * rejection
            wrong_id_pairs = _ranking_pairs(positive.bool(), rejection_valid)
            if bounded:
                wrong_id_pairs = wrong_id_pairs & (base[:, :, None] > base[:, None, :])
            rejection_active = wrong_id_pairs.any((1, 2)).float().mean()

    if state_weight:
        text_state = model.encode_text_state(batch["change_global"])
        image_state = model.encode_image_state(batch["target_global"])
        state_scores = torch.einsum("bd,bcd->bc", text_state, image_state)
        state = retrieval_loss(
            state_scores / state_temperature, positive, identity_positive
        )

    total = (
        grounding_weight * ground
        + identity_weight * identity
        + coarse_weight * coarse
        + context_weight * context
        + state_weight * state
    )
    return total, {
        "grounding": ground.detach(),
        "identity": identity.detach(),
        "coarse": coarse.detach(),
        "context": context.detach(),
        "context_semantic": semantic.detach(),
        "context_rejection": rejection.detach(),
        "context_reciprocal": reciprocal.detach(),
        "context_range": logit_range.detach(),
        "context_saturated_fraction": saturated.detach(),
        "context_fda_error": fda_error,
        "state": state.detach(),
        "context_active_fraction": context_active.detach(),
        "context_rejection_active_fraction": rejection_active.detach(),
        "identity_hard_crops": hard_count,
        "identity_random_crops": random_count,
        "identity_supplemental_crops": hard_count + random_count,
        **({"fine_pair_counts": fine_counts} if fine_counts is not None else {}),
    }
