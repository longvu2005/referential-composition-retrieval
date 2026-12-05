"""Retrieval helpers shared by training-time evaluation and the CLI."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from tqdm import tqdm

from rcr.common.data import inference_samples
from rcr.common.runtime import derived_generator, evaluating
from rcr.common.tensor_checks import check_tensor, checked, cpu_tensors
from rcr.proposed.contracts import (
    CONTEXT_SCALE_DEFAULTS,
    DEFAULT_TAU_BG,
    OWNERSHIP_BACKGROUND_LOGIT,
)
from rcr.proposed.matching import PersonMatching
from rcr.proposed.scores import (
    BOUNDED_SCORE_MODE,
    CONTEXT_CENTER,
    CONTEXT_STD,
    DEFAULT_CONTEXT_WEIGHT,
    DEFAULT_COVERAGE_WEIGHT,
    FINE_SCORE_MODE,
    FINE_SCORE_MODES,
    POOLING_MODES,
    bounded_context,
    combine_scores,
    context_scale_settings,
    identity_scores_batched,
    linear_score_components,
    pool_fafa_scores,
)

SCORE_SCHEMA_VERSION = 6
SCORE_EPS = 1e-6
DEFAULT_FINE_COARSE_WEIGHT = 0.15
if TYPE_CHECKING:
    from rcr.proposed.cache.store import GalleryCache
    from rcr.proposed.nn.encoders import QueryTextCache


def _coarse_scores_chunked(
    query_identity: Tensor,
    logits: Tensor,
    query_mask: Tensor,
    gallery_batches: list[tuple[Tensor, Tensor]],
    batch_size: int,
    *,
    body_head=False,
) -> Tensor:
    """Score the entire gallery with bounded accelerator working memory."""

    single = query_identity.ndim == 2
    if single:
        query_identity, logits, query_mask = (
            value[None] for value in (query_identity, logits, query_mask)
        )
    num_images = sum(len(identity) for identity, _ in gallery_batches)
    scores = query_identity.new_empty(len(query_identity), num_images)
    offset = 0
    for identity_cpu, mask_cpu in gallery_batches:
        for start in range(0, len(identity_cpu), batch_size):
            stop = min(start + batch_size, len(identity_cpu))
            identity = identity_cpu[start:stop].to(
                query_identity.device, non_blocking=True
            )
            mask = mask_cpu[start:stop].to(query_identity.device, non_blocking=True)
            scores[:, offset + start : offset + stop] = identity_scores_batched(
                query_identity,
                logits,
                identity,
                mask,
                query_mask=query_mask,
                body_head=body_head,
            )
            del identity, mask
        offset += len(identity_cpu)
    return scores[0] if single else scores


def _available_cache_bytes(device):
    free, _ = torch.cuda.mem_get_info(device)
    reusable = max(
        0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    )
    return (free + reusable) // 2


def _gallery_output_device(
    cache, model, device, batch_size, image_indices, state, budget_mib
):
    """Choose residency from CPU mask metadata before any projected tensor copy."""
    if device.type != "cuda" or not budget_mib:
        return torch.device("cpu")
    mask = cache.mask[image_indices]
    size = 0
    for part in mask.split(batch_size):
        columns = int(part.any(0).sum())
        size += len(part) * columns * (4 * model.identity_width + 1)
    if state:
        size += len(image_indices) * model.state_image_proj.out_features * 4
    return (
        device
        if size <= min(budget_mib * 1024**2, _available_cache_bytes(device))
        else torch.device("cpu")
    )


@torch.inference_mode()
def _encode_gallery(
    cache, model, device, batch_size, image_indices, *, state, budget_mib
):
    """Project real detections once and place outputs directly in their final cache.

    GPU-resident galleries never take a GPU->CPU->GPU round trip. The CPU
    fallback copies identity/global outputs together, once per bounded chunk.
    """
    from rcr.proposed.prefetch import PackedPersons

    destination = _gallery_output_device(
        cache, model, device, batch_size, image_indices, state, budget_mib
    )
    batches = []
    states = (
        torch.empty(
            len(image_indices),
            model.state_image_proj.out_features,
            dtype=torch.float32,
            device=destination,
        )
        if state
        else None
    )
    for start in range(0, len(image_indices), batch_size):
        indices = image_indices[start : start + batch_size]
        if hasattr(cache, "load_packed_persons"):
            packed, _, mask = PackedPersons.from_cache(cache, indices)
        else:
            persons, mask = cache.load_persons(indices)
            columns = mask.any(0)
            persons, mask = persons[:, columns], mask[:, columns]
            packed = PackedPersons.from_padded(persons, mask)
        projected = model.encode_identity(
            packed.values.to(device, non_blocking=True).float()
        )
        identity = projected.new_zeros((mask.numel(), projected.shape[-1]))
        identity.index_copy_(
            0, packed.positions.to(device, non_blocking=True), projected
        )
        values = {"identity": identity.unflatten(0, mask.shape)}
        if state:
            globals_ = (
                cache.load_global_features(indices)
                .to(device, non_blocking=True)
                .float()
            )
            values["state"] = model.encode_image_state(globals_)
        if destination.type == "cpu":
            values = cpu_tensors(values)
        batches.append((values["identity"], mask.to(destination, non_blocking=True)))
        if state:
            states[start : start + len(indices)] = values["state"]
    return batches, states


def fine_score_components(
    binding: Tensor,
    context: Tensor,
    coverage: Tensor,
    binding_scale: float,
    fine_score_mode: str = FINE_SCORE_MODE,
    context_weight: float = DEFAULT_CONTEXT_WEIGHT,
    coverage_weight: float = DEFAULT_COVERAGE_WEIGHT,
) -> dict[str, Tensor]:
    """Apply the shared pairwise scorer to a shortlist in candidate order."""
    if binding.ndim != 1:
        raise ValueError("fine score components must be 1D tensors")
    if fine_score_mode != FINE_SCORE_MODE:
        raise ValueError(f"unknown fine_score_mode: {fine_score_mode!r}")
    return linear_score_components(
        binding, context, coverage, binding_scale, context_weight, coverage_weight
    )


def normalize_fusion_scores(
    scores: Tensor, support: Tensor, eps: float = SCORE_EPS
) -> Tensor:
    """Normalize one branch on the common finite coarse shortlist support."""
    if scores.ndim != 1 or scores.shape != support.shape or support.dtype != torch.bool:
        raise ValueError("normalization requires aligned 1D scores and boolean support")
    result = torch.full_like(scores, -torch.inf, dtype=torch.float32)
    if support.any():
        values = scores[support].float()
        if not torch.isfinite(values).all():
            raise ValueError("fusion support contains NaN/Inf")
        result[support] = (
            torch.zeros_like(values)
            if (values == values[0]).all()
            else (values - values.mean()) / values.std(unbiased=False).clamp_min(eps)
        )
    return result


def normalize_fusion_rows(scores: Tensor, support: Tensor) -> Tensor:
    """Batch CPU calibration statistics over rows with the same support size.

    Pack only supported entries, preserving their order and the population
    normalization used by the single-query replay scorer.
    """
    if scores.ndim != 2 or scores.shape != support.shape or support.dtype != torch.bool:
        raise ValueError("normalization requires aligned score/mask matrices")
    result = torch.full_like(scores, -torch.inf, dtype=torch.float32)
    counts = support.sum(1)
    for count in counts.unique().tolist():
        if not count:
            continue
        rows = (counts == count).nonzero().flatten()
        mask = support.index_select(0, rows)
        values = scores.index_select(0, rows)[mask].float().reshape(-1, count)
        if not torch.isfinite(values).all():
            raise ValueError("fusion support contains NaN/Inf")
        normalized = (values - values.mean(1, keepdim=True)) / values.std(
            1, unbiased=False, keepdim=True
        ).clamp_min(SCORE_EPS)
        normalized = normalized.masked_fill(
            (values == values[:, :1]).all(1)[:, None], 0
        )
        group = result.index_select(0, rows)
        group[mask] = normalized.flatten()
        result.index_copy_(0, rows, group)
    return result


def fuse_fine_coarse_scores(
    fine: Tensor, coarse: Tensor, weight: float, eps: float = SCORE_EPS
) -> Tensor:
    """Fuse population z-scores on the same finite shortlist support.

    Zero weight returns raw fine scores. For positive weights, candidates with
    no finite coarse evidence remain last. Statistics use the complete shortlist,
    independently of inference chunk sizes; constant branches contribute zero.
    """
    if fine.ndim != 1 or fine.shape != coarse.shape:
        raise ValueError("fine and coarse scores must be matching 1D tensors")
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError("fine_coarse_weight must be finite and nonnegative")
    fine, coarse = fine.float(), coarse.float()
    if not torch.isfinite(fine).all():
        raise ValueError("fine scores must be finite before fusion")
    if weight == 0:
        return fine
    valid = torch.isfinite(coarse)
    fused = normalize_fusion_scores(
        fine, valid, eps
    ) + weight * normalize_fusion_scores(coarse, valid, eps)
    if not torch.isfinite(fused[valid]).all():
        raise ValueError("fine/coarse fusion overflowed float32")
    return fused


def score_shortlist(
    binding,
    context,
    coverage,
    coarse,
    binding_scale,
    fine_score_mode,
    context_weight,
    coverage_weight,
    fine_coarse_weight,
    *,
    context_center=CONTEXT_CENTER,
    context_scale=CONTEXT_STD,
):
    """Score the full finite Top-M before any training or ranking selection."""
    bounded = fine_score_mode == BOUNDED_SCORE_MODE
    components = fine_score_components(
        binding,
        context,
        coverage,
        binding_scale,
        FINE_SCORE_MODE if bounded else fine_score_mode,
        0.0 if bounded else context_weight,
        coverage_weight,
    )
    if not bounded:
        return components, fuse_fine_coarse_scores(
            components["fine_scores"], coarse, fine_coarse_weight
        )
    support = coarse.isfinite()
    fine = normalize_fusion_scores(components["fine_scores"], support)
    base = fine
    if fine_coarse_weight:
        base = base + fine_coarse_weight * normalize_fusion_scores(coarse, support)
    residual = bounded_context(
        context, coverage, context_weight, context_center, context_scale
    )
    components.update(fine_scores=fine + residual, context_contribution=residual)
    return components, base + residual


def rerank_topm(order: Tensor, top_indices: Tensor, scores: Tensor) -> Tensor:
    """Stable shortlist sort; ties retain Coarse order, tail is unchanged."""
    ranked = top_indices[torch.argsort(scores, descending=True, stable=True)]
    return torch.cat((ranked, order[len(top_indices) :]))


def score_configuration(settings: dict, binding_scale: float) -> dict:
    """Weights-only-safe convention shared by artifacts and run metadata."""
    return {
        **{
            key: settings[key]
            for key in (
                "fine_score_mode",
                "context_weight",
                "coverage_weight",
                "fine_coarse_weight",
                "coarse_beta",
                "top_m",
                "tau_bg",
            )
        },
        "pooling": settings.get("pooling", "subject_mean"),
        **context_scale_settings(settings),
        "binding_scale": binding_scale,
        "ownership_background_logit": OWNERSHIP_BACKGROUND_LOGIT,
        "normalization": "per_query_coarse_topm_population",
        "normalization_dtype": "float32",
        "normalization_device": "cpu",
        "eps": SCORE_EPS,
        "std_unbiased": False,
        "tie_break": "stable_coarse_order_then_canonical_gallery",
        "nonfinite_coarse": "masked_in_fusion_when_weight_positive",
    }


def retrieval_settings(cfg: dict, default_beta: float) -> dict:
    """Resolve runtime overrides and the model's default coarse weight."""
    unknown = cfg.keys() - {
        "top_m",
        "fine_batch_size",
        "identity_batch_size",
        "coarse_batch_size",
        "coarse_beta",
        "fine_score_mode",
        "context_weight",
        "coverage_weight",
        "fine_coarse_weight",
        "pooling",
        "query_batch_size",
        "gpu_cache_mib",
        "prefetch_batches",
        "tau_bg",
        *CONTEXT_SCALE_DEFAULTS,
    }
    if unknown:
        raise ValueError(f"unknown retrieval settings: {', '.join(sorted(unknown))}")
    settings = {
        "coarse_batch_size": 512,
        "coarse_beta": default_beta,
        "fine_score_mode": FINE_SCORE_MODE,
        "context_weight": DEFAULT_CONTEXT_WEIGHT,
        "coverage_weight": DEFAULT_COVERAGE_WEIGHT,
        "fine_coarse_weight": DEFAULT_FINE_COARSE_WEIGHT,
        "pooling": "subject_mean",
        "query_batch_size": 1,
        "gpu_cache_mib": 512,
        "prefetch_batches": 1,
        "tau_bg": DEFAULT_TAU_BG,
        **cfg,
        **context_scale_settings(cfg),
    }
    if settings["coarse_beta"] is None:
        settings["coarse_beta"] = default_beta
    if type(settings["tau_bg"]) not in (int, float) or not math.isfinite(
        settings["tau_bg"]
    ):
        raise ValueError("retrieval.tau_bg must be finite")
    sizes = (
        "top_m",
        "fine_batch_size",
        "identity_batch_size",
        "coarse_batch_size",
        "query_batch_size",
    )
    if any(
        key in settings and (type(settings[key]) is not int or settings[key] < 1)
        for key in sizes
    ):
        raise ValueError("retrieval batch sizes and top_m must be positive")
    if type(settings["gpu_cache_mib"]) is not int or settings["gpu_cache_mib"] < 0:
        raise ValueError("retrieval.gpu_cache_mib must be a nonnegative integer")
    if type(settings["prefetch_batches"]) is not int or settings[
        "prefetch_batches"
    ] not in (
        0,
        1,
    ):
        raise ValueError("retrieval.prefetch_batches must be 0 or 1")
    if any(
        type(settings[key]) not in (int, float)
        or not math.isfinite(settings[key])
        or settings[key] < 0
        for key in (
            "coarse_beta",
            "context_weight",
            "coverage_weight",
            "fine_coarse_weight",
        )
    ):
        raise ValueError("retrieval weights must be finite and nonnegative")
    if settings["fine_score_mode"] not in FINE_SCORE_MODES:
        raise ValueError(f"unknown fine_score_mode: {settings['fine_score_mode']!r}")
    if settings["pooling"] not in POOLING_MODES:
        raise ValueError(f"unknown FAFA pooling: {settings['pooling']!r}")
    return settings


def _gallery_scope(cache, gallery_ids, samples, label):
    gallery_ids = list(gallery_ids)
    if not gallery_ids or len(gallery_ids) != len(set(gallery_ids)):
        raise ValueError(f"{label} gallery_ids must be non-empty and unique")
    if not set(gallery_ids) <= set(cache.by_id):
        raise ValueError(f"{label} gallery contains images missing from the cache")
    local = {image_id: index for index, image_id in enumerate(gallery_ids)}
    if any(sample["query_image_id"] not in local for sample in samples):
        raise ValueError(f"{label} query must belong to the retrieval gallery")
    indices = torch.tensor([cache.by_id[image_id] for image_id in gallery_ids])
    return gallery_ids, local, indices


class _ProjectedScenes:
    """Retrieval-local FP32 scene projections in a fixed number of device slots."""

    def __init__(self, values):
        self.values = values
        self.slots = OrderedDict()

    @classmethod
    def for_retrieval(cls, cache, model, device, budget_mib, gallery, state, count):
        from rcr.proposed.nn.model import RCRModel

        if (
            device.type != "cuda"
            or not budget_mib
            or torch.is_autocast_enabled("cuda")
            or not isinstance(model, RCRModel)
            or not isinstance(model.visual_proj, nn.Linear)
            or not hasattr(cache, "load_scenes")
        ):
            return None
        resident = sum(
            value.nbytes for pair in gallery for value in pair if value.is_cuda
        )
        if state is not None and state.is_cuda:
            resident += state.nbytes
        remaining = budget_mib * 1024**2 - resident
        available = min(remaining, _available_cache_bytes(device))
        patches, dim = math.prod(cache.patch_hw), model.visual_proj.out_features
        capacity = min(count, available // (patches * dim * 4))
        if capacity <= 0:
            return None
        try:
            values = torch.empty(
                capacity, patches, dim, device=device, dtype=torch.float32
            )
        except torch.OutOfMemoryError:
            return None
        return cls(values)

    def load(self, images, cache, project):
        device = self.values.device
        ids = images.tolist()
        unique = dict.fromkeys(ids)
        if len(unique) > len(self.values):
            return project(
                cache.load_scenes(images).to(device, non_blocking=True).float()
            )

        # Protect every hit in this batch before assigning slots to the misses.
        missing = []
        for image in unique:
            if image in self.slots:
                self.slots.move_to_end(image)
            else:
                missing.append(image)
        if missing:
            patches = cache.load_scenes(torch.tensor(missing))
            projected = project(patches.to(device, non_blocking=True).float())
            destinations = []
            for image in missing:
                slot = (
                    self.slots.popitem(last=False)[1]
                    if len(self.slots) == len(self.values)
                    else len(self.slots)
                )
                self.slots[image] = slot
                destinations.append(slot)
            indices = torch.tensor(destinations).to(device, non_blocking=True)
            self.values.index_copy_(0, indices, projected)
            if len(missing) == len(ids):
                return projected
        indices = torch.tensor([self.slots[i] for i in ids]).to(
            device, non_blocking=True
        )
        return self.values.index_select(0, indices)


@dataclass
class _FineQueryState:
    layout: Any = None
    flags_cpu: Tensor | None = None
    missing_bindings: dict = field(default_factory=dict)


@checked
def _score_target_components(
    query,
    cache,
    model,
    device,
    image_indices,
    batch_size,
    pooling,
    context_weight=DEFAULT_CONTEXT_WEIGHT,
    coverage_weight=DEFAULT_COVERAGE_WEIGHT,
    *,
    compute_context=True,
    prefetch_batches=1,
    return_cpu=False,
    scene_cache=None,
):
    """Collect pairwise evidence without changing its scoring population."""
    from rcr.proposed.cache.native import NativeTargetBatch
    from rcr.proposed.prefetch import OrderedPrefetch, PackedPersons

    components = {
        key: torch.empty(len(image_indices), device=device, dtype=torch.float32)
        for key in (
            "context",
            "coverage",
            *(f"binding_{mode}" for mode in POOLING_MODES),
        )
    }
    if pooling not in POOLING_MODES:
        raise ValueError(f"unknown FAFA pooling: {pooling!r}")
    if not compute_context and context_weight != 0:
        raise ValueError("skipping context requires context_weight=0")
    if not len(image_indices):
        return cpu_tensors(components) if return_cpu else components
    sparse = hasattr(cache, "load_person_geometry") and hasattr(cache, "load_scenes")
    state = _FineQueryState()
    rows = torch.arange(len(image_indices))
    if sparse and hasattr(cache, "mask"):
        # Change execution order only. Fusion still sees the original complete Top-M.
        counts = cache.mask[image_indices].sum(1)
        rows = rows[torch.argsort(counts, stable=True)]

    def prepare(rows):
        targets = image_indices[rows]
        if sparse:
            packed, boxes, mask = PackedPersons.from_cache(
                cache, targets, geometry=True
            )
            if device.type == "cuda":
                packed.values = packed.values.pin_memory()
                packed.positions = packed.positions.pin_memory()
                boxes, mask = boxes.pin_memory(), mask.pin_memory()
            return (
                rows,
                targets,
                (packed, boxes, mask),
            )
        return rows, targets, None

    with OrderedPrefetch(
        rows.split(batch_size), prepare, enabled=sparse and bool(prefetch_batches)
    ) as batches:
        for rows, targets, prepared in batches:
            if sparse:
                details = _score_packed_targets(
                    query,
                    cache,
                    model,
                    device,
                    targets,
                    prepared,
                    compute_context,
                    state,
                    scene_cache,
                )
            else:
                # Keep the public reader/scorer API for legacy and third-party caches.
                if not compute_context and hasattr(cache, "load_person_geometry"):
                    persons, boxes, mask = cache.load_person_geometry(targets)
                    scene = None
                else:
                    scene, persons, boxes, mask = cache.load(targets)
                details = model.score_target(
                    query.repeat_candidates(len(targets)),
                    None if scene is None else scene.to(device, non_blocking=True),
                    persons.to(device, non_blocking=True).float(),
                    boxes.to(device, non_blocking=True),
                    cache.patch_hw,
                    mask.to(device, non_blocking=True),
                    fafa_targets=NativeTargetBatch(cache, targets, persons.shape[1]),
                    return_details=True,
                    pooling=pooling,
                    context_weight=context_weight,
                    coverage_weight=coverage_weight,
                    compute_context=compute_context,
                )
            positions = rows.to(device, non_blocking=True)
            for key, output in components.items():
                output.index_copy_(0, positions, details[key].float())
    # Validate once per shortlist, avoiding an extra host synchronization per chunk.
    check_tensor(
        torch.stack(
            [torch.isfinite(value).all() for value in components.values()]
        ).all(),
        "fine score components contain NaN/Inf",
    )
    return cpu_tensors(components) if return_cpu else components


def _reasoning_layout(query, flags_cpu=None):
    """Resolve query-only masks once on CPU, outside the candidate/chunk loop."""
    from rcr.proposed.nn.reasoning import ReasoningLayout, context_flags

    offset = (
        query.reference.shape[1] - query.membership.shape[1] * query.membership.shape[2]
    )
    length = query.mask.shape[1]
    flags = context_flags(query)[0].cpu() if flags_cpu is None else flags_cpu[0]
    reference_mask, subjects = flags[:length], flags[length:]
    reference = reference_mask.nonzero().flatten()
    first, second = torch.triu_indices(len(subjects), len(subjects), offset=1)
    pairs = (subjects[first] & subjects[second]).nonzero().flatten()
    persons = reference[reference >= offset] - offset
    tokens = torch.cat((reference, length + pairs))
    packet = torch.cat((reference, tokens, persons)).to(
        query.reference.device, non_blocking=True
    )
    reference, tokens, persons = packet.split(
        (len(reference), len(tokens), len(persons))
    )
    return ReasoningLayout(
        reference, tokens, persons, int(reference_mask[:offset].sum())
    )


def _score_packed_targets(
    query,
    cache,
    model,
    device,
    targets,
    prepared,
    compute_context,
    state,
    scene_cache=None,
):
    """Match actual detections, then load/score evidence only where H can be nonzero."""
    from rcr.proposed.cache.native import NativeTargetBatch

    if query.fafa is None:
        raise ValueError("fine retrieval requires native FAFA query features")
    packed, boxes, mask = prepared
    positions = packed.positions.to(device, non_blocking=True)
    persons = packed.values.to(device, non_blocking=True).float()
    topk = compute_context and getattr(model, "context_topk", False)
    semantic, identities = (
        model.encode_persons(persons, target_context=True)
        if topk
        else model.encode_persons(persons)
    )

    def unpack(values):
        output = values.new_zeros((mask.numel(), values.shape[-1]))
        return output.index_copy_(0, positions, values).unflatten(0, mask.shape)

    target_identity = unpack(identities)
    boxes = boxes.to(device, non_blocking=True)
    mask_device = mask.to(device, non_blocking=True)
    query = query.repeat_candidates(len(targets))
    capture = compute_context and not model.training and state.flags_cpu is None
    matching = model.match_target(
        query, target_identity, boxes, mask_device, capture_context=capture
    )
    if matching.context_flags_cpu is not None and state.flags_cpu is None:
        state.flags_cpu = matching.context_flags_cpu[:1].clone()
    indices_cpu = matching.indices_cpu
    if indices_cpu is None:
        indices_cpu = matching.indices.cpu()
    rows = (indices_cpu >= 0).any(1).nonzero().flatten()
    if not state.missing_bindings:
        # Preserve native null pooling arithmetic, including GROUP weight rounding.
        # It depends on the query, so compute it once across all candidate chunks.
        missing = PersonMatching(
            torch.full_like(matching.indices[:1], -1),
            matching.membership[:1],
            matching.subjects[:1],
            matching.subject_coverage[:1],
            matching.coverage[:1],
        )
        state.missing_bindings.update(
            pool_fafa_scores(
                torch.zeros_like(missing.membership),
                missing,
                model.fine_matching["missing_penalty"],
            )
        )
    components = {
        "context": matching.coverage.new_zeros(len(targets)),
        "coverage": matching.coverage,
        **{
            f"binding_{mode}": value.expand(len(targets)).clone()
            for mode, value in state.missing_bindings.items()
        },
    }
    if not len(rows):
        # Empty roles retain the configured missing penalty; H is exactly zero.
        return components
    selected = rows.to(device, non_blocking=True)
    if len(rows) == len(targets):
        chosen, chosen_matching = query, matching
    else:
        chosen = query.index_select(selected)
        chosen_matching = PersonMatching(
            matching.indices.index_select(0, selected),
            matching.membership.index_select(0, selected),
            matching.subjects.index_select(0, selected),
            matching.subject_coverage.index_select(0, selected),
            matching.coverage.index_select(0, selected),
            indices_cpu.index_select(0, rows),
        )
    native = NativeTargetBatch(cache, targets[rows], mask.shape[1])
    context_options = {}
    if topk:
        poolings, body = model.fafa_evidence(
            chosen, native, chosen_matching, return_body=True
        )
        context_options["body"] = body
    else:
        poolings = model.fafa_evidence(chosen, native, chosen_matching)
    for mode, values in poolings.items():
        components[f"binding_{mode}"].index_copy_(0, selected, values)
    if compute_context:
        if not model.training and state.layout is None:
            state.layout = _reasoning_layout(query, state.flags_cpu)
        if scene_cache is None:
            scene = (
                cache.load_scenes(targets[rows]).to(device, non_blocking=True).float()
            )
        else:
            scene = scene_cache.load(targets[rows], cache, model.visual_proj)
            context_options["scene_projected"] = True
        context = model.score_aligned_context(
            chosen,
            scene,
            unpack(semantic).index_select(0, selected),
            boxes.index_select(0, selected),
            chosen_matching.indices,
            cache.patch_hw,
            layout=state.layout,
            **context_options,
        )
        components["context"].index_copy_(0, selected, context)
    return components


@torch.inference_mode()
def retrieve_rankings(
    samples: Sequence[dict],
    cache: GalleryCache,
    tokenizer: Any,
    text_encoder: nn.Module,
    model: nn.Module,
    device: torch.device,
    *,
    gallery_ids: Sequence[str],
    top_m: int,
    fine_batch_size: int,
    identity_batch_size: int,
    coarse_batch_size: int = 512,
    coarse_beta: float | None = None,
    fine_score_mode: str = FINE_SCORE_MODE,
    context_weight: float = DEFAULT_CONTEXT_WEIGHT,
    coverage_weight: float = DEFAULT_COVERAGE_WEIGHT,
    fine_coarse_weight: float = DEFAULT_FINE_COARSE_WEIGHT,
    pooling: str = "subject_mean",
    description: str = "retrieve",
    text_cache: QueryTextCache | None = None,
    state_trained: bool = True,
    query_batch_size: int = 1,
    gpu_cache_mib: int = 512,
    prefetch_batches: int = 1,
    tau_bg: float = DEFAULT_TAU_BG,
    compute_context: bool = True,
    context_center: float = CONTEXT_CENTER,
    context_scale: float = CONTEXT_STD,
) -> dict[str, Any]:
    """Rank the gallery once for every query.

    Coarse scores order the whole gallery. Only the Top-M shortlist is scored by
    the pairwise model and reranked; the coarse tail is unchanged. Training
    validation, retrieval and offline replay share this one scoring path.
    """
    from rcr.proposed.nn.encoders import QueryTextCache, encode_query_text

    started = perf_counter()
    timings = dict.fromkeys(
        ("gallery_encoding", "query_and_coarse", "fine_scoring", "ranking"), 0.0
    )
    if not samples:
        raise ValueError("retrieval requires samples")
    samples = inference_samples(samples)
    settings = retrieval_settings(
        {
            "top_m": top_m,
            "fine_batch_size": fine_batch_size,
            "identity_batch_size": identity_batch_size,
            "coarse_batch_size": coarse_batch_size,
            "coarse_beta": coarse_beta,
            "fine_score_mode": fine_score_mode,
            "context_weight": context_weight,
            "coverage_weight": coverage_weight,
            "fine_coarse_weight": fine_coarse_weight,
            "pooling": pooling,
            "query_batch_size": query_batch_size,
            "gpu_cache_mib": gpu_cache_mib,
            "prefetch_batches": prefetch_batches,
            "tau_bg": tau_bg,
            "context_center": context_center,
            "context_scale": context_scale,
        },
        model.coarse_beta,
    )
    beta = settings["coarse_beta"]
    if not state_trained and beta != 0:
        raise ValueError("checkpoint state branch is untrained; use coarse_beta=0")
    binding_scale = model.binding_scale.item()
    gallery_ids, gallery_by_id, image_indices = _gallery_scope(
        cache, gallery_ids, samples, "retrieval"
    )
    if len(gallery_ids) < 2:
        raise ValueError("retrieval requires at least two gallery images")
    need_state = beta != 0
    text_cache = text_cache if text_cache is not None else QueryTextCache(tokenizer)
    text_cache.prepare(list(samples))
    text_stats = text_cache.statistics(list(samples))
    rows = [None] * len(samples)
    grounded_subjects = [None] * len(samples)
    with evaluating(model, text_encoder):
        stage = perf_counter()
        gallery_batches, gallery_state = _encode_gallery(
            cache,
            model,
            device,
            identity_batch_size,
            image_indices,
            state=need_state,
            budget_mib=gpu_cache_mib,
        )
        scene_cache = (
            _ProjectedScenes.for_retrieval(
                cache,
                model,
                device,
                gpu_cache_mib,
                gallery_batches,
                gallery_state,
                len(gallery_ids),
            )
            if compute_context
            else None
        )
        timings["gallery_encoding"] += perf_counter() - stage
        subject_groups = {}
        for index, sample in enumerate(samples):
            subject_groups.setdefault(len(sample["subjects"]), []).append(
                (index, sample)
            )
        batches = [
            group[start : start + query_batch_size]
            for group in subject_groups.values()
            for start in range(0, len(group), query_batch_size)
        ]
        progress = tqdm(total=len(samples), desc=description)
        for batch in batches:
            stage = perf_counter()
            batch_samples = [sample for _, sample in batch]
            text = encode_query_text(
                batch_samples, tokenizer, text_encoder, device, text_cache=text_cache
            )
            query_idx = torch.tensor(
                [cache.by_id[sample["query_image_id"]] for sample in batch_samples]
            )
            q_scene, q_persons, q_boxes, q_mask = cache.load(query_idx)
            q_mask = q_mask.to(device, non_blocking=True)
            queries = model.encode_query(
                q_scene.to(device, non_blocking=True),
                q_persons.to(device, non_blocking=True),
                q_boxes.to(device, non_blocking=True),
                patch_hw=cache.patch_hw,
                query_person_mask=q_mask,
                tau_bg=settings["tau_bg"],
                fafa_query=cache.native_queries(batch_samples, q_persons.shape[1]).to(
                    device, non_blocking=True
                ),
                **{key: value for key, value in text.items() if key != "change_global"},
            )
            identity = _coarse_scores_chunked(
                queries.identity,
                queries.logits,
                q_mask,
                gallery_batches,
                coarse_batch_size,
                body_head=model.body_head,
            ).float()
            state = None
            if need_state:
                query_state = model.encode_text_state(text["change_global"])
                state = torch.cat(
                    [
                        query_state
                        @ gallery_state[start : start + coarse_batch_size]
                        .to(device, non_blocking=True)
                        .T
                        for start in range(0, len(gallery_ids), coarse_batch_size)
                    ],
                    dim=1,
                ).float()
            host_coarse = cpu_tensors(
                {
                    "identity": identity,
                    "query_mask": q_mask,
                    "subject_ids": torch.where(
                        queries.membership > 0, text["subject_ids"][..., None], 0
                    ).amax(1),
                    **({"state": state} if state is not None else {}),
                }
            )
            identity, state = host_coarse["identity"], host_coarse.get("state")
            timings["query_and_coarse"] += perf_counter() - stage
            for n, (sample_index, sample) in enumerate(batch):
                stage = perf_counter()
                grounded_subjects[sample_index] = (
                    host_coarse["subject_ids"][n, host_coarse["query_mask"][n].bool()]
                    .long()
                    .tolist()
                )
                query = queries.select(n)
                query_index = gallery_by_id[sample["query_image_id"]]
                coarse = combine_scores(
                    identity[n],
                    None if state is None else state[n],
                    beta=beta,
                    exclude_index=query_index,
                )
                order = torch.argsort(coarse, descending=True, stable=True)
                order = order[order != query_index]
                top = order[:top_m]
                timings["ranking"] += perf_counter() - stage
                stage = perf_counter()
                evidence = _score_target_components(
                    query,
                    cache,
                    model,
                    device,
                    image_indices[top],
                    fine_batch_size,
                    pooling,
                    context_weight,
                    coverage_weight,
                    compute_context=compute_context,
                    prefetch_batches=prefetch_batches,
                    return_cpu=True,
                    scene_cache=scene_cache,
                )
                timings["fine_scoring"] += perf_counter() - stage
                stage = perf_counter()
                raw = {
                    "binding": evidence[f"binding_{pooling}"],
                    "context": evidence["context"],
                    "coverage": evidence["coverage"],
                }
                scored, fused = score_shortlist(
                    **raw,
                    coarse=coarse[top],
                    binding_scale=binding_scale,
                    fine_score_mode=fine_score_mode,
                    context_weight=context_weight,
                    coverage_weight=coverage_weight,
                    fine_coarse_weight=fine_coarse_weight,
                    context_center=context_center,
                    context_scale=context_scale,
                )
                fine = rerank_topm(order, top, scored["fine_scores"]).to(torch.int32)
                rows[sample_index] = {
                    **scored,
                    **evidence,
                    "query_indices": torch.tensor(query_index),
                    "coarse_rankings": order.to(torch.int32),
                    "coarse_topm": top.to(torch.int32),
                    "coarse_topm_scores": coarse[top],
                    "fafa_rankings": rerank_topm(order, top, raw["binding"]).to(
                        torch.int32
                    ),
                    "fine_rankings": fine,
                    "fused_topm_scores": fused,
                    "rankings": rerank_topm(order, top, fused).to(torch.int32),
                }
                timings["ranking"] += perf_counter() - stage
            progress.update(len(batch))
        progress.close()
    output = {
        "timings_seconds": timings,
        "sample_ids": [sample["sample_id"] for sample in samples],
        "gallery_ids": gallery_ids,
        "score_schema_version": SCORE_SCHEMA_VERSION,
        "schema_version": SCORE_SCHEMA_VERSION,
        "text_stats": text_stats,
        "grounded_subjects": grounded_subjects,
        "binding_scale": binding_scale,
        "state_trained": state_trained,
        "fine_matching": dict(model.fine_matching),
        "score_config": score_configuration(settings, binding_scale),
        "provenance": {},
        **{key: torch.stack([row[key] for row in rows]) for key in rows[0]},
    }
    # Alias of the selected pooling's matrix, not a separate score matrix.
    output["fafa_binding"] = output[f"binding_{pooling}"]
    timings["total"] = perf_counter() - started
    tqdm.write(
        f"{description} timing (s): "
        + ", ".join(f"{key}={value:.2f}" for key, value in timings.items())
    )
    return output


def _bounded_mining_pool(
    full,
    semantic,
    forbidden,
    natural,
    partial,
    names,
    base,
    coverage,
    generator,
):
    order = base.argsort(descending=True, stable=True)
    ranks = order.argsort()
    positives = [i for i, name in enumerate(names) if name in full]
    covered = (base.isfinite() & (coverage > 0)).nonzero().flatten().tolist()
    eligible = [i for i in covered if names[i] in full]
    if not eligible:
        return dict(
            base_scores={},
            base_ranks={},
            width=len(names),
            positive_ranks=[],
            positives=[],
            semantic=[],
            rejection=[],
            natural=[],
            guard=[],
        )
    margin = (base[:, None] - base[eligible][None]).abs().amin(1)

    def retain(pool, top, close, required=()):
        head = sorted(pool, key=lambda i: int(ranks[i]))[:top]
        near = sorted(pool, key=lambda i: float(margin[i]))[:close]
        kept = set(head + near + list(required))
        remaining = [i for i in pool if i not in kept]
        shuffle = torch.randperm(len(remaining), generator=generator)[:10].tolist()
        return sorted(kept | {remaining[j] for j in shuffle})

    same = [i for i in covered if names[i] in semantic]
    contrast = [i for i in same if names[i] in natural]
    wrong = [i for i in covered if names[i] not in forbidden]
    guard = [i for i in wrong if names[i] in partial or coverage[i] >= 0.8]
    same = retain(same, 26, 18, contrast)
    wrong = retain(wrong, 16, 12, sorted(guard, key=lambda i: int(ranks[i]))[:4])
    used = sorted(eligible + same + wrong)
    return dict(
        base_scores={names[i]: float(base[i]) for i in used},
        base_ranks={names[i]: int(ranks[i]) for i in used},
        width=len(names),
        positive_ranks=[int(ranks[i]) for i in positives],
        positives=[names[i] for i in eligible],
        semantic=[names[i] for i in same],
        rejection=[names[i] for i in wrong],
        natural=[names[i] for i in contrast],
        guard=[names[i] for i in wrong if i in guard],
    )


def _refresh_bounded_pool(pool, score_targets, gallery_by_id, image_indices, settings):
    base_scores = pool["base_scores"]
    fit_scale = settings is None
    if not base_scores:
        return {
            **pool,
            **(
                {"raw_context": {}, "raw_coverage": []} if fit_scale else {"scores": {}}
            ),
        }
    targets = image_indices[[gallery_by_id[name] for name in base_scores]]
    evidence = score_targets(targets, compute_context=True)
    if fit_scale:
        return {
            **pool,
            "raw_context": dict(
                zip(base_scores, evidence["context"].tolist(), strict=True)
            ),
            "raw_coverage": evidence["coverage"].tolist(),
        }
    residual = bounded_context(
        evidence["context"],
        evidence["coverage"],
        settings["context_weight"],
        **context_scale_settings(settings),
    )
    scores = torch.tensor(list(base_scores.values()), dtype=torch.float32) + residual
    return {**pool, "scores": dict(zip(base_scores, scores.tolist(), strict=True))}


def _fit_mined_context_scale(pools, settings, calibration):
    """Lock a robust TRAIN scale before any context updates or validation."""
    logits = torch.tensor(
        [
            pool["raw_context"][target]
            for pool in pools.values()
            for target in (*pool["positives"], *pool["semantic"])
        ]
    )
    values = context_scale_settings(settings)
    if logits.numel():
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                "TRAIN context logits must be finite to fit the scale"
            )
        q1, median, q3 = logits.quantile(torch.tensor([0.25, 0.5, 0.75])).tolist()
        values["context_center"] = median
        # An untrained head can have a narrow distribution. The configured
        # floor leaves room for the logits to grow during optimization.
        values["context_scale"] = max(values["context_scale"], (q3 - q1) / 1.349)
    calibration.update(**values, train_covered_semantic_scores=logits.numel())
    for pool in pools.values():
        raw = pool.pop("raw_context")
        context = torch.tensor(list(raw.values()))
        residual = bounded_context(
            context,
            torch.tensor(pool.pop("raw_coverage")),
            settings["context_weight"],
            **values,
        )
        scores = torch.tensor(list(pool["base_scores"].values())) + residual
        pool["scores"] = dict(zip(raw, scores.tolist(), strict=True))


@torch.inference_mode()
def mine_hard_negatives(
    samples,
    cache,
    tokenizer,
    text_encoder,
    model,
    device,
    *,
    index,
    retrieval,
    rejection_top_m=0,
    reviewed_candidates=None,
    query_batch_size=1,
    text_cache=None,
    previous_pools=None,
    natural_negatives=None,
    context_calibration=None,
    seed=0,
):
    """Score train pairs once and save wrong-ID candidates from the coarse Top-M."""
    from rcr.proposed.nn.encoders import QueryTextCache, encode_query_text

    if type(rejection_top_m) is not int or rejection_top_m < 0:
        raise ValueError("rejection_top_m must be a nonnegative integer")
    if type(query_batch_size) is not int or query_batch_size < 1:
        raise ValueError("mining_batch_size must be a positive integer")
    settings = retrieval_settings(retrieval, model.coarse_beta)
    bounded = settings["fine_score_mode"] == BOUNDED_SCORE_MODE
    if context_calibration is not None and (not bounded or previous_pools is not None):
        raise ValueError("context scale fitting requires the first bounded mining pass")
    include_coarse = previous_pools is None if bounded else bool(rejection_top_m)
    gallery_ids, gallery_by_id, image_indices = _gallery_scope(
        cache, index.gallery, samples, "mining"
    )
    samples = inference_samples(samples)
    text_cache = text_cache or QueryTextCache(tokenizer)
    text_cache.prepare(samples)
    groups = {}
    for row in samples:
        groups.setdefault(len(row["subjects"]), []).append(row)

    beta = settings["coarse_beta"]
    binding_scale = model.binding_scale.item()
    pools = {}
    with (
        evaluating(model, text_encoder),
        tqdm(total=len(samples), desc="prepare train negatives") as progress,
    ):
        if include_coarse:
            gallery_identity, gallery_state = _encode_gallery(
                cache,
                model,
                device,
                settings["identity_batch_size"],
                image_indices,
                state=beta != 0,
                budget_mib=settings["gpu_cache_mib"],
            )
        for group in groups.values():
            for start in range(0, len(group), query_batch_size):
                rows = group[start : start + query_batch_size]
                text = encode_query_text(
                    rows, tokenizer, text_encoder, device, text_cache=text_cache
                )
                indices = torch.tensor(
                    [cache.by_id[row["query_image_id"]] for row in rows]
                )
                scene, people, boxes, mask = cache.load(indices)
                mask = mask.to(device)
                queries = model.encode_query(
                    scene.to(device),
                    people.to(device),
                    boxes.to(device),
                    patch_hw=cache.patch_hw,
                    query_person_mask=mask,
                    tau_bg=settings["tau_bg"],
                    fafa_query=cache.native_queries(rows, people.shape[1]).to(device),
                    **{
                        key: value
                        for key, value in text.items()
                        if key != "change_global"
                    },
                )
                host_coarse = {}
                if include_coarse:
                    host_coarse["identity"] = _coarse_scores_chunked(
                        queries.identity,
                        queries.logits,
                        mask,
                        gallery_identity,
                        settings["coarse_batch_size"],
                        body_head=model.body_head,
                    ).float()
                    if beta:
                        query_state = model.encode_text_state(text["change_global"])
                        host_coarse["state"] = torch.cat(
                            [
                                query_state @ chunk.to(device, non_blocking=True).T
                                for chunk in gallery_state.split(
                                    settings["coarse_batch_size"]
                                )
                            ],
                            dim=1,
                        ).float()
                    host_coarse = cpu_tensors(host_coarse)

                for n, row in enumerate(rows):
                    sample_id = row["sample_id"]
                    positives, forbidden, same_id = index.rows[sample_id]
                    eligible = same_id
                    if reviewed_candidates is not None:
                        reviewed = reviewed_candidates.get(sample_id, ())
                        eligible = [i for i in same_id if i in reviewed]
                    if bounded:
                        current_query = queries.select(n)

                        def score_targets(
                            targets, *, compute_context, query=current_query
                        ):
                            return _score_target_components(
                                query,
                                cache,
                                model,
                                device,
                                targets,
                                settings["fine_batch_size"],
                                settings["pooling"],
                                settings["context_weight"] if compute_context else 0.0,
                                settings["coverage_weight"],
                                compute_context=compute_context,
                                prefetch_batches=settings["prefetch_batches"],
                                return_cpu=True,
                            )

                        if previous_pools is not None:
                            pool = previous_pools[sample_id]
                        else:
                            query_index = gallery_by_id[row["query_image_id"]]
                            state = host_coarse.get("state")
                            coarse = combine_scores(
                                host_coarse["identity"][n],
                                None if state is None else state[n],
                                beta=beta,
                                exclude_index=query_index,
                            )
                            top = coarse.argsort(descending=True, stable=True)
                            top = top[top != query_index][: settings["top_m"]]
                            evidence = score_targets(
                                image_indices[top], compute_context=False
                            )
                            _, base = score_shortlist(
                                evidence[f"binding_{settings['pooling']}"],
                                evidence["context"],
                                evidence["coverage"],
                                coarse[top],
                                binding_scale,
                                BOUNDED_SCORE_MODE,
                                0.0,
                                settings["coverage_weight"],
                                settings["fine_coarse_weight"],
                            )
                            pool = _bounded_mining_pool(
                                set(positives),
                                set(eligible),
                                forbidden.union(same_id),
                                (natural_negatives or {}).get(sample_id, ()),
                                index.partial.get(sample_id, {}),
                                [gallery_ids[i] for i in top.tolist()],
                                base,
                                evidence["coverage"],
                                derived_generator(seed, f"context-pool:{sample_id}"),
                            )
                        pools[sample_id] = _refresh_bounded_pool(
                            pool,
                            score_targets,
                            gallery_by_id,
                            image_indices,
                            settings if context_calibration is None else None,
                        )
                        continue
                    scores = {}
                    if positives and eligible:
                        targets = positives + eligible
                        evidence = _score_target_components(
                            queries.select(n),
                            cache,
                            model,
                            device,
                            image_indices[[gallery_by_id[i] for i in targets]],
                            settings["fine_batch_size"],
                            settings["pooling"],
                            context_weight=0.0,
                            coverage_weight=settings["coverage_weight"],
                            compute_context=False,
                            prefetch_batches=settings["prefetch_batches"],
                            return_cpu=True,
                        )
                        coverage = evidence["coverage"]
                        base = fine_score_components(
                            evidence[f"binding_{settings['pooling']}"],
                            evidence["context"],
                            coverage,
                            binding_scale,
                            settings["fine_score_mode"],
                            context_weight=0.0,
                            coverage_weight=settings["coverage_weight"],
                        )["fine_scores"]
                        scores = {
                            image: score
                            for image, score, covered in zip(
                                targets,
                                base.tolist(),
                                (coverage > 0).tolist(),
                                strict=True,
                            )
                            if covered
                        }
                    rejection = []
                    if rejection_top_m:
                        query_index = gallery_by_id[row["query_image_id"]]
                        state = host_coarse.get("state")
                        coarse = combine_scores(
                            host_coarse["identity"][n],
                            None if state is None else state[n],
                            beta=beta,
                            exclude_index=query_index,
                        )
                        order = torch.argsort(coarse, descending=True, stable=True)
                        order = order[order != query_index][:rejection_top_m]
                        rejected = forbidden.union(same_id)
                        rejection = [
                            i for i in order.tolist() if gallery_ids[i] not in rejected
                        ]
                    pools[sample_id] = {
                        "positive_scores": {
                            i: scores[i] for i in positives if i in scores
                        },
                        "negative_scores": {
                            i: scores[i] for i in eligible if i in scores
                        },
                        "rejection": rejection,
                    }
                progress.update(len(rows))
    if context_calibration is not None:
        _fit_mined_context_scale(pools, settings, context_calibration)
    return pools
