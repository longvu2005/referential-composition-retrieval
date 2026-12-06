"""Native FAFA shortlisting, frozen assignments and batched semantic reranking."""

import math
from dataclasses import dataclass
from time import perf_counter

import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm

from rcr.common.data import inference_samples
from rcr.common.runtime import evaluating
from rcr.proposed.contracts import (
    DEFAULT_TAU_BG,
    OWNERSHIP_BACKGROUND_LOGIT,
    selected_retrieval_values,
)
from rcr.proposed.scores import (
    DEFAULT_CONTEXT_WEIGHT,
    DEFAULT_COVERAGE_WEIGHT,
    context_scale_settings,
    fda_query_rows,
    native_fda_scores,
    normalize_fusion_rows,
    score_shortlist,
)

SCORE_SCHEMA_VERSION = 7


def retrieval_settings(cfg):
    """Resolve the single scoring recipe and the batching configuration."""
    values = {
        "tau_bg": DEFAULT_TAU_BG,
        "coverage_weight": DEFAULT_COVERAGE_WEIGHT,
        "context_weight": DEFAULT_CONTEXT_WEIGHT,
        **context_scale_settings(cfg),
        "fda_k": 6,
        "top_m": 500,
        "fine_batch_size": 64,
        "identity_batch_size": 512,
        "coarse_batch_size": 128,
        "query_batch_size": 16,
        "gpu_cache_mib": 512,
    }
    if unknown := cfg.keys() - values.keys():
        raise ValueError(f"unknown retrieval settings: {sorted(unknown)}")
    values.update(cfg)
    for key in ("tau_bg", "coverage_weight", "context_weight"):
        value = values[key]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or (key != "tau_bg" and value < 0)
        ):
            raise ValueError(f"invalid retrieval.{key}")
    for key in (
        "top_m",
        "fda_k",
        "fine_batch_size",
        "identity_batch_size",
        "coarse_batch_size",
        "query_batch_size",
        "gpu_cache_mib",
    ):
        if type(values[key]) is not int or values[key] < int(key != "gpu_cache_mib"):
            raise ValueError(f"invalid retrieval.{key}")
    return values


def score_configuration(settings):
    return {
        **selected_retrieval_values(settings),
        "ownership_background_logit": OWNERSHIP_BACKGROUND_LOGIT,
    }


def rerank_topm(order, top_indices, scores):
    head = top_indices.gather(1, scores.argsort(dim=1, descending=True, stable=True))
    return torch.cat((head, order[:, top_indices.shape[1] :]), 1)


def _to_device(values, device):
    return {key: value.to(device, non_blocking=True) for key, value in values.items()}


@dataclass
class _CoarseQuery:
    values: Tensor
    positions: Tensor
    weights: Tensor
    missing: Tensor

    @classmethod
    def from_query(cls, native, query):
        values, weights, missing = fda_query_rows(
            native, query.membership, query.subjects
        )
        positions = weights.flatten().nonzero().squeeze(1)
        return cls(values.flatten(0, 1)[positions], positions, weights, missing)

    def score(self, targets, mask, k):
        # Bound the largest pairwise cosine tensor even in a crowded image.
        per_crop = max(1, targets.shape[0] * targets.shape[1] * targets.shape[2])
        limit = max(1, 12_000_000 // per_crop)
        result = targets.new_zeros(self.weights.numel(), len(targets))
        for start in range(0, len(self.values), limit):
            part = slice(start, start + limit)
            scores = native_fda_scores(self.values[part], targets, mask, k)
            result.index_copy_(0, self.positions[part], scores)
        result = (
            result.unflatten(0, self.weights.shape) * self.weights[..., None]
        ).sum(1)
        return result + self.missing[:, None]


def _coarse_scores_chunked(cache, queries, gallery, batch_size, device, k, description):
    """Stream each FAFA gallery shard once for all query batches."""
    output = torch.empty(sum(len(q.weights) for q in queries), len(gallery))
    counts = cache.mask[gallery].sum(1)
    order = counts.argsort(stable=True)
    for indices in tqdm(
        order.split(batch_size), desc=f"{description} FAFA", leave=False
    ):
        width = int(counts[indices[-1]])
        tokens = cache.native_targets(gallery[indices], width).to(
            device, non_blocking=True
        )
        tokens = F.normalize(tokens.float(), dim=-1)
        mask = cache.mask[gallery[indices], :width].to(device, non_blocking=True)
        # Write one contiguous host slice per gallery chunk.
        scores = torch.cat([query.score(tokens, mask, k) for query in queries], 0)
        output[:, indices] = scores.cpu()
    return output


class _GalleryIdentity:
    """Project every split detection once, keeping real crops in a compact table."""

    def __init__(self, cache, model, gallery, device, batch_size, budget_mib):
        self.counts = cache.mask[gallery].sum(1)
        self.offsets = torch.cat(
            (torch.zeros(1, dtype=torch.long), self.counts.cumsum(0))
        )
        total = int(self.offsets[-1])
        size = total * model.identity_width * 4
        destination = torch.device("cpu")
        if (
            device.type == "cuda"
            and size <= budget_mib * 1024**2
            and size <= torch.cuda.mem_get_info(device)[0] // 2
        ):
            destination = device
        self.values = torch.empty(total, model.identity_width, device=destination)
        for start in range(0, len(gallery), batch_size):
            stop = min(start + batch_size, len(gallery))
            packed, _, _ = cache.load_packed_persons(gallery[start:stop])
            projected = model.encode_identity(
                packed.float().to(device, non_blocking=True)
            )
            self.values[int(self.offsets[start]) : int(self.offsets[stop])] = (
                projected.to(destination)
            )

    def batch(self, indices, device):
        counts = self.counts[indices]
        width = int(counts.max())
        slots = torch.arange(width)[None].expand(len(indices), -1)
        mask = slots < counts[:, None]
        rows = (self.offsets[indices, None] + slots)[mask]
        packed = self.values.index_select(0, rows.to(self.values.device)).to(
            device, non_blocking=True
        )
        values = packed.new_zeros(len(indices), width, self.values.shape[-1])
        values.flatten(0, 1).index_copy_(
            0, mask.flatten().nonzero().flatten().to(device), packed
        )
        return values, mask.to(device, non_blocking=True)


def _ground_queries(samples, cache, text_cache, model, device, settings):
    grounded, coarse_queries = [], []
    size = settings["query_batch_size"]
    for start in range(0, len(samples), size):
        batch = samples[start : start + size]
        indices = torch.tensor([cache.by_id[row["query_image_id"]] for row in batch])
        evidence = cache.load_evidence(indices).to(device)
        persons, mask = cache.load_persons(indices)
        text = _to_device(text_cache.batch(batch, conditions=False), device)
        query = model.encode_query(
            evidence,
            persons.to(device),
            mask.to(device),
            text,
            tau_bg=settings["tau_bg"],
        )
        native = cache.native_queries(batch, persons.shape[1]).to(
            device, non_blocking=True
        )
        coarse_queries.append(_CoarseQuery.from_query(native, query))
        for i, (image_index, count) in enumerate(
            zip(indices.tolist(), mask.sum(1).tolist(), strict=True)
        ):
            one = query.select(i)
            # Keep the true reference detection width so assignments stay portable.
            subjects = len(batch[i]["subjects"])
            one.logits = one.logits[:, :subjects, :count]
            one.membership = one.membership[:, :subjects, :count]
            one.subjects = one.subjects[:, :subjects]
            one.identity = one.identity[:, :count]
            one.boxes = one.boxes[:, :count]
            one.person_mask = one.person_mask[:, :count]
            grounded.append((image_index, one))
    return grounded, coarse_queries


@torch.inference_mode()
def prepare_shortlists(
    samples,
    cache,
    text_cache,
    model,
    device,
    gallery_ids,
    settings,
    *,
    description,
    extra_targets=None,
    retain_rankings=True,
):
    """Save coarse scores and identity assignments for reuse by context epochs."""
    if not samples or len(gallery_ids) < 2 or len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError("retrieval needs queries and a gallery of distinct images")
    samples = inference_samples(samples)
    positions = {image_id: i for i, image_id in enumerate(gallery_ids)}
    gallery = torch.tensor([cache.by_id[i] for i in gallery_ids])
    query_ids = torch.tensor([positions[row["query_image_id"]] for row in samples])
    with evaluating(model), torch.autocast(device.type, enabled=False):
        started = perf_counter()
        grounded, coarse_queries = _ground_queries(
            samples, cache, text_cache, model, device, settings
        )
        raw = _coarse_scores_chunked(
            cache,
            coarse_queries,
            gallery,
            settings["coarse_batch_size"],
            device,
            settings["fda_k"],
            description,
        )
        del coarse_queries
        eligible = torch.ones_like(raw, dtype=torch.bool)
        eligible[torch.arange(len(samples)), query_ids] = False
        # Gallery-order ties stay stable. Self is last and is dropped.
        normalized = normalize_fusion_rows(raw, eligible)
        order = normalized.argsort(dim=1, descending=True, stable=True)[:, :-1]
        width = min(settings["top_m"], order.shape[1])
        top = order[:, :width].contiguous()
        raw_top = raw.gather(1, top)
        norm_top = normalized.gather(1, top)
        coarse_seconds = perf_counter() - started
        complete_order = (
            {"coarse_rankings": order.contiguous()} if retain_rankings else {}
        )
        del raw, normalized, eligible, order
        identities = _GalleryIdentity(
            cache,
            model,
            gallery,
            device,
            settings["identity_batch_size"],
            settings["gpu_cache_mib"],
        )
        rows = {}
        for i, (sample, (image_index, query)) in enumerate(
            zip(samples, grounded, strict=True)
        ):
            sample_id = sample["sample_id"]
            candidates = top[i]
            extras = (extra_targets or {}).get(sample_id, ())
            extra = [
                positions[image_id]
                for image_id in extras
                if image_id != sample["query_image_id"]
            ]
            extra = sorted(set(extra) - set(candidates.tolist()))
            if extra:
                candidates = torch.cat(
                    (candidates, torch.tensor(extra, dtype=torch.long))
                )
            targets = gallery[candidates]
            assignments, coverages, per_subject = [], [], []
            for indices in candidates.split(settings["identity_batch_size"]):
                target, mask = identities.batch(indices, device)
                boxes = None
                if model.fine_matching["duplicate_iou"] < 1:
                    _, boxes, _ = cache.load_person_geometry(gallery[indices])
                    boxes = boxes.to(device)
                query_batch = query.index_select(
                    torch.zeros(len(indices), dtype=torch.long, device=device)
                )
                matched = model.match_target(query_batch, target, boxes, mask)
                assignments.append(matched.indices_cpu)
                values = torch.cat(
                    (matched.coverage[:, None], matched.subject_coverage), 1
                ).cpu()
                coverages.append(values[:, 0])
                per_subject.append(values[:, 1:])
            rows[sample_id] = {
                "query_index": image_index,
                "membership": query.membership[0].cpu(),
                "reference_boxes": query.boxes[0].cpu(),
                "reference_valid": query.person_mask[0].cpu(),
                "targets": targets,
                "local_indices": candidates.clone(),
                "assignment": torch.cat(assignments),
                "coverage": torch.cat(coverages),
                "subject_coverage": torch.cat(per_subject),
                "coarse": norm_top[i].clone(),
            }
    return {
        "sample_ids": [row["sample_id"] for row in samples],
        "gallery_ids": list(gallery_ids),
        "query_image_indices": query_ids,
        **complete_order,
        "coarse_topm": top,
        "coarse_topm_scores": raw_top,
        "coarse_normalized": norm_top,
        "rows": rows,
        "timings_seconds": {
            "coarse": coarse_seconds,
            "identity": perf_counter() - started - coarse_seconds,
        },
    }


def mine_hard_negatives(samples, fixed, identity_pools, excluded, reviewed=None):
    """Keep reviewed, correctly identified semantic contrasts on the shortlist."""
    pools = {}
    gallery_ids = fixed["gallery_ids"]
    width = fixed["coarse_topm"].shape[1]
    for sample in samples:
        key = sample["sample_id"]
        ids = identity_pools[key]
        same_ids = set(ids)
        positives = set(sample["positive_image_ids"])
        eligible = same_ids - positives - excluded.get(key, set())
        if reviewed is not None:
            eligible.intersection_update(reviewed.get(key, ()))
        row = fixed["rows"][key]
        covered = row["coverage"][:width] > 0
        candidates = [gallery_ids[i] for i in row["local_indices"][:width].tolist()]
        good, bad = [], []
        for i, image_id in enumerate(candidates):
            if covered[i]:
                if image_id in positives and image_id in same_ids:
                    good.append(i)
                if image_id in eligible:
                    bad.append(i)
        pools[key] = {"positives": good, "semantic": bad}
    return pools


@torch.inference_mode()
def retrieve_rankings(
    samples,
    cache,
    text_cache,
    model,
    device,
    *,
    gallery_ids,
    description="retrieval",
    fixed=None,
    compute_context=True,
    **settings,
):
    settings = retrieval_settings(settings)
    if fixed is None:
        fixed = prepare_shortlists(
            samples,
            cache,
            text_cache,
            model,
            device,
            gallery_ids,
            settings,
            description=description,
        )
    elif (
        list(gallery_ids) != fixed["gallery_ids"]
        or [s["sample_id"] for s in samples] != fixed["sample_ids"]
    ):
        raise ValueError("frozen shortlist does not match ranking samples/gallery")
    started = perf_counter()
    width = fixed["coarse_topm"].shape[1]
    coverage = torch.stack([row["coverage"][:width] for row in fixed["rows"].values()])
    context = torch.zeros_like(coverage)
    if compute_context:
        with evaluating(model):
            for i, sample in enumerate(
                tqdm(samples, desc=f"{description} context", leave=False)
            ):
                row = fixed["rows"][sample["sample_id"]]
                active = coverage[i].nonzero().flatten()
                if not active.numel():
                    continue
                reference = cache.load_evidence(torch.tensor([row["query_index"]])).to(
                    device
                )
                text = _to_device(text_cache.batch([sample], selections=False), device)
                query = model.prepare_context(
                    text,
                    reference,
                    row["membership"][None].to(device),
                    torch.zeros(1, dtype=torch.long, device=device),
                )
                for indices in active.split(settings["fine_batch_size"]):
                    assignment = row["assignment"][indices]
                    target = cache.load_evidence(
                        row["targets"][indices], slots=assignment
                    ).to(device)
                    values = model.score_aligned_context(
                        query,
                        target,
                        torch.zeros(len(indices), dtype=torch.long, device=device),
                        torch.arange(len(indices), device=device),
                        assignment.to(device),
                    )
                    context[i, indices] = values.cpu()
    scored = score_shortlist(fixed["coarse_normalized"], coverage, context, settings)
    order, top = fixed["coarse_rankings"], fixed["coarse_topm"]
    offset = torch.tensor(
        [row["membership"].shape[-1] for row in fixed["rows"].values()]
    )
    people = int(offset.max())
    subjects = max(row["membership"].shape[0] for row in fixed["rows"].values())
    assignments = torch.full((len(samples), width, people), -1, dtype=torch.long)
    memberships = torch.zeros(len(samples), subjects, people)
    subject_coverage = torch.zeros(len(samples), width, subjects)
    subject_mask = torch.zeros(len(samples), subjects, dtype=torch.bool)
    boxes = torch.zeros(len(samples), people, 4)
    person_mask = torch.zeros(len(samples), people, dtype=torch.bool)
    for i, row in enumerate(fixed["rows"].values()):
        count, slots = row["membership"].shape
        assignments[i, :, :slots] = row["assignment"][:width]
        memberships[i, :count, :slots] = row["membership"]
        subject_mask[i, :count] = True
        boxes[i, :slots] = row["reference_boxes"]
        person_mask[i, :slots] = row["reference_valid"]
        subject_coverage[i, :, :count] = row["subject_coverage"][:width]
    return {
        **{
            key: fixed[key]
            for key in (
                "sample_ids",
                "gallery_ids",
                "query_image_indices",
                "coarse_rankings",
                "coarse_topm",
                "coarse_topm_scores",
                "coarse_normalized",
            )
        },
        "rankings": rerank_topm(order, top, scored["fused_topm_scores"]),
        "matched_indices": assignments,
        "membership": memberships,
        "subject_mask": subject_mask,
        "query_boxes": boxes,
        "query_person_mask": person_mask,
        "query_detection_indices": torch.arange(people)
        .expand_as(person_mask)
        .masked_fill(~person_mask, -1),
        "subject_coverage": subject_coverage,
        "coverage": coverage,
        "context": context,
        **scored,
        "schema_version": SCORE_SCHEMA_VERSION,
        "score_schema_version": SCORE_SCHEMA_VERSION,
        "fine_matching": model.fine_matching,
        "score_config": score_configuration(settings),
        "timings_seconds": {
            **fixed["timings_seconds"],
            "rerank": perf_counter() - started,
        },
    }
