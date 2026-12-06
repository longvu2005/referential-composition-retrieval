"""Case-balanced query batches and reproducible candidate sampling."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch

from rcr.common.data import required_identity_ids
from rcr.common.io import index_unique, iter_jsonl
from rcr.dataset.positives import check_positive_context, validate_positive_set
from rcr.proposed.supervision import head_identity

CONTEXT_POSITIVES = 3
CONTEXT_SEMANTIC = 9


def training_batches(samples, batch_size, generator, *, case_balanced=True):
    """Draw one epoch and group rows by Subject count for tensor collation."""
    count = len(samples)
    if not count:
        return []
    if case_balanced:
        counts = Counter(row["case_type"] for row in samples)
        weights = torch.tensor(
            [1 / math.sqrt(counts[row["case_type"]]) for row in samples],
            dtype=torch.double,
        )
        order = torch.multinomial(weights, count, replacement=True, generator=generator)
    else:
        order = torch.randperm(count, generator=generator)

    groups = defaultdict(list)
    for index in order.tolist():
        row = samples[index]
        groups[len(row["subjects"])].append(row)
    batches = [
        rows[start : start + batch_size]
        for rows in groups.values()
        for start in range(0, len(rows), batch_size)
    ]
    order = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[index] for index in order]


@dataclass(frozen=True, slots=True)
class PartialIdentity:
    """Distinct missing IDs and fully absent Subject slots from train GT."""

    missing_ids: frozenset[str]
    missing_subjects: frozenset[int]
    overlap: int


def annotation_candidate_pools(data, samples, gallery_ids, *, include_partial=True):
    """Index same-ID candidates and optional partial-ID examples for base training."""
    by_identity = defaultdict(set)
    by_image = {}
    for image_id in gallery_ids:
        identities = {
            identity
            for box in data.gt_head_boxes_by_image.get(image_id, [])
            if (identity := head_identity(box)) is not None
        }
        by_image[image_id] = identities
        for identity in identities:
            by_identity[identity].add(image_id)

    gallery_order = {image_id: index for index, image_id in enumerate(gallery_ids)}
    pools, partial = {}, {}
    for sample in samples:
        identities = set(map(str, required_identity_ids(sample)))
        images = set.intersection(*(by_identity[identity] for identity in identities))
        images.discard(sample["query_image_id"])
        sample_id = sample["sample_id"]
        pools[sample_id] = sorted(images, key=gallery_order.__getitem__)
        if not include_partial or len(identities) < 2:
            continue
        subjects = [set(map(str, s["identity_ids"])) for s in sample["subjects"]]
        overlapping = set.union(*(by_identity[identity] for identity in identities))
        partial[sample_id] = {}
        patterns = {}
        for image_id in sorted(overlapping - images, key=gallery_order.__getitem__):
            missing = frozenset(identities - by_image[image_id])
            if 0 < len(missing) < len(identities):
                if missing not in patterns:
                    patterns[missing] = PartialIdentity(
                        missing,
                        frozenset(
                            i for i, ids in enumerate(subjects) if ids <= missing
                        ),
                        len(identities) - len(missing),
                    )
                partial[sample_id][image_id] = patterns[missing]
    return pools, partial


def identity_candidate_pools(data, samples, gallery_ids):
    """Images containing every required identity, using train annotations only."""
    return annotation_candidate_pools(
        data, samples, gallery_ids, include_partial=False
    )[0]


def reviewed_candidate_pools(path, samples):
    """Read the scope of a custom review catalog against finalized train labels."""
    by_id = {row["sample_id"]: row for row in samples}
    catalog = index_unique(
        (row for row in iter_jsonl(path) if row["sample_id"] in by_id),
        "sample_id",
        "positive catalog",
    )
    # Final rows contain both the selected pair and the reviewed instruction.
    check_positive_context(
        list(catalog.values()),
        [by_id[sample_id] for sample_id in catalog],
        samples,
        samples,
    )
    pools = {}
    for sample_id, row in catalog.items():
        validate_positive_set(row, by_id[sample_id])
        pools[sample_id] = {candidate["image_id"] for candidate in row["candidates"]}
    return pools


def sampling_settings(config):
    settings = {
        "positives_per_query": 2,
        "identity_fraction": 0.5,
        "warmup_epochs": 1,
        "partial_id_quota": 0,
    }
    if not isinstance(config, dict):
        raise ValueError("train.sampling must be a mapping")
    if unknown := config.keys() - settings.keys():
        raise ValueError(
            f"unknown train.sampling settings: {', '.join(sorted(unknown))}"
        )
    settings.update(config)
    for key, minimum in (
        ("positives_per_query", 1),
        ("warmup_epochs", 0),
        ("partial_id_quota", 0),
    ):
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"train.sampling.{key} must be an integer >= {minimum}")
    fraction = settings["identity_fraction"]
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError("train.sampling.identity_fraction must be in [0, 1]")
    return settings


class CandidateIndex:
    """Precomputed positives, exclusions and same-ID candidates."""

    def __init__(
        self, samples, gallery_ids, identity_pools, excluded=None, *, partial_pools=None
    ):
        self.gallery = tuple(gallery_ids)
        gallery = set(self.gallery)
        self.rows = {}
        self.partial = {}
        for sample in samples:
            sample_id = sample["sample_id"]
            positives = list(
                dict.fromkeys(
                    image_id
                    for image_id in sample["positive_image_ids"]
                    if image_id in gallery and image_id != sample["query_image_id"]
                )
            )
            forbidden = (
                set(positives)
                | {sample["query_image_id"]}
                | set((excluded or {}).get(sample_id, ()))
            )
            identity = [
                image_id
                for image_id in identity_pools.get(sample_id, ())
                if image_id in gallery and image_id not in forbidden
            ]
            self.rows[sample_id] = positives, forbidden, identity
            if partial_pools:
                self.partial[sample_id] = {
                    image_id: info
                    for image_id, info in partial_pools.get(sample_id, {}).items()
                    if image_id in gallery and image_id not in forbidden
                }


def _draw(pool, count, generator):
    if not pool or count == 0:
        return []
    order = torch.randperm(len(pool), generator=generator)[:count].tolist()
    return [pool[index] for index in order]


def _random_negatives(gallery, forbidden, count, generator):
    """Uniform sampling without replacement; avoid scanning a large gallery."""
    selected = []
    while len(selected) < count:
        draws = torch.randint(len(gallery), (max(16, 2 * count),), generator=generator)
        for index in draws.tolist():
            image_id = gallery[index]
            if image_id not in forbidden:
                selected.append(image_id)
                forbidden.add(image_id)
                if len(selected) == count:
                    break
        if len(gallery) - len(forbidden) < count - len(selected):
            raise ValueError("not enough negative gallery images")
    return selected


def _partial_negatives(sample, pool, row, count, quota, generator):
    """Sample partial IDs for base training with the annotated omission patterns."""
    if not pool:
        return []
    present = [pool[image_id] for image_id in row if image_id in pool]
    count = min(count, max(0, quota - len(present)))
    if not count:
        return []
    row_ids = set(row)
    available = {i: info for i, info in pool.items() if i not in row_ids}
    missing_counts = Counter(i for info in present for i in info.missing_ids)
    selected = []

    def choose(images):
        single = [i for i in images if len(available[i].missing_ids) == 1]
        if single:
            frequency = {
                i: missing_counts[next(iter(available[i].missing_ids))] for i in single
            }
            least = min(frequency.values())
            images = [i for i in single if frequency[i] == least]
        image_id = _draw(images, 1, generator)[0]
        info = available.pop(image_id)
        selected.append(image_id)
        present.append(info)
        missing_counts.update(info.missing_ids)

    requirements = [
        lambda info: bool(info.missing_subjects),
        lambda info: not info.missing_subjects,
    ]
    subjects = [set(map(str, s["identity_ids"])) for s in sample["subjects"]]
    if len(subjects) == 2 and all(len(ids) == 1 for ids in subjects):
        requirements = [
            lambda info, slot=slot: slot in info.missing_subjects for slot in range(2)
        ]
    uncovered = [
        requirement
        for requirement in requirements
        if not any(requirement(info) for info in present)
        and any(requirement(info) for info in available.values())
    ]
    # Reserve representatives only if they fit together. With one remaining
    # slot, the single-ID priority takes precedence over an absent multi-ID Subject.
    if len(uncovered) <= count:
        for requirement in uncovered:
            choose([i for i, info in available.items() if requirement(info)])

    single_target = min(4, quota)
    while len(selected) < count:
        single = [i for i, info in available.items() if len(info.missing_ids) == 1]
        if (
            sum(len(info.missing_ids) == 1 for info in present) >= single_target
            or not single
        ):
            break
        choose(single)

    while len(selected) < count and available:
        groups = defaultdict(list)
        for image_id, info in available.items():
            groups[info.overlap].append(image_id)
        overlaps = sorted(groups)
        # Rescale the powers by their maximum to keep large ID sets finite.
        weights = torch.tensor([2.0 ** (r - max(overlaps)) for r in overlaps])
        group = torch.multinomial(weights, 1, generator=generator).item()
        image_id = _draw(groups[overlaps[group]], 1, generator)[0]
        selected.append(image_id)
        available.pop(image_id)
    return selected


@dataclass
class SampledCandidates:
    images: list[list[str]]
    partial_id_count: int


def sample_candidates(
    samples,
    num_candidates,
    generator,
    *,
    index,
    positives_per_query=2,
    identity_fraction=0.5,
    partial_id_quota=0,
):
    """Retain split-local warm-up sampling for the shared supervised identity head."""
    rows = []
    partial_count = 0
    for sample in samples:
        sample_id = sample["sample_id"]
        positives, base_forbidden, identity_pool = index.rows[sample_id]
        count = min(positives_per_query, len(positives), num_candidates - 1)
        row = _draw(positives, count, generator)
        forbidden = set(base_forbidden).union(row)
        quota = int((num_candidates - count) * identity_fraction)
        same_id = _draw(
            [key for key in identity_pool if key not in forbidden], quota, generator
        )
        row.extend(same_id)
        forbidden.update(same_id)
        partial = _partial_negatives(
            sample,
            index.partial.get(sample_id, {}),
            row,
            num_candidates - len(row),
            partial_id_quota,
            generator,
        )
        row.extend(partial)
        forbidden.update(partial)
        row.extend(
            _random_negatives(
                index.gallery, forbidden, num_candidates - len(row), generator
            )
        )
        partial_count += sum(image in index.partial.get(sample_id, {}) for image in row)
        permutation = torch.randperm(num_candidates, generator=generator).tolist()
        rows.append([row[i] for i in permutation])
    return SampledCandidates(rows, partial_count)


def sample_context_candidates(
    samples, pools, fixed, verified, generator, coverage_weight
):
    """Reserve hard and diverse same-ID candidates and the reviewed text contrast."""
    plans = []
    for sample in samples:
        key = sample["sample_id"]
        pool, row = pools[key], fixed["rows"][key]
        positives = _draw(pool["positives"], CONTEXT_POSITIVES, generator)
        negatives = pool["semantic"]
        pairs = []
        if positives and negatives:
            base = (
                row["coarse"] + coverage_weight * row["coverage"][: len(row["coarse"])]
            )
            # Preserve hard candidates near or above a positive's frozen score.
            gap = base[negatives][None] - base[positives][:, None]
            priority = (gap.clamp(max=0) - 0.2 * gap.clamp(min=0)).amax(0)
            order = priority.argsort(descending=True, stable=True).tolist()
            hard = [negatives[i] for i in order[: CONTEXT_SEMANTIC - 2]]
            diverse = _draw(
                [negatives[i] for i in order[len(hard) :]],
                CONTEXT_SEMANTIC - len(hard),
                generator,
            )
            pairs = [(p, n) for p in positives for n in hard + diverse]
        text = verified.get(key)
        plans.append({"image": pairs, "text": text})
    return plans
