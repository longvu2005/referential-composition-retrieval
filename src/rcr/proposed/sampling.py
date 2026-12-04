"""Case-balanced query batches and reproducible candidate sampling."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import torch

from rcr.common.data import required_identity_ids
from rcr.common.io import index_unique, iter_jsonl
from rcr.dataset.positives import check_positive_context, validate_positive_set
from rcr.proposed.supervision import head_identity

CONTEXT_POSITIVES = 3
CONTEXT_SEMANTIC = 9
CONTEXT_REJECTION = 4
CONTEXT_CANDIDATES = CONTEXT_POSITIVES + CONTEXT_SEMANTIC + CONTEXT_REJECTION


def reciprocal_condition_options(samples, excluded, reviewed=None):
    """Find two-way negatives among original conditions and reviewed positives."""
    groups = defaultdict(list)
    for row in samples:
        subjects = tuple(
            (s["subject_id"], tuple(sorted(map(str, s["identity_ids"]))))
            for s in row["subjects"]
        )
        groups[row["query_image_id"], row["case_type"], subjects].append(row)
    for rows in groups.values():
        for a, b in combinations(rows, 2):
            if (
                a["final_change"].casefold().split()
                == b["final_change"].casefold().split()
            ):
                continue
            aid, bid = a["sample_id"], b["sample_id"]
            apos, bpos = set(a["positive_image_ids"]), set(b["positive_image_ids"])
            aneg = bpos - apos - excluded.get(aid, set()) - {a["query_image_id"]}
            bneg = apos - bpos - excluded.get(bid, set()) - {b["query_image_id"]}
            if reviewed is not None:
                aneg.intersection_update(reviewed.get(aid, ()))
                bneg.intersection_update(reviewed.get(bid, ()))
            if aneg and bneg:
                yield (aid, bid), (sorted(bneg), sorted(aneg)), a["case_type"]


def natural_condition_negatives(samples, excluded, reviewed=None):
    result = defaultdict(set)
    for (aid, bid), (apos, bpos), _ in reciprocal_condition_options(
        samples, excluded, reviewed
    ):
        result[aid].update(bpos)
        result[bid].update(apos)
    return result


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
class ReciprocalPair:
    """Two original queries and their respective correct target images."""

    sample_ids: tuple[str, str]
    positives: tuple[str, str]
    case_type: str


def choose_reciprocal_pairs(options, pools, context_weight):
    """Choose one shared contrast per query pair on the frozen, covered shortlists."""
    for (aid, bid), (apos, bpos), case in options:
        left, right = pools[aid], pools[bid]
        a_images = sorted(set(apos) & set(left["positives"]) & set(right["natural"]))
        b_images = sorted(set(bpos) & set(right["positives"]) & set(left["natural"]))
        if not a_images or not b_images:
            continue

        def priority(pair, left=left, right=right):
            a, b = pair
            gaps = [
                abs(pool["base_scores"][a] - pool["base_scores"][b])
                for pool in (left, right)
            ]
            ranks = sum(pool["base_ranks"][i] for pool in (left, right) for i in pair)
            reachable = sum(max(0.0, gap - 2 * context_weight) for gap in gaps)
            return reachable, ranks, sum(gaps)

        images = min(((a, b) for a in a_images for b in b_images), key=priority)
        yield ReciprocalPair((aid, bid), images, case)


def reciprocal_training_batches(
    samples, batch_size, generator, pairs, *, case_balanced
):
    """Reserve room for both directions within the epoch's query budget."""
    chosen, used = [], set()
    if batch_size >= 2 and len(samples) >= 2:
        groups = defaultdict(list)
        for pair in pairs:
            groups[pair.case_type].append(pair)
        limit = max(1, len(samples) // 8)
        for case in ("RELATIONAL", "DUAL", "GROUP", "INDIVIDUAL"):
            for pair in _draw(groups[case], len(groups[case]), generator):
                if len(chosen) < limit and used.isdisjoint(pair.sample_ids):
                    chosen.append(pair)
                    used.update(pair.sample_ids)
    ordinary = (
        [row for row in samples if row["sample_id"] not in used] if used else samples
    )
    batches = [
        (rows, [])
        for rows in training_batches(
            ordinary, batch_size, generator, case_balanced=case_balanced
        )
    ]
    if not chosen:
        return batches
    by_id = {sample["sample_id"]: sample for sample in samples}
    by_subjects = defaultdict(list)
    for pair in chosen:
        by_subjects[len(by_id[pair.sample_ids[0]]["subjects"])].append(pair)
    width = batch_size // 2
    for group in by_subjects.values():
        for start in range(0, len(group), width):
            selected = group[start : start + width]
            batches.append(
                ([by_id[key] for pair in selected for key in pair.sample_ids], selected)
            )
    return _draw(batches, len(batches), generator)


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
        "semantic_redraw": True,
        "rejection_top_m": 500,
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
        ("rejection_top_m", 1),
        ("warmup_epochs", 0),
        ("partial_id_quota", 0),
    ):
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"train.sampling.{key} must be an integer >= {minimum}")
    fraction = settings["identity_fraction"]
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError("train.sampling.identity_fraction must be in [0, 1]")
    if type(settings["semantic_redraw"]) is not bool:
        raise ValueError("train.sampling.semantic_redraw must be a boolean")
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


def _draw_one(pool, generator):
    if len(pool) == 1:
        return pool[0]
    return pool[int(torch.randint(len(pool), (), generator=generator))]


def _targeted_negatives(pool, positives, negatives, weight, temperature):
    """Prioritize large AP swaps at margins the context residual can change."""
    if not negatives:
        return []
    base, ranks = pool["base_scores"], pool["base_ranks"]
    current = pool["scores"]
    gap = (
        torch.tensor([base[k] for k in negatives])[None]
        - torch.tensor([base[k] for k in positives])[:, None]
    )
    margin = (
        torch.tensor([current[k] for k in negatives])[None]
        - torch.tensor([current[k] for k in positives])[:, None]
    )
    rp = torch.tensor([ranks[k] for k in positives])[:, None]
    rn = torch.tensor([ranks[k] for k in negatives])[None]
    first, last = torch.minimum(rp, rn), torch.maximum(rp, rn)
    hits = torch.zeros(pool["width"])
    hits[pool["positive_ranks"]] = 1
    precision = (hits / torch.arange(1, len(hits) + 1)).cumsum(0)
    hits = hits.cumsum(0)
    gain = (
        (hits[first] + (rn < rp)) / (first + 1)
        - hits[last] / (last + 1)
        + precision[last - 1]
        - precision[first]
    ).clamp_min(0)
    # Full AP's positive count is constant within a query and cancels in ordering.
    attainable = (-((gap.abs() - 2 * weight).clamp_min(0) / 0.35)).exp()
    priority = gain.sqrt() * (1 + margin / temperature).sigmoid() * attainable
    order = priority.amax(0).argsort(descending=True, stable=True).tolist()
    return [negatives[i] for i in order]


def _sample_targeted(
    pool, count, generator, rejection_enabled, weight, temperature, required=None
):
    positives = _draw(pool["positives"], min(CONTEXT_POSITIVES, count - 1), generator)
    if required is not None:
        positive, negative = required
        if positive not in pool["positives"] or negative not in pool["semantic"]:
            raise ValueError("a reciprocal contrast must have both targets in its pool")
        if positive not in positives:
            positives[-1] = positive
    if not positives:
        return [], [], []
    budget = count - len(positives)
    rejection = pool["rejection"] if rejection_enabled else []
    reject_quota = min(
        CONTEXT_REJECTION, len(rejection), max(1, budget // 3), budget - bool(required)
    )
    semantic = _targeted_negatives(
        pool, positives, pool["semantic"], weight, temperature
    )
    sem_quota = min(CONTEXT_SEMANTIC, budget - reject_quota)
    if sem_quota and semantic:
        natural = set(pool["natural"])
        forced = [required[1]] if required is not None else []
        forced.extend(
            [k for k in semantic if k in natural and k not in forced][
                : min(3, sem_quota) - len(forced)
            ]
        )
        other = [k for k in semantic if k not in forced]
        hard = other[: max(0, sem_quota - 2 - len(forced))]
        semantic = (
            forced
            + hard
            + _draw(other[len(hard) :], sem_quota - len(hard) - len(forced), generator)
        )
    else:
        semantic = []
    rejected = []
    if reject_quota:
        ranked = _targeted_negatives(pool, positives, rejection, weight, temperature)
        guard = set(pool["guard"])
        reserved = [k for k in ranked if k in guard][:1]
        other = [k for k in ranked if k not in reserved]
        hard = other[: max(0, reject_quota - 1 - len(reserved))]
        rejected = (
            reserved
            + hard
            + _draw(
                other[len(hard) :], reject_quota - len(hard) - len(reserved), generator
            )
        )
    return positives, semantic, rejected


@dataclass
class SampledCandidates:
    images: list[list[str]]
    hard_identity_ids: list[set[str]]
    semantic_pairs: list[list[tuple[str, str]]] | None
    semantic_base_violations: int
    partial_id_count: int


def sample_candidates(
    samples,
    num_candidates,
    generator,
    *,
    index: CandidateIndex,
    positives_per_query=2,
    identity_fraction=0.5,
    hard_pools=None,
    semantic_redraw=True,
    rejection_enabled=False,
    partial_id_quota=0,
    context_score_weight=0.16,
    context_temperature=0.12,
    required_pairs=None,
):
    """Draw one base-conditioned negative per positive when mining is active."""
    if type(num_candidates) is not int or num_candidates < 2:
        raise ValueError("training requires at least two candidates")
    if rejection_enabled and hard_pools is None:
        raise ValueError("rejection sampling requires a prepared coarse shortlist")
    rows, hard_identity_ids, pairs_by_query = [], [], []
    semantic_base_violations = partial_id_count = 0
    required_pairs = required_pairs or {}
    for sample in samples:
        sample_id = sample["sample_id"]
        positives, base_forbidden, identity_pool = index.rows[sample_id]
        pools = hard_pools[sample_id] if hard_pools is not None else None
        if pools is not None and "base_scores" in pools:
            selected, semantic, rejected = _sample_targeted(
                pools,
                num_candidates,
                generator,
                rejection_enabled,
                context_score_weight,
                context_temperature,
                required_pairs.get(sample_id),
            )
            row = selected + semantic + rejected
            pairs = [(p, n) for p in selected for n in semantic]
            semantic_base_violations += sum(
                pools["base_scores"][n] >= pools["base_scores"][p] for p, n in pairs
            )
            if not row:
                row = _draw(
                    positives, min(len(positives), num_candidates - 1), generator
                )
            # Filler preserves batch shape and cannot enter any bounded ranking pair.
            forbidden = base_forbidden.union(row)
            row.extend(
                _random_negatives(
                    index.gallery, forbidden, num_candidates - len(row), generator
                )
            )
            permutation = torch.randperm(len(row), generator=generator).tolist()
            rows.append([row[i] for i in permutation])
            hard_identity_ids.append(set(rejected))
            pairs_by_query.append(pairs)
            partial_pool = index.partial.get(sample_id, {})
            partial_id_count += sum(image in partial_pool for image in row)
            continue
        rejection_pool = pools["rejection"] if rejection_enabled else ()
        positive_limit = num_candidates - 1
        row_generator = generator
        if pools is not None:
            # Reserve room for one semantic negative per positive and one rejection.
            positive_limit = max(1, (num_candidates - bool(rejection_pool)) // 2)
            # A redraw must leave later positives and rejection draws paired
            # across runs of the uniform and base-conditioned samplers.
            seed = int(torch.randint(2**63 - 1, (), generator=generator))
            row_generator = torch.Generator().manual_seed(seed)
        positive_count = min(positives_per_query, len(positives), positive_limit)
        row = _draw(positives, positive_count, row_generator)
        forbidden = set(base_forbidden)
        rejection = (
            index.gallery[_draw_one(rejection_pool, row_generator)]
            if rejection_pool
            else None
        )

        pairs = []
        if pools is not None and (negative_scores := pools["negative_scores"]):
            negative_images = list(negative_scores)
            for positive in row[:positive_count]:
                positive_score = pools["positive_scores"].get(positive)
                if positive_score is None:
                    continue
                negative = _draw_one(negative_images, row_generator)
                if (
                    semantic_redraw
                    and len(negative_images) > 1
                    and negative_scores[negative] < positive_score
                ):
                    negative = _draw_one(negative_images, row_generator)
                semantic_base_violations += negative_scores[negative] >= positive_score
                pairs.append((positive, negative))
                if negative not in forbidden:
                    row.append(negative)
                    forbidden.add(negative)
        pairs_by_query.append(pairs)

        same_id_count = len(row) - positive_count
        hard = set()
        if rejection is not None and len(row) < num_candidates:
            row.append(rejection)
            forbidden.add(rejection)
            hard.add(rejection)
        hard_identity_ids.append(hard)

        identity_quota = int((num_candidates - positive_count) * identity_fraction)
        identity_count = min(
            num_candidates - len(row),
            max(0, identity_quota - same_id_count),
        )
        if identity_count:
            identity = _draw(
                [image for image in identity_pool if image not in forbidden],
                identity_count,
                row_generator,
            )
            row.extend(identity)
            forbidden.update(identity)
        partial_pool = index.partial.get(sample_id, {}) if pools is None else {}
        if partial_pool and partial_id_quota:
            partial = _partial_negatives(
                sample,
                partial_pool,
                row,
                num_candidates - len(row),
                partial_id_quota,
                row_generator,
            )
            row.extend(partial)
            forbidden.update(partial)
        row.extend(
            _random_negatives(
                index.gallery, forbidden, num_candidates - len(row), row_generator
            )
        )
        partial_id_count += sum(image in partial_pool for image in row)
        permutation = torch.randperm(num_candidates, generator=row_generator).tolist()
        rows.append([row[position] for position in permutation])

    return SampledCandidates(
        rows,
        hard_identity_ids,
        pairs_by_query if hard_pools is not None else None,
        semantic_base_violations,
        partial_id_count,
    )
