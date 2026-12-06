"""Stage-specific batches over the immutable feature stores."""

import torch
from torch import Tensor

from rcr.common.data import required_identity_ids
from rcr.proposed.identity import IdentityLayout


def _identity_labels(rows, vocabulary: dict[str, int]) -> Tensor:
    return torch.tensor(
        [
            [
                -1
                if identity is None
                else vocabulary.setdefault(str(identity), len(vocabulary))
                for identity in identities
            ]
            for identities in rows
        ],
        dtype=torch.long,
    ).reshape(len(rows), len(rows[0]))


def build_supervision(identity_rows, subjects, vocabulary=None):
    """Build Subject membership targets and local identity-class labels."""
    vocabulary = {} if vocabulary is None else vocabulary
    labels = _identity_labels(identity_rows, vocabulary)
    width = max(len(row) for row in subjects)
    targets = torch.zeros(len(identity_rows), width, labels.shape[1])
    for n, (identities, subject_rows) in enumerate(
        zip(identity_rows, subjects, strict=True)
    ):
        for s, subject in enumerate(subject_rows):
            required = set(map(str, subject["identity_ids"]))
            targets[n, s] = torch.tensor(
                [
                    identity is not None and str(identity) in required
                    for identity in identities
                ]
            )
    return targets, labels


def _deduplicated_masks(
    samples,
    candidates,
    positives,
    query_labels,
    target_labels,
    query_mask,
    target_mask,
):
    """Use each annotated crop once in the supervised contrastive loss."""
    seen = set()

    def unseen(image_id, valid):
        keep = torch.zeros_like(valid)
        for person in valid.nonzero(as_tuple=False).flatten().tolist():
            key = (image_id, person)
            if key not in seen:
                seen.add(key)
                keep[person] = True
        return keep

    query_keep = torch.stack(
        [
            unseen(row["query_image_id"], query_mask[n] & (query_labels[n] >= 0))
            for n, row in enumerate(samples)
        ]
    )
    target_keep = torch.zeros_like(target_mask)
    width = len(candidates[0])
    for n, image_ids in enumerate(candidates):
        for j, image_id in enumerate(image_ids):
            if image_id in positives[n]:
                i = n * width + j
                target_keep[i] = unseen(
                    image_id, target_mask[i] & (target_labels[i] >= 0)
                )
    return query_keep, target_keep, seen


def prepare_visual_batch(
    samples,
    candidate_image_ids,
    cache,
    *,
    supervision,
    identity_crops=(),
    identity_sampling=None,
):
    """Warm-up builds only grounding and identity supervision."""
    batch_size = len(samples)
    candidates_per_query = len(candidate_image_ids[0])
    if len(samples) != len(candidate_image_ids) or any(
        len(ids) != candidates_per_query
        or len(set(ids)) != len(ids)
        or sample["query_image_id"] in ids
        for sample, ids in zip(samples, candidate_image_ids, strict=True)
    ):
        raise ValueError(
            "warm-up candidates must be unique, exclude self and have equal width"
        )
    query_image_ids = [row["query_image_id"] for row in samples]
    query_indices = torch.tensor([cache.by_id[key] for key in query_image_ids])
    target_image_ids = [image_id for row in candidate_image_ids for image_id in row]
    target_indices = torch.tensor([cache.by_id[key] for key in target_image_ids])
    q_people, q_mask = cache.load_persons(query_indices)
    t_people, t_mask = cache.load_persons(target_indices)
    positives = [set(row["positive_image_ids"]) for row in samples]
    q_ids = supervision.load_ids(query_image_ids, q_people.shape[1])
    t_ids = [[None] * t_people.shape[1] for _ in range(len(target_indices))]
    labeled_slots = [
        (n * candidates_per_query + j, image_id)
        for n, image_ids in enumerate(candidate_image_ids)
        for j, image_id in enumerate(image_ids)
        if image_id in positives[n]
    ]
    if labeled_slots:
        rows = supervision.load_ids(
            [image_id for _, image_id in labeled_slots], t_people.shape[1]
        )
        for (index, _), identities in zip(labeled_slots, rows, strict=True):
            t_ids[index] = identities

    vocabulary: dict[str, int] = {}
    grounding_targets, query_labels = build_supervision(
        q_ids, [row["subjects"] for row in samples], vocabulary
    )
    target_labels = _identity_labels(t_ids, vocabulary)
    query_identity_mask, target_identity_mask, seen = _deduplicated_masks(
        samples,
        candidate_image_ids,
        positives,
        query_labels,
        target_labels,
        q_mask,
        t_mask,
    )

    # This branch is absent at fraction=0, during warmup, or with no ID budget.
    mining = (
        identity_sampling is not None
        and identity_sampling["max_crops"] > 0
        and identity_sampling["hard_negative_fraction"] > 0
    )
    safe_ids = {}
    if mining:
        other_ids = target_image_ids + [image_id for image_id, _, _ in identity_crops]
        image_ids = list(dict.fromkeys(query_image_ids + other_ids))
        safe_ids = dict(
            zip(
                image_ids,
                supervision.load_ids(image_ids, supplemental=True),
                strict=True,
            )
        )

    extra = []
    for image_id, person, identity in identity_crops:
        if mining and (
            identity is None
            or person >= len(safe_ids[image_id])
            or safe_ids[image_id][person] != str(identity)
        ):
            continue
        if (image_id, person) not in seen:
            seen.add((image_id, person))
            extra.append((image_id, person, identity))
    extra_batch = {}
    if extra:
        people_by_image = {
            image_id: cache.person_row(cache.by_id[image_id])
            for image_id in dict.fromkeys(image_id for image_id, _, _ in extra)
        }
        extra_batch = {
            "extra_identity_persons": torch.stack(
                [people_by_image[image_id][person] for image_id, person, _ in extra]
            ).float(),
            "extra_identity_labels": _identity_labels(
                [[identity for _, _, identity in extra]], vocabulary
            )[0],
        }

    if mining:
        # Deduplicate physical detections on CPU, once, before model execution.
        # Extra crops may reuse target embeddings instead of a second ID forward.
        base_seen = {
            (row["query_image_id"], person)
            for n, row in enumerate(samples)
            for person in q_mask[n].nonzero(as_tuple=True)[0].tolist()
        }
        base_seen.update(
            (image_id, person)
            for n, row in enumerate(candidate_image_ids)
            for j, image_id in enumerate(row)
            if image_id in positives[n]
            for person in t_mask[n * candidates_per_query + j]
            .nonzero(as_tuple=True)[0]
            .tolist()
        )
        target_positions, supplemental = {}, []
        for n, row in enumerate(candidate_image_ids):
            for j, image_id in enumerate(row):
                if image_id in positives[n]:
                    continue
                slot = n * candidates_per_query + j
                for person, identity in enumerate(safe_ids[image_id]):
                    key = (image_id, person)
                    if identity is None or not t_mask[slot, person] or key in base_seen:
                        continue
                    base_seen.add(key)
                    index = slot * t_people.shape[1] + person
                    target_positions[key] = index
                    supplemental.append((index, identity))
        required = {str(i) for row in samples for i in required_identity_ids(row)}
        anchor_mask = torch.zeros_like(q_mask)
        anchor_seen = set()
        for n, (row, ids) in enumerate(zip(samples, q_ids, strict=True)):
            requested = set(map(str, required_identity_ids(row)))
            safe = safe_ids[row["query_image_id"]]
            for person, identity in enumerate(ids):
                key = (row["query_image_id"], person)
                if (
                    q_mask[n, person]
                    and identity is not None
                    and person < len(safe)
                    and safe[person] == str(identity)
                    and str(identity) in requested
                    and key not in anchor_seen
                ):
                    anchor_seen.add(key)
                    anchor_mask[n, person] = True
        # Deduplicate requested anchors separately: an earlier query of the same
        # image may contain this person without requesting their identity.
        extra_batch.update(
            identity_sampling=identity_sampling,
            identity_anchor_mask=anchor_mask,
            supplemental_target_indices=torch.tensor(
                [index for index, _ in supplemental], dtype=torch.long
            ),
            supplemental_target_labels=_identity_labels(
                [[identity for _, identity in supplemental]], vocabulary
            )[0],
            extra_identity_positive_mask=torch.tensor(
                [str(identity) in required for _, _, identity in extra],
                dtype=torch.bool,
            ),
            extra_identity_target_indices=torch.tensor(
                [
                    target_positions.get((image_id, person), -1)
                    for image_id, person, _ in extra
                ],
                dtype=torch.long,
            ),
        )

    return {
        **extra_batch,
        "query_evidence": cache.load_evidence(query_indices),
        "query_persons": q_people,
        "query_person_mask": q_mask,
        "query_identity_labels": query_labels,
        "query_identity_mask": query_identity_mask,
        "grounding_targets": grounding_targets,
        "grounding_disjoint_heads": supervision.disjoint_head_mask(
            samples, grounding_targets
        ),
        "target_persons": t_people.unflatten(0, (batch_size, candidates_per_query)),
        "target_mask": t_mask.unflatten(0, (batch_size, candidates_per_query)),
        "target_identity_labels": target_labels.unflatten(
            0, (batch_size, candidates_per_query)
        ),
        "target_identity_mask": target_identity_mask.unflatten(
            0, (batch_size, candidates_per_query)
        ),
    }


def build_batch(
    samples,
    candidate_image_ids,
    cache,
    text_cache,
    device,
    *,
    visual_batch=None,
    **kwargs,
):
    """Transfer warm-up inputs and retain CPU identity label positions."""
    batch = (
        prepare_visual_batch(samples, candidate_image_ids, cache, **kwargs)
        if visual_batch is None
        else visual_batch
    )
    layout = IdentityLayout.from_batch(batch)
    positions = layout.positions["target_identity_mask"]
    if "supplemental_target_indices" in layout.host:
        positions = torch.cat(
            (positions, layout.host["supplemental_target_indices"])
        ).unique()
    observations = batch["target_persons"].flatten(0, 2).index_select(0, positions)
    batch = {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
        if key != "target_persons"
    }
    batch["target_identity_positions"] = positions.to(device, non_blocking=True)
    batch["target_identity_features"] = observations.to(device, non_blocking=True)
    batch["query_evidence"] = batch["query_evidence"].to(device)
    batch.update(
        {
            key: value.to(device, non_blocking=True)
            for key, value in text_cache.batch(samples, conditions=False).items()
        }
    )
    layout.bind(batch)
    batch["identity_layout"] = layout
    return batch


def build_context_batch(samples, plans, fixed, cache, text_cache):
    """Gather frozen assignments once per image/assignment, including text contrasts."""
    text_rows, reference_image, members = [], [], []
    target_keys, score_keys = {}, {}
    target_images, assignments, comparisons, score_base = [], [], [], []
    for sample, plan in zip(samples, plans, strict=True):
        if not plan["image"] and plan["text"] is None:
            continue
        row = fixed["rows"][sample["sample_id"]]
        original = len(text_rows)
        text_rows.append(sample)
        reference_image.append(row["query_index"])
        members.append(row["membership"])

        def score(condition, candidate, row=row):
            assignment = row["assignment"][candidate]
            image = int(row["targets"][candidate])
            key = image, tuple(assignment.tolist())
            target = target_keys.setdefault(key, len(target_keys))
            if target == len(assignments):
                assignments.append(assignment)
                target_images.append(image)
            pair = condition, target
            if pair not in score_keys:
                score_keys[pair] = len(score_keys)
                z = row["coarse"][candidate] if candidate < len(row["coarse"]) else 0.0
                score_base.append((float(z), float(row["coverage"][candidate])))
            return score_keys[pair]

        comparisons.extend(
            (score(original, positive), score(original, negative), 0)
            for positive, negative in plan["image"]
        )
        if plan["text"] is not None:
            candidate, negative = plan["text"]
            condition = len(text_rows)
            text_rows.append(negative)
            reference_image.append(row["query_index"])
            members.append(row["membership"])
            comparisons.append(
                (score(original, candidate), score(condition, candidate), 1)
            )

    if not comparisons:
        return None
    unique_refs = list(dict.fromkeys(reference_image))
    reference_map = {index: i for i, index in enumerate(unique_refs)}
    width = max(member.shape[1] for member in members)
    subjects = max(member.shape[0] for member in members)
    membership = torch.zeros(len(members), subjects, width)
    for i, member in enumerate(members):
        membership[i, : member.shape[0], : member.shape[1]] = member
    padded = torch.full((len(assignments), width), -1, dtype=torch.long)
    for i, assignment in enumerate(assignments):
        padded[i, : len(assignment)] = assignment
    return {
        "text": text_cache.batch(text_rows, selections=False),
        "reference": cache.load_evidence(torch.tensor(unique_refs)),
        "reference_rows": torch.tensor(
            [reference_map[index] for index in reference_image]
        ),
        "membership": membership,
        "target": cache.load_evidence(torch.tensor(target_images), slots=padded),
        "assignment": padded,
        "score_rows": torch.tensor(list(score_keys)),
        "score_base": torch.tensor(score_base),
        "pairs": torch.tensor(comparisons, dtype=torch.long),
    }
