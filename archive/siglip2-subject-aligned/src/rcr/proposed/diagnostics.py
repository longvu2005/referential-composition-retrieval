"""Post-retrieval diagnostics for grounding and identity coverage."""

import torch

from rcr.proposed.supervision import align_identities


def grounding_metrics(samples, predictions, data, cache, settings):
    """Match predicted crop roles to validation head IDs after inference."""
    labels = {}
    assigned = correct = required = found = 0
    for sample, roles in zip(samples, predictions, strict=True):
        image = sample["query_image_id"]
        if image not in labels:
            labels[image] = align_identities(
                cache.detections.load_geometry(cache.by_id[image]),
                data.gt_head_boxes_by_image.get(image, ()),
                settings=settings,
            )
        expected = {
            str(identity): subject["subject_id"]
            for subject in sample["subjects"]
            for identity in subject["identity_ids"]
        }
        identities = set()
        for role, identity in zip(roles, labels[image], strict=True):
            if role and identity is not None:
                assigned += 1
                if expected.get(identity) == role:
                    correct += 1
                    identities.add(identity)
        required += len(expected)
        found += len(identities)
    return {
        "grounding_assigned_known": assigned,
        "grounding_correct_known": correct,
        "grounding_required_identities": required,
        "grounding_found_identities": found,
        "grounding_subject_precision": correct / max(assigned, 1),
        "grounding_identity_recall": found / max(required, 1),
    }


def validation_diagnostics(samples, data, cache, output, cfg):
    """Summarize grounding and coverage after ranking without changing scores."""
    membership = output["membership"]
    confidence, slots = membership.max(1)
    predictions = []
    for index, sample in enumerate(samples):
        count = int(cache.mask[cache.by_id[sample["query_image_id"]]].sum())
        ids = [row["subject_id"] for row in sample["subjects"]]
        predictions.append(
            [
                ids[slot] if score > 0 else 0
                for slot, score in zip(
                    slots[index, :count].tolist(),
                    confidence[index, :count].tolist(),
                    strict=True,
                )
            ]
        )
    coverage = output["coverage"]
    return {
        **grounding_metrics(
            samples, predictions, data, cache, cfg.get("supervision", {})
        ),
        "candidate_coverage_mean": float(coverage.mean()),
        "candidates_with_coverage": int(torch.count_nonzero(coverage)),
    }
