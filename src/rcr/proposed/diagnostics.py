"""Measure validation grounding and the effect of context on fixed shortlists."""

from collections import Counter, defaultdict

from rcr.dataset.audit import negative_exclusions
from rcr.evaluation.evaluate import TopMSelectionEvaluator, selection_metrics
from rcr.proposed.replay import replay_rankings
from rcr.proposed.sampling import reciprocal_condition_options, reviewed_candidate_pools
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


def reciprocal_metrics(samples, output, baseline, reviewed):
    """Score both directions of original query pairs with four covered candidates."""
    gallery = {image: i for i, image in enumerate(output["gallery_ids"])}
    queries = {key: i for i, key in enumerate(output["sample_ids"])}
    options = list(
        reciprocal_condition_options(samples, negative_exclusions(samples), reviewed)
    )
    needed = {queries[q] for ids, _, _ in options for q in ids}
    positions = {
        row: {
            idx: pos
            for pos, (idx, coverage) in enumerate(
                zip(
                    output["coarse_topm"][row].tolist(),
                    output["coverage"][row].tolist(),
                    strict=True,
                )
            )
            if coverage > 0
        }
        for row in needed
    }
    scores = {
        "context": output["context"],
        "ranking": output["fused_topm_scores"],
        "base": baseline["fused_topm_scores"],
    }
    cases = defaultdict(Counter)
    for (aid, bid), (apos, bpos), case in options:
        a, b = queries[aid], queries[bid]
        left, right = positions[a], positions[b]
        shared = left.keys() & right.keys()
        available = []
        for images in (apos, bpos):
            indices = [gallery.get(image) for image in images]
            available.append([i for i in indices if i in shared])
        if not all(available):
            continue
        # Choose by coarse positions, independently of the model being evaluated.
        x, y = (min(ids, key=lambda i: (left[i] + right[i], i)) for ids in available)
        cases[case]["pairs"] += 1
        for name, value in scores.items():
            aa, ab = value[a, left[x]].item(), value[a, left[y]].item()
            ba, bb = value[b, right[x]].item(), value[b, right[y]].item()
            cases[case][f"{name}_both_images"] += int(aa > ab and bb > ba)
            if name == "context":
                cases[case]["context_both_conditions"] += int(aa > ba and bb > ab)
    return {case: dict(counts) for case, counts in cases.items()}


def validation_diagnostics(samples, data, cache, output, cfg):
    with_context = output["score_config"]["context_weight"] > 0
    baseline = replay_rankings(output, context_weight=0.0) if with_context else output
    evaluator = TopMSelectionEvaluator(samples, output)
    order = baseline["fused_topm_scores"].argsort(dim=1, descending=True, stable=True)
    base_metrics = evaluator.evaluate(order)
    result = {
        **{f"base_{key}": v for key, v in selection_metrics(base_metrics).items()},
        **{
            f"base_full_map_{case.lower()}": group["full_map"]
            for case, group in base_metrics["by_case"].items()
        },
    }
    if getattr(cache, "detections", None) is not None and "grounded_subjects" in output:
        result.update(
            grounding_metrics(
                samples,
                output["grounded_subjects"],
                data,
                cache,
                cfg.get("supervision", {}),
            )
        )
    if with_context:
        top1 = {
            name: [
                output["gallery_ids"][i] in sample["positive_image_ids"]
                for i, sample in zip(
                    candidate["rankings"][:, 0].tolist(), samples, strict=True
                )
            ]
            for name, candidate in (("base", baseline), ("context", output))
        }
        result["context_top1_fixed"] = sum(
            not before and after for before, after in zip(*top1.values(), strict=True)
        )
        result["context_top1_broken"] = sum(
            before and not after for before, after in zip(*top1.values(), strict=True)
        )
        path = cfg["data"].get("positive_catalog")
        reviewed = reviewed_candidate_pools(path, samples) if path else None
        for case, counts in reciprocal_metrics(
            samples, output, baseline, reviewed
        ).items():
            result.update(
                {f"reciprocal_{case.lower()}_{key}": v for key, v in counts.items()}
            )
    return result
