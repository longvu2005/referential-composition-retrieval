"""Fixed-checkpoint VAL diagnostics; labels are consumed only for reporting AP."""

import numpy as np
import torch

from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.statistics import album_bootstrap
from rcr.whoweave.rerank.evaluate import score_shortlist
from rcr.whoweave.rerank.evidence import public_evidence, scoring_run
from rcr.whoweave.rerank.metrics import per_query_gallery_metrics

# Evaluation-only input interventions; no factory toggle or fitted artifact.
COMPONENT_PROBES = (
    "identity-body-zero",
    "identity-head-zero",
    "base-identity-zero",
    "base-caption-zero",
    "base-coverage-zero",
    "base-matched-zero",
    "scene-coordinates-zero",
    "neutral-train-moments",
)


def component_probe_inputs(ev, run, stats, kind, weights):
    """Copy only replaced inputs. Frozen checkpoint/basis/statistics stay immutable.

    These are conditional sensitivity probes, not end-to-end removal ablations.
    Base knockouts keep the shortlist and residual input fixed; the scene probe
    measures use of projected scene evidence, not superiority of joint sources.
    """
    import copy

    if kind not in COMPONENT_PROBES:
        raise ValueError("unregistered main-component probe")
    if run.get("split", "val") != "val":
        raise PermissionError("component probes are VAL-only")
    modified, evidence, moments = dict(run), copy.copy(ev), dict(stats)
    if kind.startswith("identity-"):
        index = 0 if kind == "identity-body-zero" else 1
        vectors = list(run["identity_vectors"])
        vectors[index] = torch.zeros_like(vectors[index])
        modified["identity_vectors"] = tuple(vectors)
    elif kind.startswith("base-"):
        index = (
            "base-identity-zero",
            "base-caption-zero",
            "base-coverage-zero",
            "base-matched-zero",
        ).index(kind)
        modified["correspondence_base_scores"] = (
            run["correspondence_base_scores"]
            - weights[index] * run["image_features"][..., index]
        )
    elif kind == "scene-coordinates-zero":
        evidence.scene_tokens = copy.copy(ev.scene_tokens)
        evidence.scene_tokens.coordinates = torch.zeros_like(
            ev.scene_tokens.coordinates
        )
    else:
        moments = {
            key: (torch.zeros_like(mean), torch.ones_like(std))
            for key, (mean, std) in stats.items()
        }
    return evidence, modified, moments


def main_component_probes(ev, model, stats, run, batch_size, weights):
    """Report fixed-checkpoint AP effects, preserving every query and the tail."""
    original = per_query_gallery_metrics(
        run, score_shortlist(ev, model, stats, run, batch_size)
    )["full_ap"]
    reports, arrays = {}, {"full_ap": original}
    for kind in COMPONENT_PROBES:
        evidence, modified, moments = component_probe_inputs(
            ev, run, stats, kind, weights
        )
        scores = score_shortlist(evidence, model, moments, modified, batch_size)
        other = per_query_gallery_metrics(run, scores)["full_ap"]
        reports[kind] = paired_probe_summary(
            original - other, run["case_types"], run["album_components"]
        )
        arrays[kind] = other
    return {
        "direction": "main - perturbed",
        "claim": "conditional sensitivity only",
        "groups": reports,
    }, arrays


def pooling_population(run, views):
    refs, slots = run["reference_detection_rows"], run["reference_subject_indices"]
    sizes = torch.stack([((refs >= 0) & (slots == s)).sum(1) for s in range(2)], -1)
    counts = run.get("public_subject_counts", 1 + run["has_two_subjects"].long())
    two = counts == 2
    valid = run["condition_view_rows"] >= 0
    distinct = torch.zeros_like(valid)
    distinct[valid] = (
        views[run["condition_view_rows"][valid], 0]
        != views[run["condition_view_rows"][valid], 1]
    ).any(-1)
    return {
        "unequal_members": two & (sizes[:, 0] != sizes[:, 1]),
        "empty_subject": (
            (sizes == 0)
            & (torch.arange(2, device=counts.device)[None] < counts[:, None])
        ).any(1),
        "missing_view": ~valid,
        "swap_eligible": two & sizes.gt(0).all(1) & distinct & valid,
        "distinct_views": distinct,
    }


def paired_probe_summary(delta, cases, albums, mask=None, *, draws=8000, seed=94):
    """Main-minus-perturbed; retain album multiplicity; Macro needs all four types."""
    mask = np.ones(len(cases), bool) if mask is None else np.asarray(mask, bool)
    delta, cases, albums = (
        np.asarray(delta)[mask],
        np.asarray(cases)[mask],
        np.asarray(albums)[mask],
    )
    return album_bootstrap(delta, cases, albums, draws=draws, seed=seed)


def view_swap_probe(ev, model, stats, run, batch_size, token_diagnostics=None):
    """Sensitivity only; does not establish correct directed-role relevance."""
    original = per_query_gallery_metrics(
        run, score_shortlist(ev, model, stats, run, batch_size)
    )["full_ap"]
    perturbed = per_query_gallery_metrics(
        run, score_shortlist(ev, model, stats, run, batch_size, diagnostic="view-swap")
    )["full_ap"]
    population = {
        k: v.cpu().numpy()
        for k, v in pooling_population(run, ev.condition_views).items()
    }
    cases, albums = np.asarray(run["case_types"]), np.asarray(run["album_components"])
    delta = original - perturbed
    result = {
        "direction": "main - perturbed",
        "claim": "sensitivity only; no role correctness claim",
        "groups": {},
    }
    for case in CASE_TYPES:
        use = cases == case
        for label, mask in (
            ("all", use),
            ("eligible", use & population["swap_eligible"]),
        ):
            result["groups"][f"{case}/{label}"] = paired_probe_summary(
                delta, cases, albums, mask
            )
        diagnostics = token_diagnostics or {}
        selected = [
            diagnostics.get(sid, {})
            for sid, keep in zip(run["sample_ids"], use, strict=True)
            if keep
        ]
        result["groups"][f"{case}/coverage"] = {
            "n": int(use.sum()),
            "eligible": int((use & population["swap_eligible"]).sum()),
            "fallback": sum(x.get("reason") == "sentence-fallback" for x in selected),
            "truncated": sum(x.get("lost_content_tokens", 0) > 0 for x in selected),
            "missing_view": int((use & population["missing_view"]).sum()),
        }
    return result, {
        "full_ap": original,
        "perturbed_full_ap": perturbed,
        "delta_ap": delta,
        **population,
    }


@torch.no_grad()
def collision_proxy(ev, model, stats, run, batch_size):
    """Argmax of mean phi channel activation, averaged over members within a role.

    Eligible: both predicted roles nonempty, valid and distinct views, >=2 target
    detections. Ties choose the lowest packed detection position. Counts are over
    candidate images, not queries; this soft-reader proxy is not a matching claim.
    """
    population = pooling_population(run, ev.condition_views)
    records = []
    previous = model.diagnostic
    try:
        model.diagnostic = None
        for start in range(0, len(run["sample_ids"]), batch_size):
            pick = torch.arange(
                start, min(start + batch_size, len(run["sample_ids"])), device=ev.device
            )
            x, local, member, owner = model.features(
                public_evidence(ev), scoring_run(run), pick
            )
            e = model.person_encoder(
                (x - stats["pair_features"][0]) / stats["pair_features"][1]
            ).mean(-1)
            refs = run["reference_detection_rows"][pick]
            order = (refs < 0).float().argsort(dim=1, stable=True)[:, : member.shape[1]]
            slots = run["reference_subject_indices"][pick].gather(1, order)
            m = run["candidate_image_indices"].shape[1]
            for b, q in enumerate(pick.tolist()):
                if not population["swap_eligible"][q]:
                    continue
                for c in range(m):
                    values = e[local == b * m + c]
                    if len(values) < 2:
                        continue
                    chosen = [
                        int(values[:, member[b] & (slots[b] == s)].mean(1).argmax())
                        for s in range(2)
                    ]
                    records.append(
                        {
                            "sample_id": run["sample_ids"][q],
                            "candidate": int(run["candidate_image_indices"][q, c]),
                            "argmax": chosen,
                            "collision": chosen[0] == chosen[1],
                        }
                    )
    finally:
        model.diagnostic = previous
    return {
        "definition": collision_proxy.__doc__,
        "eligible_candidate_images": len(records),
        "collisions": sum(r["collision"] for r in records),
        "rate": sum(r["collision"] for r in records) / len(records)
        if records
        else None,
        "records": records,
    }


@torch.no_grad()
def gate_probe(ev, model, stats, run, batch_size):
    """Gate distribution only on valid same-query member/detection pairs with scene."""
    context = model.scene_interaction
    previous = getattr(context, "collect_pair_diagnostics", False)
    context.collect_pair_diagnostics = True
    values, valid, covered = [], 0, 0
    try:
        for start in range(0, len(run["sample_ids"]), batch_size):
            pick = torch.arange(
                start, min(start + batch_size, len(run["sample_ids"])), device=ev.device
            )
            model(public_evidence(ev), scoring_run(run), pick, stats)
            diagnostic = getattr(context, "last_gate_contributions", None)
            if diagnostic is not None:
                share, n, c = diagnostic
                values.append(share.cpu())
                valid += n
                covered += c
    finally:
        context.collect_pair_diagnostics = previous
    all_values = torch.cat(values).numpy() if values else np.empty(0)
    rows = run["candidate_detection_rows"].long()
    return {
        "valid_pairs": valid,
        "scene_pairs": covered,
        "scene_coverage": covered / valid if valid else None,
        "crop_share_quantiles": np.quantile(
            all_values, [0, 0.25, 0.5, 0.75, 1]
        ).tolist()
        if len(all_values)
        else None,
        "candidate_detection_rows": len(rows),
        "missing_head_rows": int((~ev.head_valid[rows]).sum()),
        "head_fallback": "body when head is unavailable",
    }


@torch.no_grad()
def reassignment_probe(ev, model, stats, run, batch_size, seed=11):
    original = per_query_gallery_metrics(
        run, score_shortlist(ev, model, stats, run, batch_size)
    )["full_ap"]
    perturbed = per_query_gallery_metrics(
        run, score_shortlist(ev, model, stats, run, batch_size, reassignment_seed=seed)
    )["full_ap"]
    counts = run["flat_detection_counts"].long()
    n = len(counts)
    # Structural movement and actual raw condition movement are reported separately.
    from rcr.whoweave.rerank.model import reassign_condition_rows

    mapping = reassign_condition_rows(
        run["candidate_segments"],
        run["within_candidate_position"],
        counts,
        seed,
        keys=run["candidate_keys"],
    )
    rows = run["candidate_detection_rows"].long()
    moved = rows[mapping]
    changed = (ev.body[rows] != ev.body[moved]).any(-1) | (
        ev.head[rows] != ev.head[moved]
    ).any(-1)
    if hasattr(ev, "scene_tokens"):
        changed |= (
            ev.scene_tokens.position_buckets[rows]
            != ev.scene_tokens.position_buckets[moved]
        ).any(-1)
    segments = run["candidate_segments"].long()
    changed_images = (
        torch.zeros(n, dtype=torch.long, device=ev.device).index_add_(
            0, segments, changed.long()
        )
        > 0
    )
    delta = original - perturbed
    summary = paired_probe_summary(delta, run["case_types"], run["album_components"])
    return {
        "direction": "main - perturbed",
        "seed": seed,
        "candidate_images": n,
        "deranged_images": int((counts > 1).sum()),
        "structural_changed_fraction": float((counts > 1).float().mean()),
        "evidence_changed_images": int(changed_images.sum()),
        "evidence_changed_fraction": float(changed_images.float().mean()),
        "paired": summary,
    }, {"full_ap": original, "perturbed_full_ap": perturbed, "delta_ap": delta}
