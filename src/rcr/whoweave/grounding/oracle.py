"""VAL-only oracle membership in existing detections; fixed models and statistics."""

import copy
from pathlib import Path

import numpy as np
import torch

from rcr.common.data import load_rcr_data, split_image_ids, split_inputs, split_samples
from rcr.whoweave import bank_schema
from rcr.whoweave.coarse.membership import ReferenceMembership
from rcr.whoweave.coarse.model import CoarseRetrievalModel
from rcr.whoweave.coarse.ranking import retrieve_rankings
from rcr.whoweave.evidence import load_evidence_artifact
from rcr.whoweave.evidence.candidate_bank import candidate_labels, pack_candidate_bank
from rcr.whoweave.features.encoders import PooledTextCache
from rcr.whoweave.features.store import GalleryCache, gallery_cache_options
from rcr.whoweave.grounding.train import annotated_supervision
from rcr.whoweave.rerank.evaluate import score_shortlist
from rcr.whoweave.rerank.metrics import per_query_gallery_metrics
from rcr.whoweave.rerank.probes import paired_probe_summary


def oracle_memberships(samples, cache, data, settings, *, split):
    if split != "val":
        raise PermissionError("oracle membership is a VAL diagnostic only")
    owners, full = [], []
    for sample in samples:
        gold, coverage = annotated_supervision(sample, cache, data, settings)
        owners.append(ReferenceMembership(gold.float(), "oracle-existing-detections"))
        full.append(coverage["all_identities_aligned"])
    return owners, np.asarray(full)


def extend_oracle_scene(ev, cfg, data, candidates):
    """Apply the frozen basis to missing public VAL patches, entirely in memory."""
    from rcr.whoweave.evidence.scene_tokens import native_scene_units

    cache = ev.scene_tokens
    missing = sorted(
        {int(i) for i in candidates.flatten() if cache.image_to_row[i] < 0}
    )
    if not missing:
        return
    common = load_evidence_artifact(
        Path(cfg["evidence"]["candidate_bank_dir"]) / "gallery-geometry.pt"
    )
    p = cfg["evidence"]["scene_tokens"]
    grid = cfg["rerank"]["model"]["apsi"]["grid_size"]
    f = p["native_grid_size"] // grid
    with native_scene_units(cfg, data, common, missing, ev.device) as units:
        projected = (torch.from_numpy(units.copy()).float() @ cache.basis.cpu()).half()
        projected = (
            projected.reshape(-1, grid, f, grid, f, projected.shape[-1])
            .float()
            .mean((2, 4))
            .reshape(len(missing), grid * grid, -1)
        )
    start = len(cache.coordinates)
    cache.coordinates = torch.cat((cache.coordinates, projected.to(cache.coordinates)))
    cache.image_to_row[missing] = torch.arange(
        start, start + len(missing), device=cache.image_to_row.device
    )


@torch.no_grad()
def oracle_membership_probe(cfg, ev, model, stats, *, split="val"):
    if split != "val":
        raise PermissionError("oracle membership is a VAL diagnostic only")
    data = load_rcr_data(
        cfg["data"]["final_dir"], cfg["data"]["image_root"], splits=("val",), cfg=cfg
    )
    cache = GalleryCache(**gallery_cache_options(cfg))
    run = ev.banks["val"][0]
    by_id = {s["sample_id"]: s for s in split_samples(data, "val")}
    public = {s["sample_id"]: s for s in split_inputs(data, "val")}
    samples = [by_id[s] for s in run["sample_ids"]]
    owners, enough = oracle_memberships(
        samples, cache, data, cfg["supervision"], split=split
    )
    checkpoint = torch.load(
        cfg["coarse"]["checkpoint"], map_location="cpu", weights_only=True
    )
    from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions

    coarse = CoarseRetrievalModel.from_checkpoint(
        checkpoint, ReferenceMembershipPredictions.from_config(cfg)
    )
    prompts = PooledTextCache(cfg["data"]["pooled_text_cache"])
    gallery = split_image_ids(data, "val")
    out = retrieve_rankings(
        [public[s] for s in run["sample_ids"]],
        cache,
        coarse,
        prompts,
        ev.device,
        gallery_ids=gallery,
        reference_sets=owners,
    )
    raw = pack_candidate_bank(
        out,
        [public[s] for s in run["sample_ids"]],
        cache,
        cfg["evidence"]["candidate_bank"]["reference_capacity"],
    )
    top = out["shortlist_indices"].cpu().long()
    initial = out["rankings"].cpu().long()
    indices = torch.tensor([cache.by_id[g] for g in gallery])
    raw.update(candidate_labels(data, samples, gallery, top, initial))

    raw.update(
        bank_schema=bank_schema(),
        sample_ids=run["sample_ids"],
        split="val",
        case_types=run["case_types"],
        album_components=run["album_components"],
        gallery_image_indices=indices,
        reference_image_indices=run["reference_image_indices"],
        tail_image_indices=indices[initial[:, top.shape[1] :]],
    )
    oracle_ev = copy.copy(ev)
    if hasattr(ev, "scene_tokens"):
        oracle_ev.scene_tokens = copy.deepcopy(ev.scene_tokens)
        extend_oracle_scene(oracle_ev, cfg, data, raw["candidate_image_indices"])
    oracle = oracle_ev._pack(raw, run["identity_vectors"])
    batch = cfg["rerank"]["evaluate"]["batch_size"]
    predicted_scores = score_shortlist(ev, model, stats, run, batch)
    fixed = dict(run)
    for key in ("reference_detection_rows", "reference_subject_indices"):
        fixed[key] = oracle[key]
    fixed_scores = score_shortlist(ev, model, stats, fixed, batch)
    fixed_ap = per_query_gallery_metrics(run, fixed_scores)["full_ap"]
    oracle_scores = score_shortlist(oracle_ev, model, stats, oracle, batch)
    predicted = per_query_gallery_metrics(run, predicted_scores)["full_ap"]
    changed = per_query_gallery_metrics(oracle, oracle_scores)["full_ap"]
    summary = paired_probe_summary(
        predicted - changed, run["case_types"], run["album_components"], enough
    )
    return {
        "split": "val",
        "namespace": "oracle",
        "direction": "predicted - oracle",
        "refit": False,
        "total_queries": len(enough),
        "full_id_coverage": float(enough.mean()),
        "same_full_id_population": summary,
        "checkpoint_selection_allowed": False,
    }, {
        "full_ap": predicted,
        "oracle_full_ap": changed,
        "fixed_shortlist_full_ap": fixed_ap,
        "sample_ids": np.asarray(run["sample_ids"]),
        "case_types": np.asarray(run["case_types"]),
        "album_components": np.asarray(run["album_components"]),
        "full_id_eligible": enough,
        "candidate_recall": (
            oracle["full_positive_mask"].sum(1) / oracle["num_full_positives"]
        )
        .cpu()
        .numpy(),
    }
