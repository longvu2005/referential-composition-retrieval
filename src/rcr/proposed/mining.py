"""Replay candidate sampling on a fixed model and train gallery."""

import hashlib
from collections import Counter
from pathlib import Path

import torch

from rcr.common.data import (
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_samples,
)
from rcr.common.io import write_json
from rcr.common.runtime import derived_generator, resolve_device, seed_everything
from rcr.dataset.audit import negative_exclusions
from rcr.dataset.cases import CASE_TYPES
from rcr.proposed.cache.build import (
    cache_paths,
    check_cache_config,
    check_query_text_config,
)
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.contracts import checkpoint_context_trained, checkpoint_state_trained
from rcr.proposed.losses import loss_settings
from rcr.proposed.matching import matching_settings
from rcr.proposed.nn.model import DEFAULT_COARSE_BETA
from rcr.proposed.ranking import mine_hard_negatives, retrieval_settings
from rcr.proposed.retrieve import load_checkpoint_scorer
from rcr.proposed.sampling import (
    CandidateIndex,
    annotation_candidate_pools,
    candidate_draw_settings,
    sample_candidates,
    sampling_settings,
)
from rcr.proposed.scores import FINE_SCORE_MODE, MINING_CONTEXT_WEIGHT
from rcr.proposed.supervision import TrainSupervision


def compare_candidate_draws(rows, index, pools, size, generator, options):
    """One paired draw per query. Count eligible inversions anywhere in the row."""
    report = []
    for row in rows:
        sid = row["sample_id"]
        old_rng = torch.Generator().set_state(generator.get_state())
        counts = {}
        for name, rng, enabled in (
            ("raw_h", old_rng, False),
            ("paired", generator, True),
        ):
            drawn = sample_candidates(
                [row],
                size,
                rng,
                index=index,
                hard_pools=pools,
                **{**options, "relational_pair_mining": enabled},
            )
            counts[name] = len(drawn.relational_pairs)
        report.append({"sample_id": sid, "case_type": row["case_type"], **counts})
    return report


def _draw_summary(detail, total_queries):
    summary = {
        "total_queries": total_queries,
        "replaceable_queries": len(detail),
    }
    for name in ("raw_h", "paired"):
        summary[name + "_pairs"] = sum(r[name] for r in detail)
        summary[name + "_queries_with_pairs"] = sum(r[name] > 0 for r in detail)
    summary["queries_with_more_pairs"] = sum(r["paired"] > r["raw_h"] for r in detail)
    summary["queries_with_fewer_pairs"] = sum(r["paired"] < r["raw_h"] for r in detail)
    return summary


def replay_mining(cfg):
    """Compare both policies at one train-only mining refresh."""
    train = cfg["train"]
    sampling = sampling_settings(train.get("sampling", {}))
    # Fixed-checkpoint replay reads archived training configs without running losses.
    replay_loss = dict(cfg["loss"])
    replay_loss.pop("context_swap_weight", None)
    loss = loss_settings(replay_loss)
    if not (loss["context_weight"] and loss["context_verify_members"]):
        raise ValueError("mining replay requires verified context training")
    seed = train["seed"]
    seed_everything(seed, deterministic=cfg["runtime"].get("deterministic", True))
    device = resolve_device(cfg)
    cache_paths(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"], cfg["data"]["image_root"])
    rows = split_samples(data, "train")
    gallery = split_image_ids(data, "train")
    excluded = negative_exclusions(rows)
    identity, partial = annotation_candidate_pools(
        data, rows, gallery, include_partial=bool(sampling["partial_id_quota"])
    )
    index = CandidateIndex(rows, gallery, identity, excluded, partial_pools=partial)
    eligible = index.context_queries(train["candidates"], sampling)
    cache = GalleryCache(**gallery_cache_options(cfg))
    check_cache_config(cache, cfg)
    cache.validate_gallery(data.gallery_ids)
    check_query_text_config(cache, cfg)
    path = Path(cfg["checkpoint"])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    trained = checkpoint["config"]
    model_cfg = {
        **trained["model"],
        "fine_matching": matching_settings(trained["model"].get("fine_matching")),
    }
    default_beta = model_cfg.get("coarse_beta", DEFAULT_COARSE_BETA)
    retrieval = retrieval_settings(cfg["retrieval"], default_beta)
    if (
        trained["retrieval"].get("fine_score_mode") != FINE_SCORE_MODE
        or trained["retrieval"]["pooling"] != retrieval["pooling"]
    ):
        raise ValueError("replay requires the checkpoint's fine scorer and pooling")
    # A validation-selected config may carry calibrated coefficients. Replay
    # the training miner on its original score scale and coarse shortlist.
    training_retrieval = retrieval_settings(trained["retrieval"], default_beta)
    for key in ("coarse_beta", "coverage_weight", "fine_coarse_weight"):
        retrieval[key] = training_retrieval[key]
    if not checkpoint_state_trained(checkpoint):
        retrieval["coarse_beta"] = 0.0
    retrieval["context_weight"] = MINING_CONTEXT_WEIGHT
    tokenizer, text, model, _ = load_checkpoint_scorer(
        cfg, checkpoint, cache, model_cfg, retrieval, device
    )
    supervision = TrainSupervision(
        data, cache, cache_file=cfg.get("cache", {}).get("supervision_file")
    )
    size = train["candidates"]
    rejection = bool(
        loss["context_rejection_weight"] and int((size - 1) * sampling["hard_fraction"])
    )
    context_trained = checkpoint_context_trained(checkpoint)
    rejection_weight = (
        sampling["rejection_mining_context_weight"]
        if rejection and context_trained
        else 0.0
    )
    eligible_rows = [r for r in rows if r["sample_id"] in eligible]
    pools = {}
    if eligible_rows:
        supervision.prepare(eligible_rows, all_train=True)
        pools = mine_hard_negatives(
            eligible_rows,
            cache,
            tokenizer,
            text,
            model,
            device,
            gallery_ids=gallery,
            retrieval=retrieval,
            pool_size=sampling["pool_size"],
            excluded=excluded,
            query_batch_size=train.get("mining_batch_size", 1),
            identity_image_ids={k: set(v) for k, v in identity.items()},
            semantic_hard=True,
            semantic_context_queries=eligible,
            context_trained=context_trained,
            pair_supervision=supervision,
            recover_members=loss["context_recover_members"],
            identity_rejection=rejection,
            rejection_mining_context_weight=rejection_weight,
        )
    options = {
        **candidate_draw_settings(sampling, rejection_weight),
        "identity_rejection": rejection,
    }
    detail = compare_candidate_draws(
        eligible_rows,
        index,
        pools,
        size,
        derived_generator(seed, "sampling", 1),
        options,
    )
    case_counts = Counter(row["case_type"] for row in rows)
    summary = _draw_summary(detail, len(rows))
    summary["relational_queries"] = case_counts["RELATIONAL"]
    summary["by_case"] = {
        case: _draw_summary(
            [r for r in detail if r["case_type"] == case], case_counts[case]
        )
        for case in CASE_TYPES
    }
    output = Path(cfg["output"]["dir"]) / "mining_replay.json"
    write_json(
        output,
        {
            "checkpoint_sha256": digest,
            "checkpoint_epoch": checkpoint["epoch"],
            "context_trained": context_trained,
            "rejection_mining_context_weight": rejection_weight,
            "recover_members": loss["context_recover_members"],
            "train_sha256": split_fingerprint(data, "train"),
            "seed": seed,
            "candidates": size,
            "sampling": sampling,
            "retrieval": retrieval,
            "summary": summary,
            "queries": detail,
        },
    )
    print(f"{summary}\nSaved {output}", flush=True)
    return summary
