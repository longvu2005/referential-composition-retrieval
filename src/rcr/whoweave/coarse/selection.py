"""Select coarse checkpoints on VAL rankings and write recoverable evaluation
artifacts."""

from __future__ import annotations

from copy import deepcopy
from time import perf_counter
from typing import TYPE_CHECKING

from rcr.common.config import load_config, save_config
from rcr.common.data import split_fingerprint, split_image_ids
from rcr.common.io import save_coarse_rankings, sha256_file, write_json
from rcr.common.protocol import selection_key
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import (
    evaluate_retrieval_output,
    selection_metrics,
)
from rcr.evaluation.provenance import retrieval_metadata
from rcr.evaluation.runner import save_evaluation
from rcr.whoweave import PUBLIC_TEXT_POLICY
from rcr.whoweave.coarse.contracts import SCORING_KEYS
from rcr.whoweave.coarse.model import CoarseRetrievalModel
from rcr.whoweave.coarse.ranking import retrieve_rankings

if TYPE_CHECKING:
    from rcr.common.data import RCRData
    from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
    from rcr.whoweave.coarse.training_run import TrainingRun
    from rcr.whoweave.features.encoders import PooledTextCache
    from rcr.whoweave.features.store import GalleryCache


def _write_selection(cfg, output, checkpoint_path, data, scoring):
    from rcr.common.protocol import require_training

    require_training(cfg)
    selected = deepcopy(cfg)
    selected["coarse"]["output_dir"] = str(output / "selected")
    selected["coarse"]["checkpoint"] = str(checkpoint_path)
    selected["selected_checkpoint_sha256"] = sha256_file(checkpoint_path)
    selected["selected_validation_sha256"] = split_fingerprint(data, "val")
    selected["selected_text_policy"] = PUBLIC_TEXT_POLICY
    selected["selected_retrieval"] = {key: scoring[key] for key in SCORING_KEYS}
    save_config(output / "selected.yaml", selected)
    return selected


def validate_candidate(
    run: TrainingRun,
    checkpoint: dict,
    data: RCRData,
    cache: GalleryCache,
    prompts: PooledTextCache,
    memberships: ReferenceMembershipPredictions,
    samples: list[dict],
    *,
    epoch: int,
    restore: bool = False,
) -> dict:
    """Evaluate one S_init checkpoint on VAL and persist its selection record."""
    from rcr.common.protocol import require_training

    require_training(run.cfg)
    cfg, device, output = run.cfg, run.device, run.output
    started = perf_counter()
    model = CoarseRetrievalModel.from_checkpoint(checkpoint, memberships)
    rankings = retrieve_rankings(
        samples,
        cache,
        model,
        prompts,
        device,
        gallery_ids=split_image_ids(data, "val"),
    )
    elapsed = perf_counter() - started
    shortlist_size = checkpoint["scoring"]["shortlist_size"]
    cutoffs = (shortlist_size,)
    metrics = evaluate_retrieval_output(data, samples, rankings, cutoffs, split="val")
    score = {
        "full_map": metrics["overall"]["full_map"],
        "macro_full_map": selection_metrics(metrics)["macro_full_map"],
        "shortlist_size": shortlist_size,
        "candidate_recall": metrics["overall"][f"candidate_recall_{shortlist_size}"],
    }
    print(
        f"epoch {epoch}: S_init val Full-mAP={score['full_map']:.4f}, "
        f"macro={score['macro_full_map']:.4f}, "
        f"CandidateRecall@{shortlist_size}={score['candidate_recall']:.4f}",
        flush=True,
    )
    epoch_dir = output / "evaluation" / f"epoch_{epoch:03d}"
    write_json(
        epoch_dir / "metrics.json",
        {
            **metrics,
            "selection": score,
            "checkpoint_fingerprint": checkpoint["fingerprint"],
        },
    )

    table = run.progress.setdefault("selection_table", [])
    if not restore and not any(row["epoch"] == epoch for row in table):
        table.append(
            {
                "epoch": epoch,
                **score,
                "checkpoint_fingerprint": checkpoint["fingerprint"],
                "checkpoint_sha256": sha256_file(output / f"epoch-{epoch}.pt"),
            }
        )
    write_json(output / "selection.json", table)
    best = run.progress["best"]
    if (
        restore
        or best is None
        or selection_key("coarse", score, epoch)
        > selection_key("coarse", best, best["epoch"])
    ):
        path = output / "best.pt"
        save_torch(checkpoint, path)
        digest = sha256_file(path)
        selected_cfg = {
            **cfg,
            "coarse": {
                **cfg["coarse"],
                "checkpoint": str(path),
                "output_dir": str(output / "selected"),
            },
        }
        metadata = retrieval_metadata(
            data,
            selected_cfg,
            rankings,
            checkpoint,
            checkpoint_sha256=digest,
            device=device,
            elapsed_seconds=elapsed,
            caches={
                **cache.signature(),
                "membership_sha256": memberships.sha256,
                "native_text": prompts.signature,
            },
        )
        metadata["selection"] = {"epoch": epoch, **score}
        rankings["provenance"] = metadata
        save_coarse_rankings(output / "selected" / "val", rankings, metadata)
        save_evaluation(selected_cfg, metrics, metadata=metadata)
        _write_selection(cfg, output, path, data, checkpoint["scoring"])
        write_json(
            output / "validation.json",
            {
                "checkpoint_sha256": digest,
                "epoch": epoch,
                "overall": metrics["overall"],
                **score,
            },
        )
        best = {"epoch": epoch, "checkpoint": checkpoint, "sha256": digest, **score}
        run.progress["best"] = best
        run.track_best(best)
    return {
        **score,
        **metrics["overall"],
        "by_case": metrics["by_case"],
        "id_map": metrics["overall"]["id_map"],
        "full_r1": metrics["overall"]["full_r1"],
        **{
            f"full_map_{case.lower()}": values["full_map"]
            for case, values in metrics["by_case"].items()
        },
    }


def ensure_selection(
    run: TrainingRun,
    data: RCRData,
    cache: GalleryCache,
    prompts: PooledTextCache,
    memberships: ReferenceMembershipPredictions,
    samples: list[dict],
) -> bool:
    """Verify the selected checkpoint and recover any missing VAL artifacts."""
    from rcr.common.protocol import require_training

    require_training(run.cfg)
    best = run.progress["best"]
    if best is None:
        if samples:
            raise ValueError("completed training is missing a VAL checkpoint selection")
        return False
    output = run.output
    path = output / "best.pt"
    selection = output / "selected.yaml"
    if path.is_file() and sha256_file(path) != best["sha256"]:
        raise ValueError("best.pt differs from the completed training run")
    if selection.is_file():
        selected = load_config(selection)
        if (
            selected.get("selected_checkpoint_sha256") != best["sha256"]
            or selected.get("selected_text_policy") != PUBLIC_TEXT_POLICY
        ):
            raise ValueError("selected.yaml differs from the completed training run")
    results = output / "selected" / "val"
    if not all(
        member.is_file()
        for member in (
            path,
            selection,
            output / "validation.json",
            *(results / name for name in ("rankings.pt", "run.json", "metrics.json")),
        )
    ):
        validate_candidate(
            run,
            best["checkpoint"],
            data,
            cache,
            prompts,
            memberships,
            samples,
            epoch=best["epoch"],
            restore=True,
        )
        return True
    return False
