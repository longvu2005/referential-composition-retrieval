"""Select coarse checkpoints on VAL rankings and write recoverable evaluation
artifacts."""

from copy import deepcopy
from time import perf_counter

from rcr.common.config import load_config, save_config
from rcr.common.data import split_fingerprint, split_image_ids
from rcr.common.io import save_results, sha256_file, write_json
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import (
    evaluate_retrieval_output,
    selection_metrics,
)
from rcr.evaluation.provenance import retrieval_metadata
from rcr.evaluation.runner import save_evaluation
from rcr.proposed.coarse.contracts import RECIPE_KEYS
from rcr.proposed.coarse.model import RCRModel
from rcr.proposed.coarse.ranking import retrieve_rankings


def _write_selection(cfg, output, checkpoint_path, data, recipe):
    selected = deepcopy(cfg)
    selected["output"]["dir"] = str(output / "selected")
    selected["checkpoint"] = str(checkpoint_path)
    selected["selected_checkpoint_sha256"] = sha256_file(checkpoint_path)
    selected["selected_validation_sha256"] = split_fingerprint(data, "val")
    selected["selected_retrieval"] = {key: recipe[key] for key in RECIPE_KEYS}
    save_config(output / "selected.yaml", selected)
    return selected


def validate_candidate(
    run,
    checkpoint,
    data,
    cache,
    prompts,
    text_cache,
    samples,
    *,
    epoch,
    restore=False,
):
    cfg, device, output = run.cfg, run.device, run.output
    started = perf_counter()
    model = RCRModel.from_checkpoint(checkpoint, device)
    rankings = retrieve_rankings(
        samples,
        cache,
        model,
        prompts,
        text_cache,
        device,
        gallery_ids=split_image_ids(data, "val"),
        description="VAL",
        settings=cfg["retrieval"],
    )
    elapsed = perf_counter() - started
    top_m = checkpoint["recipe"]["top_m"]
    cutoffs = sorted({500, top_m})
    metrics = evaluate_retrieval_output(data, samples, rankings, cutoffs, split="val")
    score = selection_metrics(metrics)
    print(
        f"epoch {epoch}: calibrated val Full-mAP={score['full_map']:.4f}, "
        f"macro={score['macro_full_map']:.4f}, score={score['checkpoint_score']:.4f}",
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

    best = run.progress["best"]
    if restore or best is None or score["checkpoint_score"] > best["checkpoint_score"]:
        path = output / "best.pt"
        save_torch(checkpoint, path)
        digest = sha256_file(path)
        selected_cfg = {
            **cfg,
            "checkpoint": str(path),
            "output": {"dir": str(output / "selected")},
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
                "token_text": text_cache.signature,
                "native_text": prompts.signature,
            },
        )
        metadata["selection"] = {"epoch": epoch, **score}
        rankings["provenance"] = metadata
        save_results(output / "selected" / "val", rankings, metadata)
        save_evaluation(selected_cfg, metrics, metadata=metadata)
        _write_selection(cfg, output, path, data, checkpoint["recipe"])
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
        "id_map": metrics["overall"]["id_map"],
        "full_r1": metrics["overall"]["full_r1"],
        "candidate_recall": metrics["overall"][f"candidate_recall_{top_m}"],
        **{
            f"full_map_{case.lower()}": values["full_map"]
            for case, values in metrics["by_case"].items()
        },
    }


def ensure_selection(run, data, cache, prompts, text_cache, samples):
    """Verify the selected checkpoint and recover any missing VAL artifacts."""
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
    if (
        selection.is_file()
        and load_config(selection).get("selected_checkpoint_sha256") != best["sha256"]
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
            text_cache,
            samples,
            epoch=best["epoch"],
            restore=True,
        )
        return True
    return False
