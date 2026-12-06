"""Fit score calibration on TRAIN and select checkpoints on complete VAL outputs."""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.config import save_config
from rcr.common.data import (
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_samples,
)
from rcr.common.io import save_results, sha256_file, write_json, write_summary
from rcr.evaluation.evaluate import (
    candidate_cutoffs,
    evaluate_retrieval_output,
    selection_metrics,
)
from rcr.evaluation.runner import save_evaluation
from rcr.proposed.contracts import selected_retrieval_values
from rcr.proposed.replay import validate_artifact
from rcr.proposed.scores import bounded_context

SELECTION_METRICS = ("checkpoint_score", "full_map", "macro_full_map")


def fit_grounding_gate(scores, foreground, correct_owner, default):
    """Maximize balanced verified foreground/background ownership on TRAIN."""
    if not foreground.any() or foreground.all():
        return default
    values, order = scores.sort(descending=True, stable=True)
    foreground, correct_owner = foreground[order], correct_owner[order]
    balanced = 0.5 * (
        (foreground & correct_owner).cumsum(0) / foreground.sum()
        + 1
        - (~foreground).cumsum(0) / (~foreground).sum()
    )
    # A gate accepts strictly larger logits. Evaluate only after whole tie groups.
    last = torch.cat((values[:-1] > values[1:], torch.ones(1, dtype=torch.bool)))
    thresholds = torch.cat(
        (
            values[:1],
            torch.nextafter(values[last], torch.full_like(values[last], -torch.inf)),
        )
    )
    objectives = torch.cat((torch.tensor([0.5]), balanced[last]))
    best = thresholds[objectives == objectives.max()]
    return float(best[(best - default).abs().argmin()])


def _fit_weight(gaps, increments, grid, default):
    if not grid or not gaps.numel():
        return default
    candidates = [default, *(value for value in grid if value != default)]
    scores = [F.softplus(-(gaps + value * increments)).mean() for value in candidates]
    return float(candidates[int(torch.stack(scores).argmin())])


def fit_coverage_weight(fixed, identities, grid, default):
    """Fit the coverage coefficient on same-ID versus other TRAIN gallery images."""
    if not grid:
        return default
    gallery_ids = fixed["gallery_ids"]
    margins, deltas = [], []
    for sample_id, row in fixed["rows"].items():
        width = len(row["coarse"])
        relevant = set(identities[sample_id])
        positive, negative = [], []
        for i, local in enumerate(row["local_indices"][:width].tolist()):
            (positive if gallery_ids[local] in relevant else negative).append(i)
        if positive and negative:
            p, n = positive[:3], negative[:12]
            z, coverage = row["coarse"], row["coverage"]
            margins.append((z[p, None] - z[None, n]).flatten())
            deltas.append((coverage[p, None] - coverage[None, n]).flatten())
    if not margins:
        return default
    return _fit_weight(torch.cat(margins), torch.cat(deltas), grid, default)


def fit_context_calibration(scores, base, coverage, positive, negative, settings, grid):
    """Fit center/scale and residual weight using frozen scores on TRAIN pairs."""
    covered = scores[coverage > 0].float()
    if not covered.numel():
        return {
            key: settings[key]
            for key in ("context_center", "context_scale", "context_weight")
        }
    center = float(covered.mean())
    scale = float(covered.std(unbiased=False).clamp_min(0.05))
    residual = bounded_context(scores, coverage, 1.0, center, scale)
    weight = _fit_weight(
        base[positive] - base[negative],
        residual[positive] - residual[negative],
        grid,
        settings["context_weight"],
    )
    return {"context_center": center, "context_scale": scale, "context_weight": weight}


@dataclass
class CalibrationResult:
    output: dict
    metrics: dict
    rows: list[dict]
    best: dict
    metric: str


def calibrate_rankings(output, data, samples, cfg, *, metric="checkpoint_score"):
    """Evaluate an already calibrated validation ranking for checkpoint selection."""
    if cfg["split"] != "val" or metric not in SELECTION_METRICS:
        raise ValueError(
            "checkpoint selection requires VAL and a supported selection metric"
        )
    validate_artifact(output)
    if output["sample_ids"] != [
        sample["sample_id"] for sample in split_samples(data, "val")
    ]:
        raise ValueError("checkpoint selection requires the full validation split")
    metrics = evaluate_retrieval_output(
        data, samples, output, candidate_cutoffs(cfg), split="val"
    )
    row = {
        "split": "val",
        **selected_retrieval_values(output["score_config"]),
        **selection_metrics(metrics),
    }
    return CalibrationResult(output, metrics, [row], row, metric)


def write_calibration(root, selection, **details):
    write_summary(root, selection.rows)
    write_json(
        root / "selection.json",
        {**selection.best, "metric": selection.metric, **details},
    )


def save_selection(root, selection, cfg, **details):
    """Publish validation metrics and the immutable checkpoint/score contract."""
    output = selection.output
    provenance = output["provenance"]
    retrieval = selected_retrieval_values(output["score_config"])
    selected = {
        **cfg,
        "split": "val",
        "retrieval": {**cfg["retrieval"], **retrieval},
        "output": {"dir": str(root / "selected")},
        "selected_checkpoint_sha256": provenance["checkpoint_sha256"],
        "selected_validation_sha256": provenance["validation_sha256"],
        "selected_retrieval": retrieval,
        "selected_ownership_background_logit": output["score_config"][
            "ownership_background_logit"
        ],
    }
    metadata = {
        **provenance,
        "config": selected,
        "retrieval": selected["retrieval"],
        "selection": {
            "selection_split": "val",
            "selection_metric": selection.metric,
            **details,
        },
    }
    save_results(root / "selected/val", {**output, "provenance": metadata}, metadata)
    save_evaluation(selected, selection.metrics, metadata=metadata)
    write_calibration(
        root, selection, checkpoint_sha256=provenance["checkpoint_sha256"], **details
    )
    save_config(root / "selected.yaml", selected)
    return selected


def calibrate(settings):
    """Select among VAL artifacts whose score coefficients were fixed upstream."""
    if settings.keys() - {"rankings", "output_dir", "selection_metric"}:
        raise ValueError(
            "offline selection accepts rankings, output_dir and selection_metric"
        )
    paths = settings["rankings"]
    if not isinstance(paths, list) or not paths or len(set(paths)) != len(paths):
        raise ValueError("rankings must be distinct validation artifact paths")
    root = Path(settings["output_dir"])
    metric = settings.get("selection_metric", "checkpoint_score")
    winner, winner_cfg, rows = None, None, []
    for path in map(Path, paths):
        if path.resolve() == (root / "selected/val/rankings.pt").resolve():
            raise ValueError("use a separate output directory for selection")
        source = torch.load(path, map_location="cpu", weights_only=True)
        validate_artifact(source)
        provenance = source["provenance"]
        cfg = provenance["config"]
        data = load_rcr_data(cfg["data"]["final_dir"], cfg["data"]["image_root"])
        samples = split_samples(data, "val")
        fingerprint = split_fingerprint(data, "val")
        if (
            provenance["split"] != "val"
            or provenance["query_subset"]
            or fingerprint != provenance["validation_sha256"]
            or fingerprint != provenance["split_sha256"]
            or source["gallery_ids"] != split_image_ids(data, "val")
            or provenance["score_config"] != source["score_config"]
            or selected_retrieval_values(cfg["retrieval"])
            != selected_retrieval_values(source["score_config"])
            or sha256_file(cfg["checkpoint"]) != provenance["checkpoint_sha256"]
            or [
                source["gallery_ids"][i] for i in source["query_image_indices"].tolist()
            ]
            != [sample["query_image_id"] for sample in samples]
        ):
            raise ValueError(
                "validation artifact provenance differs from its checkpoint or data"
            )
        result = calibrate_rankings(source, data, samples, cfg, metric=metric)
        row = {
            **result.best,
            "checkpoint_sha256": provenance["checkpoint_sha256"],
            "source": str(path),
        }
        rows.append(row)
        if winner is None or row[metric] > winner.best[metric]:
            winner = CalibrationResult(result.output, result.metrics, rows, row, metric)
            winner_cfg = cfg
    save_selection(root, winner, winner_cfg)
    return rows
