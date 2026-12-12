"""Authorization record for the locked WhoWeave TEST workflow."""

import os
from copy import deepcopy
from pathlib import Path


def pipeline_seeds(cfg: dict) -> list[int]:
    seeds = cfg["pipeline"]["seeds"]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
    ):
        raise ValueError("pipeline.seeds must be distinct nonnegative 32-bit integers")
    return list(seeds)


def pipeline_seed(cfg: dict) -> int:
    seed = cfg["pipeline"]["seed"]
    if type(seed) is not int or seed not in pipeline_seeds(cfg):
        raise ValueError("select one pipeline seed using --seed")
    return seed


def active_seeds(cfg: dict) -> list[int]:
    """A learned stage consumes exactly one upstream pipeline."""
    return [pipeline_seed(cfg)]


def seed_config(cfg: dict, seed: int) -> dict:
    """Resolve all learned paths together; frozen source caches remain shared."""
    cfg = deepcopy(cfg)
    if seed not in pipeline_seeds(cfg):
        raise ValueError("seed must belong to pipeline.seeds")
    cfg["pipeline"]["seed"] = seed
    root = Path(cfg["pipeline"]["output_root"]) / f"seed-{seed}"
    cfg["grounding"]["predictions_path"] = str(
        root / "grounding/reference-memberships.pt"
    )
    cfg["coarse"].update(
        output_dir=str(root / "coarse"), checkpoint=str(root / "coarse/best.pt")
    )
    ev = root / "evidence"
    cfg["evidence"]["candidate_bank_dir"] = str(ev / "candidate-banks")
    cfg["evidence"]["crop_vectors_path"] = str(
        Path(cfg["data"]["crop_cache"]) / "index.pt"
    )
    for key, name in (
        ("condition_views_path", "condition-views.pt"),
        ("condition_view_index_path", "condition-view-index.json"),
        ("scene_tokens_path", "scene-tokens.pt"),
        ("detection_patch_boxes_path", "detection-patch-boxes.pt"),
    ):
        cfg["evidence"][key] = str(ev / name)
    cfg["evidence"]["coarse_checkpoint_template"] = str(root / "coarse/best.pt")
    name = cfg["ablation"] or "main"
    cfg["rerank"]["output_dir"] = str(root / "rerank" / name)
    return cfg


def validation_epochs(settings: dict) -> list[int]:
    epochs, points = settings["epochs"], settings["validation_epochs"]
    if (
        type(epochs) is not int
        or epochs < 1
        or not points
        or points != sorted(set(points))
        or points[-1] != epochs
        or any(type(e) is not int or not 1 <= e <= epochs for e in points)
    ):
        raise ValueError("validation_epochs must be ordered, unique and end at epochs")
    return points


def selection_key(stage: str, metrics: dict, epoch: int) -> tuple:
    """Unrounded metrics; lexicographic maximization always prefers earlier ties."""
    import math

    if stage == "grounding":
        values = (metrics["membership_macro_f1"],)
    elif stage == "coarse":
        values = (metrics["candidate_recall_500"], metrics["full_map"])
    elif stage == "rerank":
        values = ((metrics["full_map"] + metrics["macro_full_map"]) / 2,)
    else:
        raise ValueError(f"unknown selection stage: {stage}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("checkpoint selection metrics must be finite")
    return (*values, -epoch)


def pipeline_lock(cfg, *, write=False):
    """Bind all selected models and selection tables before any TEST prediction."""
    import json

    from rcr.common.io import sha256_file, write_json
    from rcr.common.provenance import config_digest, source_digest
    from rcr.whoweave.rerank.results import comparison_config

    seed = pipeline_seed(cfg)
    root = Path(cfg["grounding"]["predictions_path"]).parent
    coarse = Path(
        cfg["evidence"]["coarse_checkpoint_template"].format(seed=seed)
    ).parent
    rerank = Path(cfg["rerank"]["output_dir"])
    paths = [
        root / "reference-memberships.pt",
        root / "reference-grounder.pt",
        root / "selection.json",
        root / "folds.json",
        coarse / "best.pt",
        coarse / "selected.yaml",
        coarse / "selection.json",
        rerank / f"seed-{seed}.pt",
        rerank / "selection.json",
    ]
    from rcr.whoweave.fitted import load_phase, phase_path, verify_evidence_phases

    verify_evidence_phases(cfg)
    load_phase(cfg, "normalization")
    for phase in (
        "grounding",
        "identity",
        "calibration",
        "pretrained",
        "ownership",
        "scene-basis",
        "normalization",
    ):
        fitted = phase_path(cfg, phase)
        paths.extend((fitted, fitted.with_suffix(".json")))
    record = {
        "seed": seed,
        "source_digest": source_digest(),
        "config_digest": config_digest(comparison_config(cfg)),
        "artifacts": {str(path): sha256_file(path) for path in paths},
    }
    path = root.parent / "pipeline-lock.json"
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("locked pipeline configuration or artifacts changed")
    elif write:
        write_json(path, record)
    else:
        raise ValueError("TEST requires a completed locked pipeline")
    return record


def require_locked_upstream(cfg):
    """A trained ablation must use the already locked main pipeline and budget."""
    import json

    root = Path(cfg["grounding"]["predictions_path"]).parent.parent
    path = root / "pipeline-lock.json"
    if not path.exists():
        raise ValueError("ablation requires the completed locked main pipeline")
    record = json.loads(path.read_text())
    selected = [
        Path(p)
        for p in record["artifacts"]
        if Path(p).name == f"seed-{pipeline_seed(cfg)}.pt"
    ]
    if len(selected) != 1:
        raise ValueError("main pipeline lock has no unique selected reranker")
    main = deepcopy(cfg)
    main["ablation"] = None
    main["rerank"]["output_dir"] = str(selected[0].parent)
    pipeline_lock(main)


def test_gate_record() -> dict:
    """Require the driver authorization and return its auditable gate record."""
    stage = os.environ.get("WHOWEAVE_TEST_GATE")
    if os.environ.get("ALLOW_TEST") != "1" or stage not in ("test", "ablation"):
        raise PermissionError(
            "TEST is reserved for the final locked evaluation; run "
            "ALLOW_TEST=1 bash scripts/whoweave.bash test "
            "(or ablation <name>) after locking the scoring"
        )
    return {"allow_test": True, "driver": "scripts/whoweave.bash", "stage": stage}
