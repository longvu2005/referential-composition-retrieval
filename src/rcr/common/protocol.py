"""Authorization record for the locked WhoWeave TEST workflow."""

import os
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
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
        ("condition_sentences_path", "condition-sentences.pt"),
        ("condition_sentence_index_path", "condition-sentence-index.json"),
        ("scene_tokens_path", "scene-tokens.pt"),
        ("detection_patch_boxes_path", "detection-patch-boxes.pt"),
    ):
        cfg["evidence"][key] = str(ev / name)
    cfg["evidence"]["coarse_checkpoint_template"] = str(root / "coarse/best.pt")
    cfg["evidence"]["image_vectors_path"] = str(
        Path(cfg["data"]["image_feature_cache"]) / "index.pt"
    )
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
    require_training()
    return _selection_key(stage, metrics, epoch)


def _selection_key(stage, metrics, epoch):
    """Pure integrity comparison; verification cannot publish/reselect a model."""
    import math

    if stage == "grounding":
        values = (metrics["aligned_subject_mean_f1"],)
    elif stage == "coarse":
        values = (metrics["candidate_recall"],)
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

    if write:
        require_training(cfg)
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
    from rcr.whoweave.evidence.fitted import (
        load_phase,
        phase_path,
        verify_evidence_phases,
    )

    verify_evidence_phases(cfg)
    load_phase(cfg, "normalization")
    load_phase(cfg, "position-reader")
    load_phase(cfg, "role-term")
    for phase in (
        "grounding",
        "identity",
        "pretrained",
        "scene-basis",
        "role-reader",
        "position-reader",
        "role-term",
        "normalization",
    ):
        fitted = phase_path(cfg, phase)
        sidecar = fitted.with_suffix(".json")
        paths.extend((fitted, sidecar))
        # Phase records were recursively verified above. Freeze their consumed
        # files too, including the TRAIN bank. The signed digest of TRAIN
        # sentences allows appends while binding all fitted rows. The opaque
        # TEST verifier catches edits before opening any public/label input.
        paths.extend(Path(name) for name in json.loads(sidecar.read_text())["inputs"])
    if cfg["ablation"] in ("refit-views", "without-cross-fitting"):
        refit = phase_path(cfg, "role-reader-refit")
        load_phase(cfg, "role-reader-refit")
        paths.extend((refit, refit.with_suffix(".json")))
        paths.extend(
            Path(name)
            for name in json.loads(refit.with_suffix(".json").read_text())["inputs"]
        )
    from rcr.common.official import verify_training_completion

    completion, completion_paths = verify_training_completion(cfg)
    paths.extend(completion_paths)
    # Freeze the full input closure once. TEST writes separate public evidence,
    # so no consumed TRAIN/VAL file needs to change after this point.
    from rcr.whoweave.ablation import reranker_evidence_class

    bank = Path(cfg["evidence"]["candidate_bank_dir"])
    paths.extend(
        bank / f"candidate-bank-seed-{seed}-{split}.pt" for split in ("train", "val")
    )
    paths.extend(bank / name for name in ("gallery-geometry.pt",))
    paths.extend(
        Path(cfg["evidence"][key])
        for key in (
            "crop_vectors_path",
            "condition_sentences_path",
            "condition_sentence_index_path",
        )
    )
    paths.extend(
        Path(v) for v in reranker_evidence_class(cfg).context_files(cfg).values()
    )
    for key in (
        "detection_cache",
        "crop_cache",
        "image_feature_cache",
        "pooled_text_cache",
    ):
        cache_root = Path(cfg["data"][key])
        if (cache_root / "index.pt").is_file():
            paths.append(cache_root / "index.pt")
            if key == "image_feature_cache":
                paths.extend(
                    p
                    for p in sorted((cache_root / "features").glob("*.pt"))
                    if not p.name.startswith("._")
                )
    paths = list(dict.fromkeys(paths))
    record = {
        "completion": completion,
        "protocol": "whoweave-pipeline-3",
        "variant": cfg["ablation"] or "main",
        "fit_split": "train",
        "selection_split": "val",
        "seed": seed,
        "source_digest": source_digest(),
        "config_digest": config_digest(comparison_config(cfg)),
        "artifacts": {str(path): sha256_file(path) for path in paths},
    }
    path = (
        root.parent / "pipeline-lock.json"
        if cfg["ablation"] is None
        else rerank / "pipeline-lock.json"
    )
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
    if not record.get("completion"):
        raise ValueError("ablation requires a complete main reference lock")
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
    if os.environ.get("ALLOW_TEST") != "1" or stage != "test":
        raise PermissionError(
            "TEST is reserved for the final locked evaluation; run "
            "ALLOW_TEST=1 bash scripts/whoweave.bash test "
            "after verifying the required seed or complete matrix lock"
        )
    return {"allow_test": True, "driver": "scripts/whoweave.bash", "stage": stage}


def require_training(cfg=None):
    """No fit, normalization publication or checkpoint selection in TEST mode.

    ALLOW_TEST is never training authorization. Direct Python entry points use
    this guard before any IO, including when the bash driver is bypassed.
    """
    if os.environ.get("WHOWEAVE_TEST_GATE") is not None:
        raise PermissionError(
            "TEST permits locked inference/evaluation only; fitting is forbidden"
        )
    if cfg is not None and (
        cfg.get("split") == "test"
        or "test" in cfg.get("cache", {}).get("splits", [])
        or "test" in cfg.get("evidence", {}).get("splits", [])
        or "test" in cfg.get("grounding", {}).get("predict_splits", [])
        or cfg.get("evidence", {}).get("allow_test", False)
        or cfg.get("rerank", {}).get("evaluate", {}).get("allow_test", False)
        or cfg.get("rerank", {}).get("evaluate", {}).get("split") == "test"
    ):
        raise PermissionError(
            "training/fit/select paths refuse TEST requests regardless of environment"
        )


def require_test_access(cfg, *, labels=False):
    """Verify the seed or complete matrix manifest before any TEST input/label IO."""
    test_gate_record()
    from rcr.common.official import verify_official_manifest

    cfg = getattr(cfg, "locked_config", cfg)
    import json

    from rcr.common.official import locked_runtime_config, manifest_path
    from rcr.common.provenance import config_digest
    from rcr.whoweave.rerank.results import comparison_config

    scope = _TEST_VERIFICATIONS.get()
    key = (
        str(manifest_path(cfg)),
        config_digest(comparison_config(cfg)),
        json.dumps(locked_runtime_config(cfg), sort_keys=True),
    )
    if labels or scope is None or key not in scope:
        from rcr.common.campaign import main_manifest_path, verify_seed

        if (
            cfg["pipeline"]["seed"] is not None
            and cfg["ablation"] is None
            and main_manifest_path(cfg).exists()
        ):
            record = verify_seed(cfg)
        else:
            record = verify_official_manifest(cfg)
        if scope is not None:
            scope[key] = record
        return record
    return scope[key]


_TEST_VERIFICATIONS = ContextVar("whoweave_test_verifications", default=None)


def test_access_scope(function):
    """One verification per public operation, with fresh checks at label access.

    Recursive seed evaluation and evidence readers share the same transaction;
    no attestation survives a direct CLI/Python call or a label boundary.
    """

    @wraps(function)
    def scoped(*args, **kwargs):
        if _TEST_VERIFICATIONS.get() is not None:
            return function(*args, **kwargs)
        token = _TEST_VERIFICATIONS.set({})
        try:
            return function(*args, **kwargs)
        finally:
            _TEST_VERIFICATIONS.reset(token)

    return scoped
