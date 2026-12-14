"""Seed-local main locks within one immutable three-seed campaign."""

import json
from pathlib import Path

from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import pipeline_seed, pipeline_seeds, require_training
from rcr.common.provenance import config_digest, source_digest


def campaign_path(cfg):
    return Path(cfg["pipeline"]["output_root"]) / "campaign.json"


def main_manifest_path(cfg):
    return (
        Path(cfg["pipeline"]["output_root"])
        / f"main-manifest-seed-{pipeline_seed(cfg)}.json"
    )


def campaign_record(cfg):
    from rcr.common.official import locked_runtime
    from rcr.whoweave.rerank.results import comparison_config

    if pipeline_seeds(cfg) != [0, 7, 21] or cfg["ablation"] is not None:
        raise ValueError("main campaign requires seeds [0, 7, 21] and no ablation")
    return {
        "format": "whoweave-main-campaign-1",
        "source_digest": source_digest(),
        "config_digest": config_digest(comparison_config(cfg)),
        "runtime": locked_runtime(cfg),
        "seeds": pipeline_seeds(cfg),
        "environment_lock_sha256": sha256_file(cfg["runtime"]["environment_lock"])
        if cfg["runtime"]["environment_lock"]
        else None,
    }


def register_seed(cfg):
    require_training(cfg)
    pipeline_seed(cfg)
    path, expected = campaign_path(cfg), campaign_record(cfg)
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError("campaign source/config/runtime changed between seeds")
    else:
        write_json(path, expected)
    return expected


def lock_seed(cfg):
    from rcr.common.official import (
        dataset_hashes,
        validate_official_roots,
        validate_official_schedule,
    )
    from rcr.common.protocol import pipeline_lock
    from rcr.whoweave.rerank.results import fit_seed_directory

    register_seed(cfg)
    validate_official_roots(cfg)
    validate_official_schedule(cfg)
    seed = pipeline_seed(cfg)
    folder = fit_seed_directory(
        Path(cfg["pipeline"]["results_root"]), None, "val", seed
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    checkpoint = Path(cfg["rerank"]["output_dir"]) / f"seed-{seed}.pt"
    if any(
        manifest.get(k) != v
        for k, v in {
            "source_digest": source_digest(),
            "comparison_config_digest": campaign_record(cfg)["config_digest"],
            "fit_seed": seed,
            "split": "val",
            "ablation": None,
            "reranker_checkpoint_sha256": sha256_file(checkpoint),
        }.items()
    ):
        raise ValueError("main VAL bundle source/seed/checkpoint differs")
    files = {str(folder / "manifest.json"): sha256_file(folder / "manifest.json")}
    for name, digest in manifest["artifacts"].items():
        path = folder / name
        if sha256_file(path) != digest:
            raise ValueError("main VAL bundle artifact SHA differs")
        files[str(path)] = digest
    record = {
        **campaign_record(cfg),
        "seed": seed,
        "methods": ["main"],
        "campaign_sha256": sha256_file(campaign_path(cfg)),
        "dataset_files": dataset_hashes(cfg),
        "val_files": files,
        "lock": pipeline_lock(cfg, write=True),
    }
    path = main_manifest_path(cfg)
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("main seed manifest changed")
    if not path.exists():
        write_json(path, record)
    return record


def verify_seed(cfg):
    from rcr.common.official import (
        dataset_hashes,
        validate_official_roots,
        verify_locked_pipeline,
    )

    validate_official_roots(cfg)
    expected = campaign_record(cfg)
    if json.loads(campaign_path(cfg).read_text()) != expected:
        raise ValueError("campaign source/config/runtime differs")
    saved = json.loads(main_manifest_path(cfg).read_text())
    if any(
        saved.get(k) != v
        for k, v in {
            **expected,
            "seed": pipeline_seed(cfg),
            "methods": ["main"],
            "campaign_sha256": sha256_file(campaign_path(cfg)),
            "dataset_files": dataset_hashes(cfg),
        }.items()
    ):
        raise ValueError("main seed manifest source/config/seed/dataset differs")
    for name, digest in saved["val_files"].items():
        if sha256_file(name) != digest:
            raise ValueError("locked VAL file SHA differs")
    verify_locked_pipeline(cfg, saved["lock"], {})
    return saved


def seeds_report(cfg):
    from rcr.whoweave.rerank.results import aggregate_results

    if json.loads(campaign_path(cfg).read_text()) != campaign_record(cfg):
        raise ValueError("campaign source/config/runtime differs")
    root = Path(cfg["pipeline"]["results_root"])
    for seed in pipeline_seeds(cfg):
        for split in ("val", "test"):
            if not (root / split / f"seed-{seed}" / "manifest.json").is_file():
                raise FileNotFoundError(
                    "seeds-report requires main VAL and TEST for all three seeds"
                )
    return aggregate_results(root, tracking_cfg=cfg, main_only=True)
