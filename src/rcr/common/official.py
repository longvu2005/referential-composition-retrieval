"""Immutable all-seed/all-method TEST authorization, using metadata and hashes."""

import json
from copy import deepcopy
from pathlib import Path

from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import (
    pipeline_lock,
    pipeline_seeds,
    require_training,
    seed_config,
)
from rcr.common.provenance import source_digest

FORMAT = "whoweave-official-1"
OUTPUT_NAMESPACES = ("historical", "exploratory", "oracle", "reproduction", "official")


def official_methods():
    from rcr.whoweave.ablation import ABLATION_REGISTRY

    # Exploratory arms must be explicitly marked in the registry, never silently
    # dropped by a caller's requested evaluation subset.
    return [
        "main",
        *[
            k
            for k, v in ABLATION_REGISTRY.items()
            if not getattr(v, "exploratory", False)
        ],
    ]


def method_config(cfg, seed, method):
    bound = deepcopy(cfg)
    bound["ablation"] = None if method == "main" else method
    bound["evidence"]["allow_test"] = False
    bound["rerank"]["evaluate"]["allow_test"] = False
    bound["rerank"]["evaluate"]["split"] = "val"
    bound["split"] = "val"
    return seed_config(bound, seed)


def manifest_path(cfg):
    return Path(cfg["pipeline"]["output_root"]) / "official-manifest.json"


def dataset_hashes(cfg):
    """Hash opaque source bytes. This deliberately does not decode annotations."""
    root = Path(cfg["data"]["final_dir"])
    names = [
        "manifest.json",
        "samples.jsonl",
        "images.jsonl",
        "gallery.jsonl",
        "head_boxes.jsonl",
    ]
    names += [f"splits/{s}.txt" for s in ("train", "val", "test")]
    return {name: sha256_file(root / name) for name in names}


def locked_runtime_config(cfg):
    """Pure runtime controls for a single matrix, independent of seed/method."""
    from rcr.common.config import runtime_config

    runtime = runtime_config(cfg)
    runtime["pipeline"]["seed"] = None
    runtime.pop("split", None)
    runtime.get("evidence", {}).pop("splits", None)
    runtime.get("evidence", {}).pop("allow_test", None)
    runtime.get("rerank", {}).pop("evaluate", None)
    return runtime


def locked_runtime(cfg):
    """Bind environment and configured stage runtimes, not transient torch state."""
    from rcr.common.runtime import numerical_runtime, resolve_device

    runtime = locked_runtime_config(cfg)
    numerical = numerical_runtime(resolve_device(cfg))
    # Thread/determinism state changes between the declared grounding/evidence
    # stages. Actual stage runtimes are hashed inside their checkpoints; compare
    # the environment here, not a transient process state at CLI startup.
    for key in ("cpu_threads", "deterministic_algorithms", "cublas_workspace_config"):
        numerical.pop(key, None)
    return {"config": runtime, "numerical": numerical}


def validate_official_roots(cfg):
    roots = [
        Path(cfg["pipeline"][key]).resolve() for key in ("output_root", "results_root")
    ]
    if any("grounding-ablations" in root.parts for root in roots):
        raise ValueError("grounding ablations are separate TRAIN/VAL experiments")
    if any(
        [part for part in root.parts if part in OUTPUT_NAMESPACES] != ["official"]
        for root in roots
    ):
        raise ValueError(
            "official manifest requires separate official output/results roots; "
            "use reproduction/exploratory/oracle/historical elsewhere"
        )
    if (
        roots[0] == roots[1]
        or roots[0] in roots[1].parents
        or roots[1] in roots[0].parents
    ):
        raise ValueError("official run and result roots must be separate")


def _record(cfg, *, write_locks=False):
    validate_official_roots(cfg)
    validate_official_schedule(cfg)
    if pipeline_seeds(cfg) != [0, 7, 21]:
        raise ValueError("official manifest requires exactly pipeline.seeds [0, 7, 21]")
    methods = official_methods()
    records = []
    for seed in pipeline_seeds(cfg):
        for method in methods:
            lock = pipeline_lock(method_config(cfg, seed, method), write=write_locks)
            records.append(
                {"seed": seed, "method": method, "split": "test", "lock": lock}
            )
    return {
        "format": FORMAT,
        "split": "test",
        "fit_split": "train",
        "selection_split": "val",
        "source_digest": source_digest(),
        "seeds": pipeline_seeds(cfg),
        "methods": methods,
        "dataset_files": dataset_hashes(cfg),
        "environment_lock_sha256": sha256_file(cfg["runtime"]["environment_lock"])
        if cfg["runtime"]["environment_lock"]
        else None,
        "runtime": locked_runtime(cfg),
        "pipelines": records,
    }


def lock_official_manifest(cfg):
    """Called explicitly after completing every TRAIN/VAL arm; never from TEST."""
    require_training(cfg)
    from rcr.common.runtime import check_environment

    check_environment(cfg)
    record = _record(cfg, write_locks=True)
    path = manifest_path(cfg)
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("official manifest already locked with different content")
    else:
        write_json(path, record)
    return record


def verify_official_manifest(cfg):
    """Fail closed before TEST decoding; missing arms never trigger fitting."""
    validate_official_roots(cfg)
    validate_official_schedule(cfg)
    path = manifest_path(cfg)
    if not path.is_file():
        raise ValueError(
            "TEST requires the completed official manifest for all seeds and methods"
        )
    saved = json.loads(path.read_text())
    # Check source bytes first: label edits must fail provenance independently of
    # the pure scoring invariance tests, before any annotation is decoded.
    if saved.get("dataset_files") != dataset_hashes(cfg):
        raise ValueError("official dataset SHA changed")
    if any(
        saved.get(k) != v
        for k, v in {
            "format": FORMAT,
            "split": "test",
            "fit_split": "train",
            "selection_split": "val",
            "source_digest": source_digest(),
            "seeds": [0, 7, 21],
            "methods": official_methods(),
            "runtime": locked_runtime(cfg),
            "environment_lock_sha256": sha256_file(cfg["runtime"]["environment_lock"])
            if cfg["runtime"]["environment_lock"]
            else None,
        }.items()
    ) or pipeline_seeds(cfg) != [0, 7, 21]:
        raise ValueError("official manifest seed/method/split/config/runtime differs")
    expected = [(seed, method) for seed in (0, 7, 21) for method in official_methods()]
    rows = saved.get("pipelines", [])
    if [(r.get("seed"), r.get("method")) for r in rows] != expected or any(
        r.get("split") != "test" for r in rows
    ):
        raise ValueError(
            "official manifest has missing/duplicate/wrong seed, method or split"
        )
    checked = {}
    for row in rows:
        verify_locked_pipeline(
            method_config(cfg, row["seed"], row["method"]), row["lock"], checked
        )
    return saved


def verify_locked_pipeline(cfg, record, checked):
    """Read-only verification of the already validated lock and input closure.

    Deduplicate SHA reads within one complete matrix. No torch deserialization,
    selection, normalization, or reconstruction of fitted objects occurs here.
    """
    from rcr.common.provenance import config_digest
    from rcr.whoweave.rerank.results import comparison_config

    root = Path(cfg["grounding"]["predictions_path"]).parent.parent
    path = (
        root / "pipeline-lock.json"
        if cfg["ablation"] is None
        else Path(cfg["rerank"]["output_dir"]) / "pipeline-lock.json"
    )
    if not path.is_file() or json.loads(path.read_text()) != record:
        raise ValueError("official selected pipeline lock changed or is missing")
    if any(
        record.get(k) != v
        for k, v in {
            "protocol": "whoweave-pipeline-3",
            "seed": cfg["pipeline"]["seed"],
            "variant": cfg["ablation"] or "main",
            "fit_split": "train",
            "selection_split": "val",
            "source_digest": source_digest(),
            "config_digest": config_digest(comparison_config(cfg)),
        }.items()
    ):
        raise ValueError(
            "official selected pipeline seed/variant/source/config differs"
        )
    for name, digest in record["artifacts"].items():
        if name not in checked:
            if not Path(name).is_file():
                raise ValueError(f"official artifact missing: {name}")
            checked[name] = sha256_file(name)
        if checked[name] != digest:
            raise ValueError(f"official artifact SHA differs: {name}")


def verify_training_completion(cfg):
    """Verify complete budgets, selected epochs, seed and method without refitting."""
    import torch

    from rcr.common.protocol import _selection_key, pipeline_seed
    from rcr.whoweave.fitted import load_phase

    ownership_record = load_phase(cfg, "ownership")
    ownership = ownership_record["values"]
    if cfg["ablation"] == "frozen-init-ownership-end-to-end":
        from rcr.whoweave.evidence.condition_views import initial_ownership_weights
        from rcr.whoweave.fitted import phase_path

        # This registered arm has no ownership optimizer. A frozen declaration
        # must match initialization exactly and cannot pretend to complete training.
        if (
            ownership_record["details"].get("procedure") != "frozen-initialization"
            or ownership_record["details"].get("updates") != 0
            or set(ownership) != {"weights"}
            or not torch.equal(ownership["weights"], initial_ownership_weights(cfg))
            or ownership_record["inputs"]
            != {
                str(phase_path(cfg, "pretrained")): sha256_file(
                    phase_path(cfg, "pretrained")
                )
            }
        ):
            raise ValueError(
                "frozen-init ownership declaration differs "
                "from registered initialization"
            )
    else:
        updates = cfg["evidence"]["ownership_fit"]["steps"]
        if (
            ownership.get("diagnostics", {}).get("updates") != updates
            or len(ownership.get("loss", [])) != updates
        ):
            raise ValueError("ownership training budget is incomplete")
    seed = pipeline_seed(cfg)
    ground = Path(cfg["grounding"]["predictions_path"]).parent
    coarse = Path(cfg["coarse"]["checkpoint"]).parent
    rerank = Path(cfg["rerank"]["output_dir"])
    paths, result = [], {}
    stages = (
        ("grounding", ground, cfg["grounding"], ground / "reference-grounder.pt"),
        ("coarse", coarse, cfg["coarse"]["train"]["identity"], coarse / "best.pt"),
        ("rerank", rerank, cfg["rerank"]["train"], rerank / f"seed-{seed}.pt"),
    )
    for stage, root, settings, selected in stages:
        table = json.loads((root / "selection.json").read_text())
        rows = table if isinstance(table, list) else table["table"]
        if [r["epoch"] for r in rows] != settings["validation_epochs"]:
            raise ValueError(
                f"{stage}: incomplete VAL schedule; finish every training epoch"
            )
        best = max(rows, key=lambda r: _selection_key(stage, r, r["epoch"]))
        saved = torch.load(selected, weights_only=False, map_location="cpu")
        selected_epoch = (
            saved.get("epoch")
            if stage != "coarse"
            else json.loads((root / "validation.json").read_text())["epoch"]
        )
        if saved.get("seed") != seed or selected_epoch != best["epoch"]:
            raise ValueError(
                f"{stage}: selected checkpoint seed/epoch differs from locked VAL table"
            )
        if stage == "rerank" and saved.get("ablation") != cfg["ablation"]:
            raise ValueError("reranker selected variant differs")
        folders = (
            [root / "full", *[root / f"fold-{k}" for k in range(settings["num_folds"])]]
            if stage == "grounding"
            else [root]
        )
        for folder in folders:
            last = folder / "last.pt"
            completed = torch.load(last, weights_only=False, map_location="cpu")
            if stage == "coarse":
                state = completed["training_state"]
                complete = (
                    state["reason"] == "completed"
                    and len(state["progress"]["history"]) == settings["epochs"]
                )
            else:
                complete = (
                    completed.get("epoch") == settings["epochs"]
                    and completed.get("seed") == seed
                )
            if not complete:
                raise ValueError(f"{stage}: training budget is incomplete")
            paths.append(last)
            if stage == "grounding":
                chosen = folder / f"epoch-{best['epoch']}.pt"
                fold_model = torch.load(chosen, weights_only=False, map_location="cpu")
                if (
                    fold_model.get("seed") != seed
                    or fold_model.get("epoch") != best["epoch"]
                ):
                    raise ValueError("grounding fold uses another seed/epoch")
                paths.append(chosen)
        result[stage] = {
            "selected_epoch": best["epoch"],
            "budget": settings["epochs"],
            "table": rows,
        }
    return result, paths


def validate_official_schedule(cfg):
    """Short smoke/reproduction budgets cannot authorize the official TEST."""
    expected = (
        (cfg["grounding"], "num_folds", 5),
        (cfg["grounding"], "epochs", 15),
        (cfg["grounding"], "validation_epochs", [5, 10, 15]),
        (cfg["coarse"]["train"]["identity"], "epochs", 10),
        (cfg["coarse"]["train"]["identity"], "validation_epochs", [3, 7, 10]),
        (cfg["evidence"]["ownership_fit"], "steps", 150),
        (cfg["rerank"]["train"], "epochs", 20),
        (cfg["rerank"]["train"], "validation_epochs", [5, 10, 15, 20]),
    )
    if any(settings.get(key) != value for settings, key, value in expected):
        raise ValueError(
            "official schedule requires five folds, 15/10/20 epochs, "
            "150 ownership updates and the declared VAL checkpoints"
        )
