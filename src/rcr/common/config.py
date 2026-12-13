"""Strict scientific inputs and a separately recorded runtime layer."""

import json
import math
from copy import deepcopy
from pathlib import Path

import yaml

_SCHEMA = json.loads(Path(__file__).with_name("config_schema.json").read_text())
_RUNTIME = Path(__file__).resolve().parents[3] / "configs/runtime/local.yaml"


def _read(path):
    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if not isinstance(key, str):
                raise ValueError(f"{path}: YAML keys must be strings")
            if key in result:
                raise ValueError(f"{path}: duplicate YAML key {key}")
            result[key] = loader.construct_object(value_node)
        return result

    UniqueLoader.add_constructor("tag:yaml.org,2002:map", mapping)
    try:
        value = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path}: config must be a YAML mapping")
    return value


def _structure(value, schema, path="config", *, partial=False):
    if isinstance(schema, str) and schema.startswith("nullable:"):
        if value is not None:
            _structure(value, schema.split(":", 1)[1], path)
        return
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be a mapping")
        unknown, missing = value.keys() - schema.keys(), schema.keys() - value.keys()
        if unknown or (missing and not partial):
            raise ValueError(
                f"{path}: unknown keys {sorted(unknown)}; "
                f"missing required fields {sorted(missing) if not partial else []}"
            )
        for key, item in value.items():
            _structure(item, schema[key], f"{path}.{key}", partial=partial)
    elif isinstance(schema, list):
        if not isinstance(value, list):
            raise ValueError(f"{path} must be a list")
        for item in value:
            _structure(item, schema[0], path)
    elif schema == "number":
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{path} must be a finite number")
    elif schema not in ("any", "nullable"):
        kind = {"str": str, "int": int, "bool": bool}[schema]
        if type(value) is not kind:
            raise ValueError(f"{path} must be {schema}")


def _merge(base, patch):
    base = deepcopy(base)
    for key, value in patch.items():
        base[key] = _merge(base[key], value) if isinstance(value, dict) else value
    return base


def _expand(cfg):
    """Internal derived contracts; never serialized into scientific YAML."""
    from rcr.common.protocol import seed_config

    cfg["text_encoder"] = {k: cfg["image_encoder"][k] for k in ("model", "revision")}
    cfg["evidence"]["candidate_bank"]["top_k"] = cfg["coarse"]["scoring"][
        "shortlist_size"
    ]
    arch = cfg["architecture"]
    cfg["grounding"]["token_length"] = arch["token_length"]
    cfg["evidence"]["condition_views"]["token_length"] = arch["token_length"]
    cfg["evidence"]["scene_tokens"]["basis_rank"] = arch["scene_basis_rank"]
    cfg["rerank"]["model"]["apsi"]["basis_rank"] = arch["scene_basis_rank"]
    # Patch geometry is a pinned contract, verified against model files.
    size = cfg["image_encoder"]["input_size"][0]
    cfg["evidence"]["scene_tokens"].update(
        image_size=size, patch_size=16, native_grid_size=size // 16
    )
    cfg["evidence"]["image_vectors_path"] = str(
        Path(cfg["data"]["image_feature_cache"]) / "index.pt"
    )
    # Unselected configs expose paths for setup; --seed selects a fit.
    selected = cfg["pipeline"]["seed"]
    cfg = seed_config(
        cfg, selected if selected is not None else cfg["pipeline"]["seeds"][0]
    )
    cfg["pipeline"]["seed"] = selected
    return cfg


def _reject_retired(cfg):
    coarse = cfg.get("coarse", {})
    if "query_batch_size" in coarse.get("retrieve", {}):
        raise ValueError(
            "coarse.retrieve.query_batch_size was never implemented; delete the "
            "unused key. candidate_batch_size still controls candidate chunks"
        )
    retired = set(coarse.get("scoring", {})) & {"confidence_weight", "context_weight"}
    if "calibration" in coarse.get("train", {}) or retired:
        raise ValueError(
            "BHC was removed: delete coarse.train.calibration and "
            "coarse.scoring.{confidence_weight,context_weight}; migrate to "
            "whoweave-config-4 and rebuild the seed chain in a new output root"
        )
    if "normalization_query_limit" in cfg.get("rerank", {}).get("train", {}):
        raise ValueError(
            "normalization_query_limit was removed: full TRAIN streaming "
            "moments are required; delete the key and rebuild normalization/reranker"
        )


def load_config(path: str | Path, runtime_path: str | Path | None = None) -> dict:
    cfg = _read(path)
    _reject_retired(cfg)
    if cfg.get("schema") != "whoweave-config-4":
        raise ValueError(
            f"{path}: unsupported configuration schema; migrate to whoweave-config-4, "
            "remove BHC/calibration and normalization_query_limit, "
            "and rebuild with the current code in a new output root"
        )
    if cfg.pop("_resolved", False):
        # Effective snapshots are validated after projection.
        science = scientific_config(cfg)
        _structure(science, _SCHEMA["science"])
        _validate_resolved_keys(cfg)
        if runtime_path is not None:
            patch = _read(runtime_path)
            _structure(patch, _SCHEMA["runtime"], partial=True)
            cfg = _merge_science_runtime(cfg, patch)
        validate_config(cfg)
        return cfg
    _structure(cfg, _SCHEMA["science"])
    runtime = _read(_RUNTIME)
    _structure(runtime, _SCHEMA["runtime"])
    if runtime_path is not None:
        patch = _read(runtime_path)
        _structure(patch, _SCHEMA["runtime"], partial=True)
        runtime = _merge(runtime, patch)
    cfg = _expand(_merge_science_runtime(cfg, runtime))
    validate_config(cfg)
    return cfg


def _merge_science_runtime(science, runtime):
    result = deepcopy(science)
    for key, value in runtime.items():
        if isinstance(value, dict) and key in result:
            result[key] = _merge_science_runtime(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _project(cfg, schema):
    missing = schema.keys() - cfg.keys()
    if missing:
        raise ValueError(f"missing required fields: {sorted(missing)}")
    return {
        k: _project(cfg[k], v) if isinstance(v, dict) else deepcopy(cfg[k])
        for k, v in schema.items()
    }


def scientific_config(cfg):
    """Path-independent scientific inputs; runtime and derived fields are excluded."""
    return _project(cfg, _SCHEMA["science"])


def runtime_config(cfg):
    return _project(cfg, _SCHEMA["runtime"])


def _validate_resolved_keys(cfg):
    template = _expand(
        _merge_science_runtime(scientific_config(cfg), runtime_config(cfg))
    )
    # Selection metadata belongs to selected.yaml, never canonical YAML.
    allowed = {
        "selected_checkpoint_sha256",
        "selected_validation_sha256",
        "selected_retrieval",
    }

    def walk(value, expected, path):
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be a mapping")
        extra = value.keys() - expected.keys()
        missing = expected.keys() - value.keys()
        if missing:
            raise ValueError(f"{path}: missing required fields {sorted(missing)}")
        if path == "config":
            extra -= allowed
        if extra:
            raise ValueError(f"{path}: unknown keys {sorted(extra)}")
        for key in value.keys() & expected.keys():
            if isinstance(expected[key], dict):
                walk(value[key], expected[key], f"{path}.{key}")
            elif expected[key] is not None and not isinstance(expected[key], list):
                spec = {str: "str", int: "int", float: "number", bool: "bool"}[
                    type(expected[key])
                ]
                _structure(value[key], spec, f"{path}.{key}")

    walk(cfg, template, "config")
    _structure(runtime_config(cfg), _SCHEMA["runtime"])


def save_config(path: str | Path, cfg: dict) -> None:
    from rcr.common.io import atomic_write_text

    atomic_write_text(path, yaml.safe_dump({"_resolved": True, **cfg}, sort_keys=False))


def override_config(cfg: dict, overrides: dict) -> dict:
    cfg = deepcopy(cfg)
    for key, value in overrides.items():
        parts, target = key.split("."), cfg
        for part in parts[:-1]:
            if not isinstance(target, dict) or part not in target:
                raise ValueError(f"unknown config key: {key}")
            target = target[part]
        if not isinstance(target, dict) or parts[-1] not in target:
            raise ValueError(f"unknown config key: {key}")
        target[parts[-1]] = value
    # The override names the source declaration; synchronize internal derived views.
    if "architecture.token_length" in overrides:
        length = cfg["architecture"]["token_length"]
        cfg["grounding"]["token_length"] = length
        cfg["evidence"]["condition_views"]["token_length"] = length
    if "architecture.scene_basis_rank" in overrides:
        rank = cfg["architecture"]["scene_basis_rank"]
        cfg["evidence"]["scene_tokens"]["basis_rank"] = rank
        cfg["rerank"]["model"]["apsi"]["basis_rank"] = rank
    if "coarse.scoring.shortlist_size" in overrides:
        cfg["evidence"]["candidate_bank"]["top_k"] = cfg["coarse"]["scoring"][
            "shortlist_size"
        ]
    return cfg


def parse_overrides(items: list[str]) -> dict:
    overrides = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key or any(not part for part in key.split(".")):
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        if key in overrides:
            raise ValueError(f"duplicate override: {key}")
        overrides[key] = yaml.safe_load(value)
    return overrides


def validate_config(cfg, *, execution=False):
    from rcr.common.protocol import pipeline_seeds, test_gate_record, validation_epochs
    from rcr.whoweave.ablation import ABLATION_REGISTRY
    from rcr.whoweave.coarse.contracts import scoring_values
    from rcr.whoweave.coarse.identity import identity_training_settings

    _reject_retired(cfg)
    _structure(scientific_config(cfg), _SCHEMA["science"])
    _validate_resolved_keys(cfg)
    pipeline_seeds(cfg)
    if (
        cfg["pipeline"]["seed"] is not None
        and cfg["pipeline"]["seed"] not in cfg["pipeline"]["seeds"]
    ):
        raise ValueError("pipeline.seed must belong to pipeline.seeds")
    if cfg["method"] != "whoweave" or cfg["runtime"]["deterministic"] is not True:
        raise ValueError("WhoWeave requires method=whoweave and deterministic=true")
    if cfg["ablation"] is not None and cfg["ablation"] not in ABLATION_REGISTRY:
        raise ValueError("ablation name is not registered")
    for stage, settings, selection in (
        ("grounding", cfg["grounding"], ["aligned_subject_mean_f1", "earliest_epoch"]),
        ("coarse", cfg["coarse"]["train"]["identity"], None),
        ("rerank", cfg["rerank"]["train"], ["mean_full_macro_map", "earliest_epoch"]),
    ):
        validation_epochs(settings)
        if selection is not None and settings["selection"] != selection:
            raise ValueError(f"{stage} selection must match the locked protocol")
    if cfg["coarse"]["validation"] != {
        "enabled": True,
        "selection": ["candidate_recall_500", "full_map", "earliest_epoch"],
    }:
        raise ValueError("coarse selection must match the locked protocol")
    identity_training_settings(cfg["coarse"]["train"]["identity"])
    scoring_values(cfg["coarse"]["scoring"])
    if (
        cfg["coarse"]["scoring"]["shortlist_size"]
        != cfg["evidence"]["candidate_bank"]["top_k"]
    ):
        raise ValueError("shortlist_size must equal evidence capacity top_k")
    scene, apsi = cfg["evidence"]["scene_tokens"], cfg["rerank"]["model"]["apsi"]
    if (
        not 1 <= cfg["architecture"]["scene_basis_rank"] <= 768
        or not 2 <= cfg["architecture"]["token_length"] <= 64
    ):
        raise ValueError("architecture dimensions exceed the pinned encoder")
    if not 0 < apsi["initial_crop_share"] < 1 or apsi["initial_text_scale"] <= 0:
        raise ValueError(
            "APSI initialization requires a positive scale and crop share in (0, 1)"
        )
    if (
        scene["basis_rank"] != apsi["basis_rank"]
        or scene["native_grid_size"] % apsi["grid_size"]
        or scene["image_size"] != scene["native_grid_size"] * scene["patch_size"]
    ):
        raise ValueError("scene geometry/basis dimensions contradict APSI")
    if (
        cfg["grounding"]["token_length"] != cfg["architecture"]["token_length"]
        or cfg["evidence"]["condition_views"]["token_length"]
        != cfg["architecture"]["token_length"]
        or scene["basis_rank"] != cfg["architecture"]["scene_basis_rank"]
    ):
        raise ValueError("shared architecture dimensions must have one source")
    if scene["basis_source"] not in ("joint", "patch", "text"):
        raise ValueError("unknown scene basis source")
    for key in ("allow_test",):
        for settings in (cfg["evidence"], cfg["rerank"]["evaluate"]):
            if type(settings[key]) is not bool:
                raise ValueError("TEST permissions must be boolean")
            if execution and settings[key]:
                test_gate_record()
    if cfg["runtime"]["device"] not in ("cpu", "cuda", "auto") or cfg["grounding"][
        "device"
    ] not in ("cpu", "cuda"):
        raise ValueError("unknown runtime device")
    if cfg["cache"]["image_storage_dtype"] not in ("float16", "float32"):
        raise ValueError("unknown frozen image storage dtype")
    for section in (
        cfg["cache"]["splits"],
        cfg["evidence"]["splits"],
        cfg["grounding"]["predict_splits"],
    ):
        if (
            not section
            or len(set(section)) != len(section)
            or set(section) - {"train", "val", "test"}
        ):
            raise ValueError("splits must be nonempty, distinct train/val/test names")
    if cfg["rerank"]["evaluate"]["split"] not in ("val", "test") or set(
        cfg["rerank"]["evaluate"]["diagnostics"]
    ) - {"reassigned", "view-swap"}:
        raise ValueError("unknown evaluation split/diagnostic")

    def numeric_limits(value, path=()):
        if isinstance(value, dict):
            for key, item in value.items():
                numeric_limits(item, (*path, key))
        elif type(value) is int and path[-1] not in ("seed",):
            if value < (
                0
                if path[-1]
                in (
                    "weight_decay",
                    "binding_weight",
                    "initial_visibility_bias",
                    "initial_position_decay",
                )
                else 1
            ):
                raise ValueError(f"{'.'.join(path)} must be positive")
        elif type(value) is float:
            key = path[-1]
            if "dropout" in key or key == "initial_crop_share":
                if not 0 <= value < 1:
                    raise ValueError(f"{'.'.join(path)} must be in [0, 1)")
            elif (
                key not in ("assignment_threshold", "initial_visibility_bias")
                and value < 0
            ):
                raise ValueError(f"{'.'.join(path)} must be nonnegative")

    numeric_limits(scientific_config(cfg))
    training_operation_settings(cfg)
    supervision_settings(cfg["supervision"])


def supervision_settings(settings: dict) -> dict:
    if set(settings) not in (
        {"head_iou_threshold", "unmatched_score_offset", "cache_path"},
        {"head_iou_threshold", "unmatched_score_offset"},
    ):
        raise ValueError(
            "supervision requires head_iou_threshold and unmatched_score_offset"
        )
    for key in ("head_iou_threshold", "unmatched_score_offset"):
        if type(settings[key]) not in (int, float) or not 0 <= settings[key] <= 1:
            raise ValueError(f"supervision.{key} must be in [0, 1]")
    return {
        k: float(settings[k]) for k in ("head_iou_threshold", "unmatched_score_offset")
    }


def training_operation_settings(cfg: dict) -> dict:
    evaluation, checkpoints, wandb = (
        cfg["coarse"]["validation"],
        cfg["coarse"]["checkpointing"],
        cfg["wandb"],
    )
    for name, settings in (("coarse.validation", evaluation), ("wandb", wandb)):
        if type(settings["enabled"]) is not bool:
            raise ValueError(f"{name}.enabled must be true or false")
    for name, value in (
        ("coarse.checkpointing.interval_steps", checkpoints["interval_steps"]),
        ("wandb.log_every_steps", wandb["log_every_steps"]),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if wandb["mode"] not in ("auto", "online", "offline", "disabled"):
        raise ValueError("wandb.mode must be auto, online, offline or disabled")
    if wandb["group"] != "whoweave-main" or not wandb["project"].strip():
        raise ValueError("W&B requires group=whoweave-main and a nonempty project")
    return {"validation": evaluation, "checkpointing": checkpoints, "wandb": wandb}


def validate_training_schedule(cfg: dict) -> None:
    from rcr.common.protocol import pipeline_seed

    pipeline_seed(cfg)
    validate_config(cfg, execution=True)
