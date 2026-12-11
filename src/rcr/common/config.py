"""Plain YAML loading and explicit dotted overrides; no config inheritance."""

from copy import deepcopy
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    try:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: config must be a YAML mapping")
    return cfg


def save_config(path: str | Path, cfg: dict) -> None:
    """Write an effective YAML configuration atomically, preserving key order."""
    from rcr.common.io import atomic_write_text

    atomic_write_text(path, yaml.safe_dump(cfg, sort_keys=False))


def override_config(cfg: dict, overrides: dict) -> dict:
    """Override known dotted keys without mutating the base experiment."""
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
    return cfg


def parse_overrides(items: list[str]) -> dict:
    overrides = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key or any(not part for part in key.split(".")):
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        if key in overrides:
            raise ValueError(f"duplicate override: {key}")
        try:
            overrides[key] = yaml.safe_load(value)
        except yaml.YAMLError as error:
            raise ValueError(f"invalid YAML for override {key}: {error}") from error
    return overrides


def supervision_settings(settings: dict) -> dict:
    """Resolve the GT head match threshold and its unmatched score offset."""
    if not isinstance(settings, dict) or settings.keys() - {"head_iou", "match_offset"}:
        raise ValueError("supervision accepts only head_iou and match_offset")
    head_iou = settings.get("head_iou", 0.50)
    offset = settings.get("match_offset", 0.30)
    if type(head_iou) not in (int, float) or not 0 < head_iou <= 1:
        raise ValueError("supervision.head_iou must be in (0, 1]")
    if type(offset) not in (int, float) or not 0 <= offset <= 1:
        raise ValueError("supervision.match_offset must be in [0, 1]")
    return {"head_iou": float(head_iou), "match_offset": float(offset)}


def training_operation_settings(cfg: dict) -> dict:
    """Resolve the evaluation, checkpoint and experiment tracking settings."""
    evaluation = {"enabled": True, "every_epochs": 2, **cfg.get("evaluation", {})}
    checkpoints = {"every_steps": 50, **cfg.get("checkpointing", {})}
    wandb = {
        "enabled": False,
        "project": "referential-composition-retrieval",
        "name": "proposed",
        "mode": "online",
        "log_every_steps": 20,
        **cfg.get("wandb", {}),
    }
    for name, settings in (("evaluation", evaluation), ("wandb", wandb)):
        if type(settings["enabled"]) is not bool:
            raise ValueError(f"{name}.enabled must be true or false")
    for name, value in (
        ("evaluation.every_epochs", evaluation["every_epochs"]),
        ("checkpointing.every_steps", checkpoints["every_steps"]),
        ("wandb.log_every_steps", wandb["log_every_steps"]),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if wandb["mode"] not in ("online", "offline", "disabled"):
        raise ValueError("wandb.mode must be online, offline or disabled")
    return {"evaluation": evaluation, "checkpointing": checkpoints, "wandb": wandb}


def validate_training_schedule(cfg: dict) -> None:
    """Validate the current configuration before training writes any stages."""
    obsolete = {
        "train": (
            "epochs",
            "context_warmup_epochs",
            "candidates",
            "identity_sampling",
            "sampling",
            "context_batch_size",
        ),
        "data": ("fafa_image_cache", "fafa_query_cache", "positive_catalog"),
        None: ("person_encoder", "loss", "optimizer"),
    }
    for section, keys in obsolete.items():
        settings = cfg if section is None else cfg.get(section, {})
        for key in keys:
            if key in settings:
                label = key if section is None else f"{section}.{key}"
                raise ValueError(
                    f"{label} belongs to the archived siglip2-subject-aligned "
                    "architecture. Use configs/proposed.yaml."
                )
    seed = cfg["train"].get("seed")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("train.seed must be a nonnegative integer")
    deterministic = cfg.get("runtime", {}).get("deterministic", True)
    if type(deterministic) is not bool:
        raise ValueError("runtime.deterministic must be true or false")
    supervision_settings(cfg.get("supervision", {}))
    training_operation_settings(cfg)
    from rcr.proposed.calibration import calibration_training_settings
    from rcr.proposed.contracts import recipe_values
    from rcr.proposed.grounding_training import grounding_training_settings
    from rcr.proposed.identity import identity_training_settings
    from rcr.proposed.selector_training import selector_training_settings

    grounding_training_settings(cfg["train"]["grounding"])
    identity_training_settings(cfg["train"]["identity"])
    selector_training_settings(cfg["train"]["selector"])
    calibration_training_settings(cfg["train"]["calibration"])
    recipe_values(cfg["recipe"])
