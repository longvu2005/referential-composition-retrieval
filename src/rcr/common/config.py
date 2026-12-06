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


def seed_recipe(cfg: dict, seed: int | None = None) -> dict:
    """The locked score recipe for one seed: shared coefficients and seed values."""
    recipe = cfg["recipe"]
    seed = cfg["train"]["seed"] if seed is None else seed
    values = recipe.get("seeds", {}).get(str(seed))
    if values is None:
        raise ValueError(f"recipe.seeds has no locked values for seed {seed}")
    return {
        "top_m": recipe["top_m"],
        "coarse_weights": recipe["coarse_weights"],
        "fine_weights": values["fine_weights"],
        "identity_threshold": values["identity_threshold"],
        "identity_weight": recipe["identity_weight"],
        "context_weight": recipe["context_weight"],
    }


def validate_training_schedule(cfg: dict) -> None:
    """Reject obsolete settings, invalid seeds and missing recipes before writes."""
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
    from rcr.proposed.calibration import calibration_training_settings
    from rcr.proposed.contracts import recipe_values
    from rcr.proposed.identity import identity_training_settings
    from rcr.proposed.selector_training import selector_training_settings

    identity_training_settings(cfg["train"]["identity"])
    selector_training_settings(cfg["train"]["selector"])
    calibration_training_settings(cfg["train"]["calibration"])
    recipe_values(seed_recipe(cfg, seed))
