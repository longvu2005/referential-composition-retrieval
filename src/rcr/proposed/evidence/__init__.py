"""Build the frozen inputs consumed by stage 2, without research-script imports."""

import json
from pathlib import Path

import torch

from rcr.common.data import load_rcr_data
from rcr.common.runtime import configure_determinism, resolve_device


def load(path):
    return torch.load(str(path), map_location="cpu", weights_only=False)


def save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def permitted_splits(cfg):
    splits = ["train", "val"]
    if cfg["evidence"].get("allow_test", False) or cfg["rerank"]["evaluate"].get(
        "allow_test", False
    ):
        splits.append("test")
    return splits


def requested_splits(cfg, split=None):
    splits = [split] if split else list(cfg["evidence"]["splits"])
    return validate_splits(cfg, splits)


def validate_splits(cfg, splits):
    """Apply the TEST boundary to builders and direct evidence loaders alike."""
    splits = list(splits)
    if (
        not splits
        or len(set(splits)) != len(splits)
        or set(splits) - {"train", "val", "test"}
    ):
        raise ValueError("evidence.splits must contain distinct train/val/test splits")
    if "test" in splits and "test" not in permitted_splits(cfg):
        raise PermissionError("TEST is reserved for the final locked evaluation")
    return splits


def load_bank_split(cfg, seed, split):
    """Deserialize only one split, so fitting never opens held-out bank labels."""
    validate_splits(cfg, [split])
    path = Path(cfg["evidence"]["bank_dir"]) / f"bank-{seed}-{split}.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path}: missing split bank; rebuild with build-evidence --part bank "
            f"--split {split}"
        )
    return load(path)


def build(cfg, *, split=None, part="all", check=None, list_missing=None):
    """Build requested splits; an omitted split means evidence.splits (TRAIN/VAL)."""
    threads = torch.get_num_threads()
    try:
        return _build(
            cfg, split=split, part=part, check=check, list_missing=list_missing
        )
    finally:
        torch.set_num_threads(threads)


def _build(cfg, *, split, part, check, list_missing):
    from rcr.proposed.evidence import bank, checks, patch_images, patches, views

    ev = cfg["evidence"]
    splits = requested_splits(cfg, split)
    if part not in ("bank", "views", "patches", "all"):
        raise ValueError(f"unknown evidence part: {part}")
    if list_missing is not None:
        if part != "patches" or check is not None:
            raise ValueError("--list-missing requires --part patches without --check")
        return patch_images.list_missing(cfg, splits, list_missing)
    # A check must never replace the archived evidence being checked.
    if check:
        root = Path(check).resolve()
        targets = [
            ev[k]
            for k in (
                "bank_dir",
                "views",
                "views_index",
                "patches",
                "geometry",
                "crops",
            )
        ]
        if any(
            Path(p).resolve() == root or root in Path(p).resolve().parents
            for p in targets
        ):
            raise ValueError("--check must be separate from the evidence output paths")
    configure_determinism(cfg["runtime"].get("deterministic", True))
    torch.set_num_threads(ev["threads"])
    device = resolve_device(cfg)
    data = load_rcr_data(ev["final_dir"], cfg["data"]["image_root"])
    work_splits = list(splits)
    if part == "all" and "train" not in work_splits:
        basis_seed = ev["apsi_cache"]["basis_seed"]
        train_bank = Path(ev["bank_dir"]) / f"bank-{basis_seed}.pt"
        has_train = train_bank.exists() and "train" in load(train_bank)
        has_views = Path(ev["views"]).exists() and Path(ev["views_index"]).exists()
        if has_views:
            index = json.loads(Path(ev["views_index"]).read_text())
            has_views = all(s in index for s in data.splits["train"])
        if not has_train or not has_views:
            # TRAIN is calibration data for APSI, even for a VAL-only fresh build.
            work_splits.insert(0, "train")
    reports = {}
    for name, module in (("bank", bank), ("views", views), ("patches", patches)):
        if part not in (name, "all"):
            continue
        module.build(cfg, data, work_splits, device)
        reports[name] = (
            checks.compare(name, cfg, Path(check), splits) if check else {"built": True}
        )
        print(json.dumps({"part": name, **reports[name]}, allow_nan=False), flush=True)
    return reports
