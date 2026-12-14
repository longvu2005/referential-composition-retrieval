"""Route allowed sample IDs before decoding public text or TRAIN supervision."""

from pathlib import Path

from rcr.common.json_views import project_object, public_sample, selected_jsonl


def public_samples(cfg, run):
    if run.get("split") == "test":
        from rcr.common.protocol import require_test_access

        require_test_access(cfg)
    wanted = set(run["sample_ids"])
    rows = selected_jsonl(
        Path(cfg["data"]["final_dir"]) / "samples.jsonl",
        "sample_id",
        wanted,
        project=public_sample,
    )
    by_id = {s["sample_id"]: s for s in rows}
    return [by_id[sid] for sid in run["sample_ids"]]


def verified_pairs(path, split, wanted):
    """Route split before decoding any pair values; TEST payloads stay opaque."""
    if split not in ("train", "val"):
        raise PermissionError("verified pairs are TRAIN/VAL only")
    result = []
    with Path(path).open() as handle:
        for line in handle:
            if (
                not line.strip()
                or project_object(line, ("split",)).get("split") != split
            ):
                continue
            route = project_object(line, ("status", "sample_id"))
            if route.get("status") == "verified" and route.get("sample_id") in wanted:
                result.append(
                    project_object(
                        line,
                        (
                            "pair_id",
                            "sample_id",
                            "case_type",
                            "target_image_id",
                            "negative_change",
                        ),
                    )
                )
    return result


def training_samples(cfg, ids):
    from rcr.common.protocol import require_training

    require_training(cfg)
    root = Path(cfg["data"]["final_dir"])
    allowed = set((root / "splits/train.txt").read_text().split())
    if not set(ids) <= allowed:
        raise PermissionError("cross-fit labels are TRAIN only")
    rows = selected_jsonl(root / "samples.jsonl", "sample_id", set(ids))
    by_id = {r["sample_id"]: r for r in rows}
    return [by_id[s] for s in ids]
