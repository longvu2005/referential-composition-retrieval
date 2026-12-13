"""Frozen evidence: build S_init banks, shared sentences and APSI patch caches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from rcr.common.data import load_rcr_data, load_rcr_inputs
from rcr.common.protocol import active_seeds, test_access_scope, test_gate_record
from rcr.common.provenance import artifact_provenance, record_artifact
from rcr.common.runtime import configure_determinism, resolve_device
from rcr.whoweave import (
    IMAGE_FEATURE_NAMES,
    PUBLIC_TEXT_POLICY,
    bank_schema,
    sentence_schema,
)
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions

EVIDENCE_FORMAT = "whoweave-frozen-evidence-4"


def load_crop_vectors(cfg):
    """Share only the immutable source crops, never seed-dependent evidence."""
    path = Path(cfg["evidence"]["crop_vectors_path"])
    source = Path(cfg["data"]["crop_cache"]) / "index.pt"
    if path.resolve() == source.resolve():
        from rcr.whoweave.features.crops import CropCache

        cache = CropCache(path.parent)
        return {"body": cache.body, "head": cache.head}
    return load_evidence_artifact(path)


def load_condition_index(path: str | Path) -> dict:
    """Read the canonical condition sentence lookup and its provenance."""
    record = json.loads(Path(path).read_text())
    if (
        not isinstance(record, dict)
        or record.get("format") != EVIDENCE_FORMAT
        or not isinstance(record.get("sample_to_encoding_row"), dict)
    ):
        raise ValueError(
            f"{path}: unsupported condition index; rebuild with the current code"
        )
    return record


def load_evidence_artifact(path: str | Path) -> dict:
    """Deserialize a frozen artifact on CPU."""
    record = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(record, dict) or record.get("format") != EVIDENCE_FORMAT:
        raise ValueError(
            f"{path}: unsupported evidence format; rebuild with the current code"
        )
    return record


def save_evidence_artifact(value: Any, path: str | Path) -> None:
    """Atomically serialize a frozen artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"format": EVIDENCE_FORMAT, **value}, temporary)
    temporary.replace(path)


def permitted_splits(cfg: dict) -> list[str]:
    """Splits permitted by the explicit evidence and TEST controls."""
    splits = ["train", "val"]
    if cfg["evidence"]["allow_test"] or cfg["rerank"]["evaluate"]["allow_test"]:
        test_gate_record()
        splits.append("test")
    return splits


def requested_splits(cfg: dict, split: str | None = None) -> list[str]:
    """Resolve the requested evidence splits and apply protocol guards."""
    splits = [split] if split else list(cfg["evidence"]["splits"])
    return validate_splits(cfg, splits)


def validate_splits(cfg: dict, splits: tuple[str, ...] | list[str]) -> list[str]:
    """Apply the TEST boundary to builders and direct evidence loaders alike."""
    splits = list(splits)
    if (
        not splits
        or len(set(splits)) != len(splits)
        or set(splits) - {"train", "val", "test"}
    ):
        raise ValueError("evidence.splits must contain distinct train/val/test splits")
    if "test" in splits and "test" not in permitted_splits(cfg):
        raise PermissionError(
            "TEST is reserved for the final locked evaluation; run "
            "ALLOW_TEST=1 bash scripts/whoweave.bash test"
        )
    if "test" in splits:
        from rcr.common.protocol import require_test_access

        require_test_access(cfg)
    return splits


def validate_bank_features(record):
    """Reject old banks before consuming even a single candidate row."""
    ids = record.get("candidate_image_indices")
    count = record.get("candidate_detection_counts")
    x = record.get("image_features")
    if (
        record.get("bank_schema") != bank_schema()
        or not isinstance(ids, torch.Tensor)
        or ids.ndim != 2
        or ids.dtype not in (torch.int32, torch.int64)
        or not isinstance(x, torch.Tensor)
        or x.shape != (*ids.shape, len(IMAGE_FEATURE_NAMES))
        or x.dtype != torch.float32
        or not torch.isfinite(x).all()
    ):
        raise ValueError(
            "expected valid text policy and two-column image_features [Q,K,2] ordered "
            "[z_caption, log1p(n)]; rebuild candidate bank"
        )
    if (
        not isinstance(count, torch.Tensor)
        or count.shape != ids.shape
        or count.dtype not in (torch.int16, torch.int32, torch.int64)
        or (count < 0).any()
        or not torch.equal(x[..., 1], count.float().log1p())
    ):
        raise ValueError("candidate detection counts disagree with log1p(n)")


def load_candidate_bank_split(cfg: dict, seed: int, split: str) -> dict:
    """Deserialize only one split, so fitting never opens held-out bank labels."""
    validate_splits(cfg, [split])
    path = (
        Path(cfg["evidence"]["candidate_bank_dir"])
        / f"candidate-bank-seed-{seed}-{split}.pt"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"{path}: missing split bank; rebuild with "
            "build-evidence --part candidate-bank "
            f"--split {split}"
        )
    record = load_evidence_artifact(path)
    validate_bank_features(record)
    if record.get("split", split) != split or record.get("seed", seed) != seed:
        raise ValueError("candidate bank split/seed differs from the requested source")
    if split == "test" and any(
        k in record
        for k in (
            "case_types",
            "full_positive_mask",
            "id_positive_mask",
            "num_full_positives",
            "tail_full_positive_mask",
            "tail_id_positive_mask",
        )
    ):
        raise ValueError(
            "TEST bank contains evaluator labels; rebuild label-free TEST evidence"
        )
    return record


@test_access_scope
def build_frozen_evidence(
    cfg: dict,
    *,
    split: str | None = None,
    part: str = "all",
    compare_with: str | Path | None = None,
    list_missing_images: str | Path | None = None,
) -> dict:
    """Build requested splits; an omitted split means evidence.splits (TRAIN/VAL)."""
    threads = torch.get_num_threads()
    try:
        return _build(
            cfg,
            split=split,
            part=part,
            compare_with=compare_with,
            list_missing_images=list_missing_images,
        )
    finally:
        torch.set_num_threads(threads)


def _build(cfg, *, split, part, compare_with, list_missing_images):
    from rcr.whoweave.evidence import (
        candidate_bank,
        checks,
        condition_sentences,
        scene_inputs,
        scene_tokens,
    )

    splits = requested_splits(cfg, split)
    if splits == ["test"]:
        from rcr.whoweave.features.test_inputs import (
            test_input_config,
            verify_test_features,
        )

        cfg = test_input_config(cfg)
        verify_test_features(cfg)
    ev = cfg["evidence"]
    if part not in ("candidate-bank", "condition-sentences", "scene-tokens", "all"):
        raise ValueError(f"unknown evidence part: {part}")
    if list_missing_images is not None:
        if part != "scene-tokens" or compare_with is not None:
            raise ValueError(
                "--list-missing-images requires --part scene-tokens "
                "without --compare-with"
            )
        return scene_inputs.list_missing_images(cfg, splits, list_missing_images)
    # A compare_with must never replace the archived evidence being checked.
    if compare_with:
        root = Path(compare_with).resolve()
        targets = [
            ev[k]
            for k in (
                "candidate_bank_dir",
                "condition_sentences_path",
                "condition_sentence_index_path",
                "scene_tokens_path",
                "detection_patch_boxes_path",
                "crop_vectors_path",
            )
        ]
        if any(
            Path(p).resolve() == root or root in Path(p).resolve().parents
            for p in targets
        ):
            raise ValueError(
                "--compare-with must be separate from the evidence output paths"
            )
    from rcr.whoweave.evidence.fitted import load_phase

    load_phase(cfg, "identity")
    if part in ("condition-sentences", "all"):
        load_phase(cfg, "pretrained")
    if part in ("scene-tokens", "all"):
        load_phase(cfg, "scene-basis")
    configure_determinism(cfg["runtime"]["deterministic"])
    torch.set_num_threads(ev["threads"])
    device = resolve_device(cfg)
    if "test" in splits and splits != ["test"]:
        raise ValueError("extend TEST separately from TRAIN/VAL")
    loader = load_rcr_inputs if splits == ["test"] else load_rcr_data
    data = loader(
        cfg["data"]["final_dir"],
        cfg["data"]["image_root"],
        splits=tuple(splits if splits == ["test"] else dict.fromkeys([*splits, "val"])),
        cfg=cfg,
    )
    work_splits = list(splits)
    reports = {}
    for name, builder in (
        ("candidate-bank", candidate_bank.build_candidate_banks),
        ("condition-sentences", condition_sentences.build_condition_sentences),
        ("scene-tokens", scene_tokens.build_scene_token_cache),
    ):
        if part not in (name, "all"):
            continue
        from rcr.common.io import sha256_file, write_json
        from rcr.common.provenance import source_digest
        from rcr.common.runtime import numerical_runtime
        from rcr.common.torch_io import tensor_digest

        state_path = Path(ev["candidate_bank_dir"]).parent / "evidence-state.json"
        signature = tensor_digest(
            {
                "seed": active_seeds(cfg)[0],
                "bank_schema": bank_schema(),
                "sentence_schema": sentence_schema(cfg),
                "source": source_digest(),
                "config": {
                    k: v
                    for k, v in ev.items()
                    if k not in ("splits", "allow_test", "comparison")
                },
                "membership": ReferenceMembershipPredictions.from_config(cfg).sha256,
                "features": {
                    k: sha256_file(Path(cfg["data"][k]) / "index.pt")
                    for k in (
                        "detection_cache",
                        "crop_cache",
                        "image_feature_cache",
                        "pooled_text_cache",
                    )
                },
                "coarse": {
                    str(s): sha256_file(
                        str(ev["coarse_checkpoint_template"]).format(seed=s)
                    )
                    for s in active_seeds(cfg)
                },
                "runtime": numerical_runtime(device),
            }
        )
        state = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else {"signature": signature, "completed": {}, "files": {}}
        )
        if state["signature"] != signature:
            raise ValueError(
                "evidence cache provenance differs; use fresh seed output paths"
            )
        for file, digest in state["files"].items():
            if not Path(file).exists() or sha256_file(file) != digest:
                raise ValueError(f"evidence cache content changed: {file}")
        if set(work_splits) <= set(state["completed"].get(name, [])):
            reports[name] = {"reused": True}
            continue
        builder(cfg, data, work_splits, device)
        provenance = artifact_provenance(
            cfg,
            device,
            seeds={
                "coarse": active_seeds(cfg),
                "basis": active_seeds(cfg)[0],
                "features": 0,
            },
            membership_sha256=ReferenceMembershipPredictions.from_config(cfg).sha256,
        )
        provenance["splits"] = work_splits
        if "test" in splits:
            provenance["test_gate"] = test_gate_record()
        outputs = {
            "candidate-bank": [
                Path(ev["candidate_bank_dir"]) / "gallery-geometry.pt",
                *(
                    [Path(ev["crop_vectors_path"])]
                    if Path(ev["crop_vectors_path"]).resolve()
                    != (Path(cfg["data"]["crop_cache"]) / "index.pt").resolve()
                    else []
                ),
                *[
                    Path(ev["candidate_bank_dir"])
                    / f"candidate-bank-seed-{s}{suffix}.pt"
                    for s in active_seeds(cfg)
                    for suffix in (
                        [f"-{x}" for x in work_splits]
                        if work_splits == ["test"]
                        else ["", *[f"-{x}" for x in work_splits]]
                    )
                ],
            ],
            "condition-sentences": [
                Path(ev["condition_sentences_path"]),
                Path(ev["condition_sentence_index_path"]),
            ],
            "scene-tokens": [
                Path(ev["scene_tokens_path"]),
                Path(ev["detection_patch_boxes_path"]),
            ],
        }
        for path in outputs[name]:
            metadata = {}
            if name == "candidate-bank" and path.name.startswith("candidate-bank-"):
                metadata["bank_schema"] = bank_schema()
            elif name == "condition-sentences":
                metadata["sentence_schema"] = sentence_schema(cfg)
            elif path == Path(ev["scene_tokens_path"]):
                metadata["text_policy"] = PUBLIC_TEXT_POLICY
            record_artifact(path, {**provenance, **metadata})
            state["files"][str(path)] = sha256_file(path)
        state["completed"][name] = sorted(
            set(state["completed"].get(name, [])) | set(work_splits)
        )
        write_json(state_path, state)
        reports[name] = (
            checks.compare(name, cfg, Path(compare_with), splits)
            if compare_with
            else {"built": True}
        )
        print(json.dumps({"part": name, **reports[name]}, allow_nan=False), flush=True)
    return reports


def fit_evidence(cfg):
    """The TRAIN-only bridge between selected coarse and inference evidence."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    from rcr.common.protocol import pipeline_seed
    from rcr.common.runtime import seed_everything
    from rcr.whoweave.evidence.fitted import export_coarse_phases
    from rcr.whoweave.evidence.scene_tokens import fit_scene_projection
    from rcr.whoweave.features.pretrained import record_pretrained_constants

    if cfg["ablation"] is not None:
        raise ValueError("upstream fitting belongs only to the main TRAIN pipeline")
    seed_everything(pipeline_seed(cfg))
    export_coarse_phases(cfg)
    record_pretrained_constants(cfg)
    build_frozen_evidence(cfg, split="train", part="candidate-bank")
    build_frozen_evidence(cfg, split="train", part="condition-sentences")
    # Match the configured CPU reduction order for the FP64 joint basis.
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(cfg["evidence"]["threads"])
        fit_scene_projection(cfg)
    finally:
        torch.set_num_threads(previous_threads)
