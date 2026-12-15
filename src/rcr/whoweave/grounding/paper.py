"""Grounder-only evaluation. No retrieval stage ever reads these controls."""

import json
from pathlib import Path

import numpy as np
import torch

from rcr.common.albums import album_components
from rcr.common.data import load_rcr_data, split_samples
from rcr.common.io import sha256_file
from rcr.common.official import study
from rcr.common.protocol import (
    _selection_key,
    pipeline_seed,
    require_test_access,
    require_training,
    test_access_scope,
    test_gate_record,
)
from rcr.common.provenance import (
    artifact_provenance,
    extension_digest,
    fit_extension,
    source_digest,
)
from rcr.whoweave.features.store import GalleryCache, gallery_cache_options
from rcr.whoweave.grounding.ablation import build_grounder, grounding_variant_config
from rcr.whoweave.grounding.train import (
    _grounding_items,
    _report,
    annotated_supervision,
)
from rcr.whoweave.rerank import results

ARMS = tuple(study()["grounding_only"])


def folder(cfg, arm):
    config = grounding_variant_config(cfg, arm) if arm else cfg
    return Path(config["grounding"]["predictions_path"]).parent


def prepare_grounding_arm(main, variant):
    """Make the grounder's existing cache lookup read the main descriptions."""
    require_training(variant)
    if pipeline_seed(main) != pipeline_seed(variant):
        raise ValueError("standalone grounding requires the matching main seed")
    source = folder(main, None)
    destination = folder(variant, None)
    fit_extension(destination, create=True)
    for name in ("description-vectors.pt", "description-token-states.pt"):
        original = (source / name).resolve(strict=True)
        target = destination / name
        if not target.exists():
            target.symlink_to(original)
        if not target.samefile(original):
            raise ValueError("grounding arm must reuse the main description cache")


def ground_files(cfg, arm, *, validate):
    root = folder(cfg, arm)
    settings = cfg["grounding"]
    selection = json.loads((root / "selection.json").read_text())
    epoch = selection["selected_epoch"]
    files = [
        root / name
        for name in (
            "selection.json",
            "folds.json",
            "reference-grounder.pt",
            "reference-memberships.pt",
            "grounding-report.json",
        )
    ]
    for name in ("full", *[f"fold-{k}" for k in range(settings["num_folds"])]):
        files.extend([root / name / "last.pt", root / name / f"epoch-{epoch}.pt"])
    if validate:
        rows = selection["table"]
        if (
            [row["epoch"] for row in rows] != settings["validation_epochs"]
            or max(rows, key=lambda r: _selection_key("grounding", r, r["epoch"]))[
                "epoch"
            ]
            != epoch
            or sha256_file(files[2]) != selection["checkpoint_sha256"]
        ):
            raise ValueError("official grounding selection mismatch")
        from rcr.common.torch_io import tensor_digest

        selected = torch.load(files[2], weights_only=True, map_location="cpu")
        main = torch.load(
            folder(cfg, None) / "reference-grounder.pt",
            weights_only=True,
            map_location="cpu",
        )
        if (
            selected["provenance"]["upstream_sha256"]
            != main["provenance"]["upstream_sha256"]
        ):
            raise ValueError("official grounders have different upstream inputs")
        membership = torch.load(files[3], weights_only=True, map_location="cpu")
        if (
            membership["checkpoint_sha256"] != selection["checkpoint_sha256"]
            or membership["grounding_arm"] != arm
            or membership["seed"] != pipeline_seed(cfg)
            or membership["selected_epoch"] != epoch
        ):
            raise ValueError("official grounding predictions mismatch")
        for path in files[5:]:
            saved = torch.load(path, weights_only=True, map_location="cpu")
            expected = settings["epochs"] if path.name == "last.pt" else epoch
            if (
                saved["epoch"] != expected
                or saved["seed"] != pipeline_seed(cfg)
                or saved["grounding_arm"] != arm
                or saved["provenance"]["source_digest"] != source_digest()
                or saved["provenance"] != selected["provenance"]
            ):
                raise ValueError(
                    "official grounding budget, source or variant mismatch"
                )
            if path == files[6] and tensor_digest(
                saved["model_state_dict"]
            ) != tensor_digest(selected["model_state_dict"]):
                raise ValueError("official grounder weights differ")
    return files


def report_arrays(samples, cache, data, cfg, predictions):
    ids = [s["sample_id"] for s in samples]
    cases = {s["sample_id"]: s["case_type"] for s in samples}
    items = {}
    for row in samples:
        gold, alignment = annotated_supervision(row, cache, data, cfg["supervision"])
        items[row["sample_id"]] = {"report_gold": gold, "alignment": alignment}
    report = _report(predictions, items, ids, cases)
    rows = [_report(predictions, items, [sid], cases)["ALL"] for sid in ids]
    arrays = {
        k: np.asarray([v[k] if v[k] is not None else 0 for v in rows]) for k in rows[0]
    }
    arrays.update(
        sample_ids=np.asarray(ids),
        case_types=np.asarray(list(cases.values())),
        album_components=album_components(samples),
        gt_ids=np.asarray([items[i]["alignment"]["gt_identity_count"] for i in ids]),
    )
    return report, arrays


@test_access_scope
def evaluate_grounders(cfg, split):
    """Compute predictions for all models before the held-out evaluator join."""
    seed = pipeline_seed(cfg)
    predictions = {}
    if split == "test":
        # A main seed lock alone cannot authorize the five control predictions.
        require_test_access({**cfg, "pipeline": {**cfg["pipeline"], "seed": None}})
        require_test_access(cfg)
        from rcr.whoweave.features.test_inputs import (
            test_input_config,
            verify_test_features,
        )
        from rcr.whoweave.grounding.train import predict_member_sets

        view = test_input_config(cfg)
        verify_test_features(view)
        _, items, public, _, tokens, device = _grounding_items(view, test_only=True)
        ids = [s["sample_id"] for s in public[split]]
        predictions[None] = torch.load(
            folder(cfg, None) / "reference-memberships-test.pt",
            map_location="cpu",
            weights_only=True,
        )["predictions"]
        if set(predictions[None]) != set(ids):
            raise ValueError("locked main TEST grounding cohort differs")
        for arm in ARMS:
            model = build_grounder(cfg["grounding"], arm).to(device)
            saved = torch.load(
                folder(cfg, arm) / "reference-grounder.pt",
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(saved["model_state_dict"])
            rows = predict_member_sets(
                model.eval(), [items[i] for i in ids], cfg["grounding"], tokens, device
            )
            predictions[arm] = dict(zip(ids, rows, strict=True))
    elif split == "val":
        require_training(cfg)
        view = cfg
        for arm in (None, *ARMS):
            ground_files(cfg, arm, validate=True)
            predictions[arm] = torch.load(
                folder(cfg, arm) / "reference-memberships.pt",
                map_location="cpu",
                weights_only=True,
            )["predictions"]
    else:
        raise ValueError("only VAL and locked TEST are evaluation splits")
    data = load_rcr_data(
        cfg["data"]["final_dir"], cfg["data"]["image_root"], splits=(split,), cfg=cfg
    )
    cache = GalleryCache(**gallery_cache_options(view))
    samples = split_samples(data, split)
    for arm, pred in predictions.items():
        root = folder(cfg, arm)
        report, arrays = report_arrays(samples, cache, data, cfg, pred)
        checkpoint = root / "reference-grounder.pt"
        if split == "val":
            expected = json.loads((root / "grounding-report.json").read_text())[
                "validation"
            ]
            if expected != report:
                raise ValueError("VAL grounding metrics differ from training report")
        dest = (
            Path(cfg["pipeline"]["results_root"])
            / "grounding"
            / (arm or "main")
            / split
            / f"seed-{seed}"
        )
        results.write_bundle(
            dest,
            report,
            arrays,
            {
                **artifact_provenance(
                    cfg,
                    torch.device(cfg["grounding"]["device"]),
                    seeds={"pipeline": seed},
                    membership_sha256=sha256_file(root / "reference-memberships.pt"),
                ),
                "extension_digest": extension_digest(),
                "arm": arm,
                "split": split,
                "fit_seed": seed,
                "checkpoint": sha256_file(checkpoint),
                "test_gate": test_gate_record() if split == "test" else None,
            },
        )
