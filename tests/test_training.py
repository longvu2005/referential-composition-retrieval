"""TRAIN-only fitting of grounding, D, selector and calibration with stage resume."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from rcr.common.config import load_config, validate_training_schedule
from rcr.common.io import sha256_file
from rcr.proposed import train as training
from rcr.proposed.calibration import (
    context_scale,
    fit_confidence,
    identity_margin,
    link_labels,
)
from rcr.proposed.identity import identity_training_slots, train_identity_projections
from rcr.proposed.nn.grounding import SubjectGrounding
from rcr.proposed.retrieve import load_checkpoint


def test_identity_projection_is_seeded_and_masks_absent_heads():
    labels = torch.tensor([1, 1, 2, 2, 3, 3, -1])
    head_valid = torch.tensor([True, True, True, False, True, True, True])
    tables = identity_training_slots(torch.arange(7), labels, head_valid)
    assert [len(table) for table in tables] == [3, 2]  # ID 2 has one valid head.
    body, head = torch.randn(7, 768), torch.randn(7, 768)
    settings = {
        "steps": 3,
        "lr": 0.001,
        "temperature": 0.14,
        "weight_decay": 0.02,
        "identities": 2,
        "crops_per_identity": 2,
    }
    first, report = train_identity_projections(
        body, head, labels, tables, 0, settings, "cpu"
    )
    second, _ = train_identity_projections(
        body, head, labels, tables, 0, settings, "cpu"
    )
    assert first["body"].shape == (256, 768)
    assert torch.equal(first["body"], second["body"]) and torch.equal(
        first["head"], second["head"]
    )
    assert report["train_identity_counts"] == [3, 2]


def test_calibration_fits_balanced_logistic_and_floors():
    generator = torch.Generator().manual_seed(1)
    rows = []
    for i in range(40):
        x = torch.randn(5, 6, generator=generator)
        label = (x[:, 0] > 0).to(torch.int8)
        label[0] = -1
        rows.append({"x": x, "label": label, "album": f"album{i}"})
    model = fit_confidence(rows, 0.03, 5)
    assert model["coef"][0] > 0 and len(model["center"]) == 6
    assert model["calibration_known"] + model["train_known"] == 40 * 4
    assert identity_margin([0.001, 0.002], 0.02) == 0.02
    h = torch.tensor([[0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0]])
    use = torch.tensor([[True, True, True, True], [True, True, False, False]])
    scale, queries = context_scale(h, use, 4, 0.2)
    assert queries == 1 and scale == pytest.approx(1.5)
    with pytest.raises(ValueError, match="Missing supported"):
        context_scale(h, use & False, 4, 0.2)


def test_link_labels_need_both_reference_and_target_identities():
    groups = [torch.tensor([3]), torch.tensor([4])]
    reference = torch.tensor([3, 4, 0])
    targets = torch.tensor([[3, 4], [4, 3], [3, 0]])
    labels = link_labels(groups, reference, torch.tensor([0, 1]), targets)
    assert labels.tolist() == [1, 0, -1]
    wrong_owner = link_labels(groups, reference, torch.tensor([1, 0]), targets)
    assert wrong_owner.tolist() == [0, 0, -1]
    group = link_labels(
        [torch.tensor([3, 5]), groups[1]], reference, torch.tensor([0, 1]), targets
    )
    assert group.tolist() == [-1, -1, -1]


def test_schedule_rejects_archived_architecture_settings():
    cfg = load_config("configs/proposed.yaml")
    validate_training_schedule(cfg)
    for section, key in (
        ("data", "fafa_image_cache"),
        ("train", "context_warmup_epochs"),
    ):
        bad = deepcopy(cfg)
        bad[section][key] = 1
        with pytest.raises(ValueError, match="archived"):
            validate_training_schedule(bad)
    cfg["train"]["seed"] = 7
    validate_training_schedule(cfg)


def test_training_writes_bound_checkpoint_and_resumes_stages(cached_workflow):
    cfg = cached_workflow
    path = training.train(cfg)
    checkpoint, digest = load_checkpoint(path)
    assert checkpoint["architecture_version"] == "siglip2-d-a4"
    assert checkpoint["training"]["mode"] == "trained"
    assert checkpoint["training"]["initialization"] == "random"
    assert checkpoint["training"]["grounding_report"]["queries"] == 4
    assert checkpoint["training"]["calibration_report"]["queries"] == 4
    torch.manual_seed(cfg["train"]["seed"])
    initial = SubjectGrounding(**cfg["model"]["grounding"]).state_dict()
    assert not torch.equal(
        checkpoint["grounding"]["state"]["score.2.weight"], initial["score.2.weight"]
    )
    calibration = checkpoint["calibration"]
    assert (
        calibration["context_scale"] >= 0.2 and calibration["identity_margin"] >= 0.02
    )
    selected = load_config(path.parent / "selected.yaml")
    assert selected["selected_checkpoint_sha256"] == digest
    assert set(selected["selected_retrieval"]) == {
        "top_m",
        "coarse_weights",
        "fine_weights",
        "identity_threshold",
        "identity_weight",
        "context_weight",
    }
    assert (path.parent / "selected/val/metrics.json").is_file()
    stages = {
        name: sha256_file(path.parent / f"stages/{name}.pt")
        for name in ("grounding", "identity", "selector", "calibration")
    }
    with pytest.raises(FileExistsError):
        training.train(cfg)
    (path.parent / "best.pt").unlink()
    (path.parent / "selected.yaml").unlink()
    resumed = training.train(cfg, resume=True)
    again, _ = load_checkpoint(resumed)
    for key in stages:
        assert sha256_file(path.parent / f"stages/{key}.pt") == stages[key]
    assert torch.equal(again["identity"]["body"], checkpoint["identity"]["body"])
    assert again["calibration"] == checkpoint["calibration"]
    changed = deepcopy(cfg)
    changed["train"]["identity"]["steps"] += 1
    (path.parent / "best.pt").unlink()
    (path.parent / "selected.yaml").unlink()
    with pytest.raises(ValueError, match="cannot resume stage grounding"):
        training.train(changed, resume=True)


def test_training_requires_full_reference_coverage_before_fitting(cached_workflow):
    cfg = cached_workflow
    path = Path(cfg["data"]["scene_cache"]) / "index.pt"
    scene = torch.load(path, map_location="cpu", weights_only=True)
    scene["roi_available"][0] = False  # First TRAIN reference.
    torch.save(scene, path)

    with pytest.raises(ValueError, match="scene cache lacks scene ROIs"):
        training.train(cfg)
    assert not (Path(cfg["output"]["dir"]) / "stages").exists()


def test_recalibration_keeps_weights_and_records_the_source(saved_pipeline, tmp_path):
    selected, _, checkpoint_path = saved_pipeline
    cfg = deepcopy(selected)
    for key in list(cfg):
        if key.startswith("selected_"):
            del cfg[key]
    cfg["output"] = {"dir": str(tmp_path / "recalibrated")}
    path = training.recalibrate(cfg)
    source, digest = load_checkpoint(checkpoint_path)
    result, _ = load_checkpoint(path)
    assert result["training"]["mode"] == "recalibrated"
    assert result["training"]["calibrated_from"] == digest
    assert torch.equal(result["identity"]["head"], source["identity"]["head"])
    assert result["calibration"] == source["calibration"]  # Same TRAIN inputs.
