"""Whole coarse CPU workflows: caches, fitting, selection, resume and reports."""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from rcr.common.config import load_config, save_config
from rcr.common.data import load_rcr_data, split_image_ids, split_inputs
from rcr.common.io import load_jsonl, sha256_file
from rcr.common.torch_io import tensor_digest
from rcr.proposed.coarse import train as training
from rcr.proposed.coarse.grounding import SubjectGrounding
from rcr.proposed.coarse.identity import crop_representation, identity_similarity
from rcr.proposed.coarse.ranking import IdentityTable, assign_targets
from rcr.proposed.coarse.retrieve import load_checkpoint
from rcr.proposed.coarse.training_run import FitLoop
from tools.report import main as report
from tools.run import main


def test_cache_build_train_retrieve_evaluate(cached_workflow, tmp_path, monkeypatch):
    """Build fresh fixture caches with local tiny towers, then use the real CLI."""
    transformers = pytest.importorskip("transformers")
    from rcr.common import detection
    from rcr.proposed.features.encoders import NativeTextCache, QueryTextCache

    cfg = cached_workflow
    data = load_rcr_data(cfg["data"]["final_dir"])
    detections = detection.DetectionCache(cfg["data"]["detection_cache"])
    geometry = iter(detections.load_geometry(i) for i in range(len(data.gallery_ids)))
    image_root = Path(cfg["data"]["image_root"])
    for i, image in enumerate(data.images_by_id.values()):
        path = image_root / image["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 100), (20 + i * 7, 50, 90)).save(path)

    def detect(*args):
        row = next(geometry)
        return row["boxes_pixel"], row["head_boxes_pixel"], row["head_valid"]

    monkeypatch.setattr(detection.bpjdet, "load_model", lambda *a: torch.nn.Identity())
    monkeypatch.setattr(detection.bpjdet, "detect_persons", detect)

    class Tokenizer:
        is_fast, padding_side, pad_token_id, eos_token_id = True, "right", 0, 1

        def __call__(self, texts, **kwargs):
            spans = [[m.span() for m in re.finditer(r"\w+", t)] for t in texts]
            return {
                "input_ids": [
                    [2 + sum(map(ord, text[a:b])) % 125 for a, b in row]
                    for text, row in zip(texts, spans, strict=True)
                ],
                "offset_mapping": spans,
            }

    vision = transformers.SiglipVisionModel(
        transformers.SiglipVisionConfig(
            hidden_size=768,
            intermediate_size=8,
            num_hidden_layers=0,
            num_attention_heads=4,
            image_size=256,
            patch_size=16,
        )
    ).eval()
    text = transformers.SiglipTextModel(
        transformers.SiglipTextConfig(
            hidden_size=768,
            intermediate_size=8,
            num_hidden_layers=0,
            num_attention_heads=4,
            vocab_size=128,
            max_position_embeddings=64,
        )
    ).eval()
    for cls, instance in (
        (transformers.AutoTokenizer, Tokenizer()),
        (transformers.AutoImageProcessor, transformers.SiglipImageProcessor()),
        (transformers.SiglipVisionModel, vision),
        (transformers.SiglipTextModel, text),
    ):
        monkeypatch.setattr(cls, "from_pretrained", lambda *a, _obj=instance, **k: _obj)

    for key in (
        "detection_cache",
        "crop_cache",
        "scene_cache",
        "text_cache",
        "native_text_cache",
    ):
        # Only fixture directories under tmp_path are replaced.
        shutil.rmtree(cfg["data"][key])
    cfg["cache"].update(splits=["train", "val"], scene_batch_size=2, crop_batch_size=4)
    cfg["recipe"]["top_m"] = 5  # Exercise a nonempty, frozen coarse tail.
    path = tmp_path / "flow.yaml"
    save_config(path, cfg)
    main(["build-cache", "--config", str(path)])
    # The independent text-cache command must reuse the same encoded features.
    before = sha256_file(Path(cfg["data"]["text_cache"]) / "index.pt")
    main(["build-cache", "--config", str(path), "--cache-stage", "text"])
    assert sha256_file(Path(cfg["data"]["text_cache"]) / "index.pt") == before
    samples = split_inputs(data, "val")
    QueryTextCache(cfg["data"]["text_cache"]).validate_samples(samples)
    assert NativeTextCache(cfg["data"]["native_text_cache"]).vectors.shape[1] == 768

    checkpoint = main(["train", "--config", str(path)])
    selected = checkpoint.parent / "selected.yaml"
    output = main(["retrieve", "--config", str(selected), "--split", "val"])
    gallery = split_image_ids(data, "val")
    for sample, ranked in zip(samples, output["rankings"].tolist(), strict=True):
        assert set(ranked) == set(range(len(gallery))) - {
            gallery.index(sample["query_image_id"])
        }
    width = output["coarse_topm"].shape[1]
    assert torch.equal(
        output["rankings"][:, width:], output["coarse_rankings"][:, width:]
    )
    metrics = main(["evaluate", "--config", str(selected), "--split", "val"])
    assert 0 <= metrics["overall"]["full_map"] <= 1
    tables = tmp_path / "tables"
    report(
        [
            "--split",
            "val",
            "--run",
            f"proposed={checkpoint.parent}/selected/val",
            "--output-dir",
            str(tables),
        ]
    )
    with (tables / "val/overall.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["Method"] == "proposed"
    assert float(rows[0]["Full-mAP"]) == metrics["overall"]["full_map"]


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
    assert Path(selected["output"]["dir"]) == path.parent / "selected"
    assert set(selected["selected_retrieval"]) == {
        "top_m",
        "coarse_weights",
        "fine_weights",
        "identity_threshold",
        "identity_weight",
        "context_weight",
    }
    assert (path.parent / "selected/val/metrics.json").is_file()
    history = load_jsonl(path.parent / "history.jsonl")
    validation_rows = [row for row in history if "val_checkpoint_score" in row]
    assert [row["stage_epoch"] for row in validation_rows] == [2, 3]
    best = max(validation_rows, key=lambda row: row["val_checkpoint_score"])
    validation = json.loads((path.parent / "validation.json").read_text())
    assert validation["epoch"] == best["epoch"]
    assert validation["checkpoint_score"] == best["val_checkpoint_score"]
    last, _ = load_checkpoint(path.parent / "last.pt")
    assert last["selector"]["epoch"] == cfg["train"]["selector"]["epochs"]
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
    selected_path = path.parent / "selected.yaml"
    output = main(["retrieve", "--config", str(selected_path), "--split", "val"])
    metrics = main(["evaluate", "--config", str(selected_path), "--split", "val"])
    assert 0 <= metrics["overall"]["full_map"] <= 1
    data = load_rcr_data(cfg["data"]["final_dir"])
    gallery = split_image_ids(data, "val")
    for sample, row in zip(split_inputs(data, "val"), output["rankings"], strict=True):
        assert set(row.tolist()) == set(range(len(gallery))) - {
            gallery.index(sample["query_image_id"])
        }
    changed = deepcopy(cfg)
    changed["train"]["identity"]["steps"] += 1
    (path.parent / "best.pt").unlink()
    (path.parent / "selected.yaml").unlink()
    with pytest.raises(ValueError, match="cannot resume.*configuration"):
        training.train(changed, resume=True)


def test_cli_resumes_mid_epoch_in_the_same_wandb_run(
    cached_workflow, tmp_path, monkeypatch
):
    cfg = cached_workflow
    reference = deepcopy(cfg)
    reference["output"]["dir"] = str(tmp_path / "reference")
    reference_path = training.train(reference)
    expected, _ = load_checkpoint(reference_path)

    class Tracker:
        def __init__(self, settings):
            self.settings = settings
            self.summary = {}
            self.logs = []
            self.axes = {}
            self.finished = False

        def define_metric(self, metric, *, step_metric=None):
            self.axes[metric] = step_metric

        def log(self, values):
            self.logs.append(values)

        def finish(self):
            self.finished = True

    trackers = []

    def start_tracker(**settings):
        tracker = Tracker(settings)
        trackers.append(tracker)
        return tracker

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=start_tracker))
    cfg["wandb"].update(enabled=True, log_every_steps=1)
    path = tmp_path / "proposed.yaml"
    save_config(path, cfg)
    command = ["train", "--config", str(path)]

    step = FitLoop._step

    def stop_after_first_batch(loop, epoch, batches, losses):
        loop.run.stopping = True
        step(loop, epoch, batches, losses)

    with monkeypatch.context() as patch:
        patch.setattr(FitLoop, "_step", stop_after_first_batch)
        last = main(command)
    assert last.name == "last.pt"
    status = json.loads((last.parent / "training_status.json").read_text())
    assert status["reason"] == "interrupted" and status["next_batch"] == 1

    result = main([*command, "--resume", str(last)])
    actual, _ = load_checkpoint(result)
    for key in ("grounding", "identity", "selector", "calibration"):
        assert tensor_digest(actual[key]) == tensor_digest(expected[key])
    assert [tracker.settings["id"] for tracker in trackers] == [
        trackers[0].settings["id"],
        trackers[0].settings["id"],
    ]
    assert all(tracker.finished for tracker in trackers)
    assert trackers[1].settings["resume"] == "allow"
    assert trackers[1].axes["val/*"] == "epoch"
    assert [row["global_step"] for row in trackers[0].logs] == [1]
    steps = [row["global_step"] for row in trackers[1].logs if "global_step" in row]
    assert steps == list(range(2, steps[-1] + 1))
    assert any("val/checkpoint_score" in row for row in trackers[1].logs)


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


@pytest.mark.parametrize("split", ["val", "test"])
def test_proposed_workflow_uses_configured_run_and_selection_paths(tmp_path, split):
    root = Path(__file__).resolve().parents[1]
    proposed = load_config(root / "configs/proposed.yaml")
    run_dir = Path(proposed["output"]["dir"])
    assert Path(proposed["checkpoint"]) == run_dir / "best.pt"
    assert (
        "person_encoder" not in proposed and "fafa_image_cache" not in proposed["data"]
    )

    # Record real shell dispatch without loading encoders or writing run outputs.
    recorder = tmp_path / "python-recorder"
    recorder.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "if sys.argv[1] == '-c':\n"
        "    exec(sys.argv[2])\n"
        "    sys.exit(0)\n"
        "with open(os.environ['RCR_COMMAND_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    recorder.chmod(0o755)
    command_log = tmp_path / "commands.jsonl"
    subprocess.run(
        ["bash", str(root / "scripts/methods/proposed.bash"), split],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHON": str(recorder),
            "RCR_COMMAND_LOG": str(command_log),
        },
        check=True,
    )
    commands = [json.loads(line) for line in command_log.read_text().splitlines()]
    if split == "val":
        assert [command[1] for command in commands] == [
            "prepare",
            "build-cache",
            "train",
        ]
    else:
        assert commands == [
            [
                "tools/run.py",
                "run",
                "--config",
                str(run_dir / "selected.yaml"),
                "--split",
                "test",
            ]
        ]


@pytest.mark.skipif(
    os.environ.get("RCR_TEST_CUDA") != "1" or not torch.cuda.is_available(),
    reason="opt-in CUDA check (RCR_TEST_CUDA=1)",
)
def test_cuda_identity_similarity_and_assignment_match_cpu():
    generator = torch.Generator().manual_seed(3)
    body = torch.randn(9, 768, generator=generator)
    head = torch.randn(9, 768, generator=generator)
    valid = torch.ones(9, dtype=torch.bool)
    weights = (
        torch.randn(256, 768, generator=generator),
        torch.randn(256, 768, generator=generator),
    )
    tables = {}
    for device in ("cpu", "cuda"):
        values = crop_representation(
            body.to(device), head.to(device), valid.to(device), weights
        )
        tables[device] = IdentityTable(
            values,
            torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3]),
            torch.tensor([0, 2, 5, 7]),
            torch.tensor([2, 3, 2, 2]),
        )
    membership = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    results = {}
    for device, table in tables.items():
        sim, mask = table.similarity(table.values[:2], torch.tensor([1, 2, 3]))
        results[device] = (sim.cpu(), assign_targets(sim, mask, membership, -1.0))
    torch.testing.assert_close(
        results["cpu"][0], results["cuda"][0], atol=1e-5, rtol=1e-5
    )
    assert torch.equal(results["cpu"][1][0], results["cuda"][1][0])
    reference = tables["cuda"].values[:2]
    assert identity_similarity("qd,td->qt", reference, reference).is_cuda
