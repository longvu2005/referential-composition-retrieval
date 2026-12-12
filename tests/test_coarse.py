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
from rcr.whoweave.coarse import train as training
from rcr.whoweave.coarse.identity import crop_representation, identity_similarity
from rcr.whoweave.coarse.ranking import IdentityTable, assign_targets
from rcr.whoweave.coarse.retrieve import load_checkpoint
from rcr.whoweave.coarse.training_run import FitLoop
from tools.report import main as report
from tools.run import main


@pytest.mark.parametrize("field", ["scene_size", "model", "revision", "extra"])
def test_checkpoint_rejects_changed_frozen_encoder(saved_pipeline, field):
    from rcr.whoweave.coarse.retrieve import check_checkpoint_inputs
    from rcr.whoweave.features.encoders import PooledTextCache, image_encoder_record
    from rcr.whoweave.features.store import GalleryCache, gallery_cache_options

    cfg, _, path = saved_pipeline
    checkpoint, _ = load_checkpoint(path)
    cache = GalleryCache(**gallery_cache_options(cfg))
    prompts = PooledTextCache(cfg["data"]["pooled_text_cache"])
    assert cache.encoder == image_encoder_record(cfg)
    assert cache.encoder["scene_size"] == cfg["image_encoder"]["input_size"]
    check_checkpoint_inputs(checkpoint, cfg, cache, prompts)
    cache.encoder = {
        **cache.encoder,
        field: [128, 128] if field == "scene_size" else "changed",
    }
    with pytest.raises(ValueError, match="image encoder differs"):
        check_checkpoint_inputs(checkpoint, cfg, cache, prompts)


def test_cache_build_train_retrieve_evaluate(cached_workflow, tmp_path, monkeypatch):
    """Build fresh fixture caches with local tiny towers, then use the real CLI."""
    transformers = pytest.importorskip("transformers")
    from rcr.common import detection
    from rcr.whoweave.features.encoders import PooledTextCache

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
        "image_feature_cache",
        "pooled_text_cache",
    ):
        # Only fixture directories under tmp_path are replaced.
        shutil.rmtree(cfg["data"][key])
    cfg["cache"].update(splits=["train", "val"], image_batch_size=2, crop_batch_size=4)
    cfg["coarse"]["scoring"]["shortlist_size"] = (
        5  # Exercise a nonempty, frozen coarse tail.
    )
    path = tmp_path / "flow.yaml"
    save_config(path, cfg)
    main(["build-features", "--config", str(path)])
    # The independent text-cache command must reuse the same encoded features.
    before = sha256_file(Path(cfg["data"]["pooled_text_cache"]) / "index.pt")
    main(["build-features", "--config", str(path), "--part", "text"])
    assert sha256_file(Path(cfg["data"]["pooled_text_cache"]) / "index.pt") == before
    samples = split_inputs(data, "val")
    assert PooledTextCache(cfg["data"]["pooled_text_cache"]).vectors.shape[1] == 768

    checkpoint = main(["train-coarse", "--config", str(path)])
    selected = checkpoint.parent / "selected.yaml"
    output = main(["retrieve-coarse", "--config", str(selected), "--split", "val"])
    gallery = split_image_ids(data, "val")
    for sample, ranked in zip(samples, output["rankings"].tolist(), strict=True):
        assert set(ranked) == set(range(len(gallery))) - {
            gallery.index(sample["query_image_id"])
        }
    width = output["shortlist_indices"].shape[1]
    assert torch.equal(
        output["rankings"][:, width:], output["initial_rankings"][:, width:]
    )
    metrics = main(["evaluate-coarse", "--config", str(selected), "--split", "val"])
    assert 0 <= metrics["overall"]["full_map"] <= 1
    tables = tmp_path / "tables"
    report(
        [
            "--split",
            "val",
            "--run",
            f"whoweave={checkpoint.parent}/selected/val",
            "--output-dir",
            str(tables),
        ]
    )
    with (tables / "val/overall.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["Method"] == "WhoWeave"
    assert float(rows[0]["Full-mAP"]) == metrics["overall"]["full_map"]


def test_training_writes_bound_checkpoint_and_resumes_stages(cached_workflow):
    cfg = cached_workflow
    path = training.train(cfg)
    checkpoint, digest = load_checkpoint(path)
    assert checkpoint["architecture_version"] == "whoweave-reference-grounded-coarse"
    assert checkpoint["training"]["mode"] == "trained"
    assert checkpoint["training"]["initialization"] == "random"
    assert checkpoint["training"]["calibration_report"]["queries"] == 4
    membership = sha256_file(cfg["grounding"]["predictions_path"])
    assert checkpoint["training"]["membership_sha256"] == membership
    assert checkpoint["provenance"]["membership_sha256"] == membership
    assert "selector" not in checkpoint and "grounding" not in checkpoint
    calibration = checkpoint["calibration"]
    assert (
        calibration["hybrid_context_scale"] >= 0.2
        and calibration["fallback_identity_margin"] >= 0.02
    )
    selected = load_config(path.parent / "selected.yaml")
    assert selected["selected_checkpoint_sha256"] == digest
    assert Path(selected["coarse"]["output_dir"]) == path.parent / "selected"
    assert set(selected["selected_retrieval"]) == {
        "shortlist_size",
        "initial_weights",
        "correspondence_weights",
        "assignment_threshold",
        "confidence_weight",
        "context_weight",
    }
    assert (path.parent / "selected/val/metrics.json").is_file()
    history = load_jsonl(path.parent / "history.jsonl")
    validation_rows = [row for row in history if "val_candidate_recall_500" in row]
    assert [row["phase"] for row in validation_rows] == ["identity"] * 3
    best = max(
        validation_rows,
        key=lambda row: (
            row["val_candidate_recall_500"],
            row["val_full_map"],
            -row["epoch"],
        ),
    )
    validation = json.loads((path.parent / "validation.json").read_text())
    assert validation["epoch"] == best["epoch"]
    assert validation["candidate_recall_500"] == best["val_candidate_recall_500"]
    stages = {
        name: sha256_file(path.parent / f"stages/{name}.pt") for name in ("identity",)
    }
    with pytest.raises(FileExistsError):
        training.train(cfg)
    (path.parent / "best.pt").unlink()
    (path.parent / "selected.yaml").unlink()
    resumed = training.train(cfg, resume=True)
    again, _ = load_checkpoint(resumed)
    for key in stages:
        assert sha256_file(path.parent / f"stages/{key}.pt") == stages[key]
    assert torch.equal(
        again["identity_projections"]["body"],
        checkpoint["identity_projections"]["body"],
    )
    assert again["calibration"] == checkpoint["calibration"]
    selected_path = path.parent / "selected.yaml"
    output = main(["retrieve-coarse", "--config", str(selected_path), "--split", "val"])
    metrics = main(
        ["evaluate-coarse", "--config", str(selected_path), "--split", "val"]
    )
    assert 0 <= metrics["overall"]["full_map"] <= 1
    data = load_rcr_data(cfg["data"]["final_dir"])
    gallery = split_image_ids(data, "val")
    for sample, row in zip(split_inputs(data, "val"), output["rankings"], strict=True):
        assert set(row.tolist()) == set(range(len(gallery))) - {
            gallery.index(sample["query_image_id"])
        }
    changed = deepcopy(cfg)
    changed["coarse"]["train"]["identity"]["epochs"] += 1
    changed["coarse"]["train"]["identity"]["validation_epochs"].append(4)
    (path.parent / "best.pt").unlink()
    (path.parent / "selected.yaml").unlink()
    with pytest.raises(ValueError, match="cannot resume.*configuration"):
        training.train(changed, resume=True)


def test_cli_resumes_mid_epoch_in_the_same_wandb_run(
    cached_workflow, tmp_path, monkeypatch
):
    cfg = cached_workflow
    reference = deepcopy(cfg)
    reference["coarse"]["output_dir"] = str(tmp_path / "reference")
    reference_path = training.train(reference)
    expected, _ = load_checkpoint(reference_path)

    class Tracker:
        def __init__(self, settings):
            self.settings = settings
            self.summary = {}
            self.config = {}
            self.logs = []
            self.axes = {}
            self.finished = False

        def define_metric(self, metric, *, step_metric=None):
            self.axes[metric] = step_metric

        def log(self, values, *, step):
            self.logs.append(values)

        def finish(self):
            self.finished = True

    trackers = []

    def start_tracker(**settings):
        tracker = Tracker(settings)
        trackers.append(tracker)
        return tracker

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=start_tracker, Table=lambda **kwargs: kwargs),
    )
    cfg["wandb"].update(enabled=True, log_every_steps=1)
    path = tmp_path / "whoweave.yaml"
    save_config(path, cfg)
    command = ["train-coarse", "--config", str(path)]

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
    for key in ("identity_projections", "calibration"):
        assert tensor_digest(actual[key]) == tensor_digest(expected[key])
    assert [tracker.settings["id"] for tracker in trackers] == [
        trackers[0].settings["id"],
        trackers[0].settings["id"],
    ]
    assert all(tracker.finished for tracker in trackers)
    assert trackers[1].settings["resume"] == "must"
    assert trackers[1].axes["*"] == "epoch"
    assert [row["step/update"] for row in trackers[0].logs] == [1]
    steps = [row["step/update"] for row in trackers[1].logs if "step/update" in row]
    assert steps == list(range(2, steps[-1] + 1))
    assert any("val/candidate_recall_500" in row for row in trackers[1].logs)


def test_recalibration_keeps_weights_and_records_the_source(saved_pipeline, tmp_path):
    selected, _, checkpoint_path = saved_pipeline
    cfg = deepcopy(selected)
    for key in list(cfg):
        if key.startswith("selected_"):
            del cfg[key]
    cfg["coarse"]["output_dir"] = str(tmp_path / "recalibrated")
    path = training.recalibrate(cfg)
    source, digest = load_checkpoint(checkpoint_path)
    result, _ = load_checkpoint(path)
    assert result["training"]["mode"] == "recalibrated"
    assert result["training"]["calibrated_from"] == digest
    assert torch.equal(
        result["identity_projections"]["head"], source["identity_projections"]["head"]
    )
    assert result["calibration"] == source["calibration"]  # Same TRAIN inputs.


@pytest.mark.parametrize(
    ("arguments", "allow_test"),
    [
        (["train"], False),
        (["val"], False),
        (["test"], True),
        (["ablation", "without-apsi"], False),
        (["ablation", "all"], True),
    ],
)
def test_whoweave_driver_commands(tmp_path, arguments, allow_test):
    from rcr.common.config import parse_overrides
    from rcr.whoweave.ablation import ABLATION_REGISTRY

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/whoweave.yaml")
    cfg["pipeline"]["seeds"] = [0, 7, 21]
    config = tmp_path / "custom.yaml"
    save_config(config, cfg)
    recorder = tmp_path / "python-recorder"
    recorder.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "if sys.argv[1] == '-c':\n"
        "    code = sys.argv[2]\n"
        "    sys.argv = ['-c', *sys.argv[3:]]\n"
        "    exec(code)\n"
        "    sys.exit(0)\n"
        "with open(os.environ['RCR_COMMAND_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    recorder.chmod(0o755)
    command_log = tmp_path / "commands.jsonl"
    subprocess.run(
        ["bash", str(root / "scripts/whoweave.bash"), *arguments],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHON": str(recorder),
            "CONFIG": str(config),
            "EXTRA": (
                "wandb.mode=offline grounding.predict_splits=[val] "
                "pipeline.seeds=[0,7,21]"
            ),
            "ALLOW_TEST": "1" if allow_test else "0",
            "RCR_COMMAND_LOG": str(command_log),
        },
        check=True,
    )
    commands = [json.loads(line) for line in command_log.read_text().splitlines()]
    for command in commands:
        assert command[0] == "tools/run.py"
        assert command[command.index("--config") + 1] == str(config)
        overrides = parse_overrides(command[command.index("--set") + 1 :])
        assert overrides["wandb.mode"] == "offline"
        assert "rerank.train.seeds" not in overrides  # Consumed by train-reranker.
    names = [c[1] for c in commands]
    if arguments == ["train"]:
        assert (
            names
            == ["prepare-assets", "build-features"]
            + [
                "train-grounding",
                "train-coarse",
                "fit-evidence",
                "build-evidence",
                "train-reranker",
            ]
            * 3
        )
        for seed in (0, 7, 21):
            assert (
                sum(
                    "--seed" in c and c[c.index("--seed") + 1] == str(seed)
                    for c in commands
                )
                == 5
            )
    elif arguments == ["val"]:
        assert names == ["evaluate-reranker"]
    elif arguments == ["test"]:
        assert names == ["predict-grounding", "build-evidence"] * 3 + [
            "evaluate-reranker"
        ]
    else:
        chosen = list(ABLATION_REGISTRY) if arguments[1] == "all" else [arguments[1]]
        expected = ["predict-grounding", "build-evidence"] * 3 if allow_test else []
        expected += (
            ["train-reranker"] * 3 + ["evaluate-reranker"] * (2 if allow_test else 1)
        ) * len(chosen)
        assert names == expected
    for command in commands:
        if "--split" in command:
            split = command[command.index("--split") + 1]
            if split == "test":
                assert allow_test
                assert "rerank.evaluate.allow_test=true" in command
                assert "evidence.allow_test=true" in command
        elif command[1] == "evaluate-reranker":
            pytest.fail("driver must choose an explicit evaluation split")


def test_whoweave_driver_test_gate_and_syntax(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/whoweave.bash"
    subprocess.run(["bash", "-n", str(script)], check=True)
    result = subprocess.run(
        ["bash", str(script), "test"],
        cwd=tmp_path,
        env={**os.environ, "ALLOW_TEST": "0", "PYTHON": "/missing/python"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "TEST requires ALLOW_TEST=1" in result.stderr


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


def test_ground_queries_reads_decoded_sets(cached_workflow, tmp_path):
    from rcr.whoweave.coarse.membership import (
        ReferenceMembershipPredictions,
        load_reference_membership,
    )
    from rcr.whoweave.features.store import GalleryCache, gallery_cache_options

    cfg = cached_workflow
    cache = GalleryCache(**gallery_cache_options(cfg))
    samples = split_inputs(load_rcr_data(cfg["data"]["final_dir"]), "val")
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    assert memberships.sha256 == sha256_file(cfg["grounding"]["predictions_path"])
    (owner,) = load_reference_membership(samples, cache, memberships)
    assert torch.equal(owner.membership, torch.eye(2))
    assert owner.status == "reference_membership" and owner.confidence_eligible
    assert owner.membership_posterior == pytest.approx(0.9 * 0.8)
    sid = samples[0]["sample_id"]
    for row, message in (
        (
            {
                "member_detection_indices": [[0, 1], []],
                "member_probabilities": [[0.5, 0.5], []],
            },
            None,
        ),
        (
            {
                "member_detection_indices": [[0], [0]],
                "member_probabilities": [[0.5], [0.5]],
            },
            "overlapping",
        ),
        (
            {
                "member_detection_indices": [[0], [2]],
                "member_probabilities": [[0.5], [0.5]],
            },
            "overlapping",
        ),
        (
            {"member_detection_indices": [[0]], "member_probabilities": [[0.5]]},
            "Subject count",
        ),
        (
            {
                "member_detection_indices": [[0], [1]],
                "member_probabilities": [[1.5], [0.5]],
            },
            "probabilities",
        ),
    ):
        memberships.rows[sid] = row
        if message is None:
            (owner,) = load_reference_membership(samples, cache, memberships)
            assert not owner.confidence_eligible and owner.membership_posterior is None
        else:
            with pytest.raises(ValueError, match=message):
                load_reference_membership(samples, cache, memberships)
    del memberships.rows[sid]
    with pytest.raises(ValueError, match="sample_id missing"):
        load_reference_membership(samples, cache, memberships)
    cfg["grounding"]["predictions_path"] = str(tmp_path / "absent.pt")
    with pytest.raises(FileNotFoundError, match="run train-grounding"):
        ReferenceMembershipPredictions.from_config(cfg)


def test_coarse_rejects_a_different_membership_file(saved_pipeline, tmp_path):
    selected, data, checkpoint_path = saved_pipeline
    cfg = deepcopy(selected)
    flipped = tmp_path / "flipped.pt"
    torch.save(
        {
            "format": "whoweave-reference-memberships-2",
            "seed": 0,
            "predictions": {
                s["sample_id"]: {
                    "member_detection_indices": [[1], [0]],
                    "member_probabilities": [[0.5], [0.5]],
                }
                for s in data.samples
            },
        },
        flipped,
    )
    cfg["grounding"]["predictions_path"] = str(flipped)
    path = tmp_path / "stale.yaml"
    save_config(path, cfg)
    with pytest.raises(ValueError, match="membership sha256 differs"):
        main(["retrieve-coarse", "--config", str(path), "--split", "val"])
