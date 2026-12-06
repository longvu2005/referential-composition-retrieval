"""Modal storage mapping and immutable incremental uploads without cloud access."""

import io
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rcr.common.config import load_config
from tools.modal_runtime import (
    calibration_config,
    gradient_diagnostics,
    prepare_training_run,
    remote_config,
    require_smoke,
    run_name,
    scientific_config,
    skip_smoke_overflow,
    source_snapshot,
)
from tools.modal_sync import local_files, sync


def test_modal_config_preserves_all_scientific_settings():
    base = load_config("configs/proposed.yaml")
    mapped = remote_config(
        base,
        "experiment-1",
        data="/data",
        cache="/cache",
        runs="/runs",
        wandb_mode="offline",
    )
    assert mapped["output"]["dir"] == "/runs/experiment-1"
    assert mapped["checkpoint"] == "/runs/experiment-1/best.pt"
    assert mapped["data"]["scene_cache"] == "/cache/scene-siglip2"
    assert mapped["data"]["fafa_image_cache"] == "/cache/person-images"
    assert mapped["data"]["fafa_query_cache"] == "/cache/person-queries"
    assert mapped["cache"]["supervision_cache"] == "/cache/train-supervision.json"
    assert scientific_config(base) == scientific_config(mapped)
    for key in ("model", "train", "optimizer", "loss", "retrieval", "evaluation"):
        assert mapped[key] == base[key]
    assert base == load_config("configs/proposed.yaml")


def test_modal_calibration_retains_the_configured_selection_grid():
    base = load_config("configs/proposed.yaml")
    settings = load_config("configs/calibration.yaml")
    mapped = remote_config(base, "trial", data="/d", cache="/c", runs="/runs")
    result = calibration_config(settings, base, mapped, "/runs", "trial")
    assert result["rankings"] == ["/runs/trial/selected/val/rankings.pt"]
    assert result["output_dir"] == "/runs/trial-calibration"
    for key in settings.keys() - {"rankings", "output_dir"}:
        assert result[key] == settings[key]


def test_modal_training_requires_explicit_resume_and_preserves_marker(tmp_path):
    output = tmp_path / "run"
    assert prepare_training_run(output, {"sha256": "source"}, {"data": "same"}) == []
    marker = (output / "modal-started.json").read_bytes()
    with pytest.raises(FileExistsError, match="--resume"):
        prepare_training_run(output, {}, {})
    with pytest.raises(FileNotFoundError, match="last.pt"):
        prepare_training_run(output, {}, {}, resume=True)
    (output / "last.pt").write_bytes(b"checkpoint")
    assert prepare_training_run(output, {}, {}, resume=True) == ["--resume"]
    assert (output / "modal-started.json").read_bytes() == marker
    assert (output / "last.pt").read_bytes() == b"checkpoint"


def test_checkpoint_cadence_is_operational_for_modal_inputs():
    cfg = load_config("configs/proposed.yaml")
    changed = {**cfg, "checkpointing": {"every_steps": 100}}
    assert scientific_config(cfg) == scientific_config(changed)


@pytest.mark.parametrize("name", ["", "../trial", "a/b", "a b", "a;echo"])
def test_run_names_cannot_escape_the_output_root(name):
    with pytest.raises(ValueError):
        run_name(name)


def test_source_snapshot_changes_with_model_code_but_ignores_data(tmp_path):
    path = tmp_path / "src/rcr/model.py"
    path.parent.mkdir(parents=True)
    path.write_text("x = 1\n")
    first = source_snapshot(tmp_path)
    (tmp_path / "private.env").write_text("secret")
    assert source_snapshot(tmp_path) == first
    path.write_text("x = 2\n")
    assert source_snapshot(tmp_path)["sha256"] != first["sha256"]


@pytest.mark.parametrize("changed", ["ok", "inputs", "source_sha256", "gpu_requested"])
def test_training_gate_refuses_failed_or_stale_smoke(changed):
    report = {
        "ok": True,
        "inputs": {"input_sha256": "data"},
        "source_sha256": "source",
        "gpu_requested": "A100-80GB",
    }
    require_smoke(report, "data", "source", "A100-80GB")
    report[changed] = {} if changed == "inputs" else False
    with pytest.raises(ValueError, match="successful smoke test"):
        require_smoke(report, "data", "source", "A100-80GB")


class MissingFile(Exception):
    pass


class Volume:
    def __init__(self):
        self.files = {}
        self.data_uploads = []
        self.interrupt_manifest = False

    def read_file(self, path):
        if path not in self.files:
            raise MissingFile(path)
        return iter([self.files[path]])

    def iterdir(self, prefix):
        return [
            SimpleNamespace(path=path, size=len(value))
            for path, value in self.files.items()
            if path.startswith(prefix)
        ]

    @contextmanager
    def batch_upload(self, force=False):
        queued = []

        def put_file(local, remote):
            data = (
                local.getvalue()
                if isinstance(local, io.BytesIO)
                else Path(local).read_bytes()
            )
            queued.append((remote, data))

        yield SimpleNamespace(put_file=put_file)
        for remote, data in queued:
            if remote.startswith("/.rcr-sync/"):
                if self.interrupt_manifest:
                    self.interrupt_manifest = False
                    raise RuntimeError("interrupted after data upload")
            else:
                assert not force and remote not in self.files
                self.data_uploads.append(remote)
            self.files[remote] = data


def test_sync_skips_verified_files_and_refuses_changed_data(tmp_path):
    path = tmp_path / "index.pt"
    path.write_bytes(b"cache")
    volume = Volume()
    files = local_files(tmp_path)
    assert sync(volume, files, "/cache", missing_error=MissingFile) == {
        "uploaded": 1,
        "skipped": 0,
    }
    assert sync(volume, files, "/cache", missing_error=MissingFile) == {
        "uploaded": 0,
        "skipped": 1,
    }
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="different content"):
        sync(volume, files, "/cache", missing_error=MissingFile)
    assert volume.files["/cache/index.pt"] == b"cache"
    assert volume.data_uploads == ["/cache/index.pt"]


def test_interrupted_upload_reuses_unrecorded_existing_bytes(tmp_path):
    (tmp_path / "index.pt").write_bytes(b"cache")
    volume = Volume()
    volume.interrupt_manifest = True
    files = local_files(tmp_path)
    with pytest.raises(RuntimeError, match="interrupted"):
        sync(volume, files, "/cache", missing_error=MissingFile)
    assert sync(volume, files, "/cache", missing_error=MissingFile) == {
        "uploaded": 0,
        "skipped": 1,
    }
    assert volume.data_uploads == ["/cache/index.pt"]


def test_upload_plan_follows_image_links_and_rejects_unfinished_cache(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "one.jpg").write_bytes(b"image")
    (images / "._one.jpg").write_bytes(b"metadata")
    source = tmp_path / "source"
    source.mkdir()
    (source / "train").symlink_to(images, target_is_directory=True)
    assert list(local_files(source)) == ["train/one.jpg"]
    (source / ".building").write_text("unfinished")
    with pytest.raises(ValueError, match="finish the cache"):
        local_files(source)


def _gradient_probe():
    model = nn.Module()
    model.grounding = nn.Module()
    model.grounding.binding = nn.Linear(2, 2)
    model.composition = nn.Linear(2, 2)
    model.binding_log_scale = nn.Parameter(torch.ones(()), requires_grad=False)
    text = nn.Module()
    text.backbone = nn.Linear(2, 2).requires_grad_(False)
    text.proj = nn.Linear(2, 2)
    for module in (model.grounding.binding, text.proj):
        for parameter in module.parameters():
            parameter.grad = torch.zeros_like(parameter)
    return model, text, {"grounding_weight": 1.0, "fine_weight": 0.0}


def test_gradient_diagnostics_accepts_zero_inactive_and_frozen_parameters():
    model, text, weights = _gradient_probe()
    result = gradient_diagnostics(model, text, weights)
    assert result["ok"] and result["finite_norm_l2"] == 0
    rows = {row["name"]: row for row in result["parameters"]}
    assert rows["model.composition.weight"]["state"] == "none"
    assert not rows["model.composition.weight"]["expected_active"]
    assert rows["text.proj.weight"]["state"] == "zero"
    assert rows["text.backbone.weight"]["state"] == "frozen"
    assert rows["model.binding_log_scale"]["state"] == "frozen"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_gradient_diagnostics_rejects_nonfinite_text_projection(value):
    model, text, weights = _gradient_probe()
    text.proj.weight.grad[0, 0] = value
    result = gradient_diagnostics(model, text, weights)
    assert not result["ok"]
    assert result["nonfinite_parameters"] == ["text.proj.weight"]
    row = next(r for r in result["parameters"] if r["name"] == "text.proj.weight")
    assert row["norm_l2"] is None
    assert row["nan_elements"] + row["inf_elements"] == 1


def test_gradient_diagnostics_rejects_nonfinite_in_an_inactive_branch():
    model, text, weights = _gradient_probe()
    model.composition.weight.grad = torch.full_like(
        model.composition.weight, float("nan")
    )
    result = gradient_diagnostics(model, text, weights)
    assert not result["ok"]
    assert "model.composition.weight" in result["nonfinite_parameters"]


def test_gradient_diagnostics_checks_active_module_connectivity():
    model, text, weights = _gradient_probe()
    text.proj.zero_grad(set_to_none=True)
    result = gradient_diagnostics(model, text, weights)
    assert not result["ok"] and "text.proj" in result["missing_active_modules"]
    for parameter in text.proj.parameters():
        parameter.grad = torch.ones_like(parameter)
    result = gradient_diagnostics(model, text, {**weights, "fine_weight": 1.0})
    assert not result["ok"] and "model.composition" in result["missing_active_modules"]


def test_gradient_diagnostics_does_not_overflow_finite_float32_norms():
    model, text, weights = _gradient_probe()
    model.grounding.binding.weight.grad.fill_(1e30)
    result = gradient_diagnostics(model, text, weights)
    assert result["ok"] and result["finite_norm_l2"] > 1e30
    assert torch.isfinite(torch.tensor(result["finite_norm_l2"], dtype=torch.float64))


@pytest.mark.parametrize("warmup", [True, False])
def test_gradient_diagnostics_matches_rcr_phase_graph(warmup):
    from rcr.proposed.batch import build_batch
    from rcr.proposed.losses import compute_loss, loss_settings
    from rcr.proposed.nn.encoders import TextEncoder
    from rcr.proposed.nn.model import RCRModel
    from tests.helpers import TextBackbone, TinyCache, Tokenizer, _sample

    torch.manual_seed(31)
    cache = TinyCache()
    text = TextEncoder(TextBackbone(), dim=8)
    model = RCRModel(
        dim=8,
        identity_dim=6,
        state_dim=4,
        num_heads=2,
        fine_matching={"identity_threshold": -1.0},
        native_input_dim=cache.native.dim,
        shared_binding=True,
    )
    if not warmup:
        model.split_reasoning_binding()
    weights = loss_settings({"context_weight": 0.0 if warmup else 1.0})
    batch = build_batch(
        [_sample("train", "q", "a")],
        [["a", "n", "va"]],
        cache,
        Tokenizer(),
        text,
        "cpu",
        supervision=SimpleNamespace(
            load_ids=lambda ids, width: [["p1"] * width for _ in ids]
        ),
        identity_image_ids=[{"a", "n"}],
        fafa_pooling=None if warmup else "subject_mean",
        load_target_context=not warmup,
        load_weak_grounding=False,
    )
    loss, parts = compute_loss(model, batch, cache.patch_hw, tau_bg=-2.0, **weights)
    loss.backward()
    result = gradient_diagnostics(
        model, text, weights, matched_context=bool(parts["context_active_fraction"] > 0)
    )
    assert result["ok"], result["missing_active_modules"]
    assert not result["nonfinite_parameters"]
    assert all(parameter.grad is None for parameter in text.backbone.parameters())
    assert (
        all(parameter.grad is None for parameter in model.composition.parameters())
        == warmup
    )


def test_failed_smoke_persists_diagnostics(tmp_path, monkeypatch):
    import json
    import sys

    from tools import modal_runtime

    path = tmp_path / "smoke.json"
    archive = tmp_path / "job" / "smoke.json"
    monkeypatch.setenv("RCR_MODAL_SMOKE_REPORT_ARCHIVE", str(archive))

    def failed(_cfg, *, report, publish):
        report.update(
            phase="warmup",
            batches=[{"loss": 1.0, "bad_parameter": "model.grounding.score.weight"}],
        )
        publish()
        raise FloatingPointError("diagnostic failure")

    monkeypatch.setattr(modal_runtime, "smoke", failed)
    monkeypatch.setattr(
        sys, "argv", ["modal_runtime.py", "smoke", "--report", str(path)]
    )
    with pytest.raises(FloatingPointError, match="diagnostic failure"):
        modal_runtime.main()
    result = json.loads(path.read_text())
    assert not result["ok"] and result["phase"] == "warmup"
    assert result["batches"][0]["bad_parameter"] == "model.grounding.score.weight"
    assert result["error"]["type"] == "FloatingPointError"
    assert json.loads(archive.read_text()) == result


def test_successful_smoke_persists_final_report_to_job_archive(tmp_path, monkeypatch):
    import json
    import sys

    from tools import modal_runtime

    path = tmp_path / "smoke.json"
    archive = tmp_path / "job" / "smoke.json"
    monkeypatch.setenv("RCR_MODAL_SMOKE_REPORT_ARCHIVE", str(archive))

    def successful(_cfg, *, report, publish):
        report.update(
            ok=True,
            phase="complete",
            peak_cuda_bytes=1,
            peak_reserved_cuda_bytes=2,
            final_grad_scaler={"scale": 32768.0},
            validation_probe={"queries": 1},
        )
        return report

    monkeypatch.setattr(modal_runtime, "smoke", successful)
    monkeypatch.setattr(
        sys, "argv", ["modal_runtime.py", "smoke", "--report", str(path)]
    )
    modal_runtime.main()
    result = json.loads(path.read_text())
    assert result["ok"] and result["phase"] == "complete"
    assert json.loads(archive.read_text()) == result


def test_amp_backoff_skips_parameter_update_and_uses_scaler_policy():
    parameter = nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    counter = {"steps": 0}

    def record_step(_optimizer, _args, _kwargs):
        counter["steps"] += 1

    optimizer.register_step_post_hook(record_step)
    parameter.grad = torch.tensor(float("inf"))

    class Scaler:
        scale = 65536.0

        def is_enabled(self):
            return True

        def get_scale(self):
            return self.scale

        def step(self, opt):
            if all(
                torch.isfinite(p.grad).all()
                for group in opt.param_groups
                for p in group["params"]
            ):
                opt.step()

        def update(self):
            self.scale *= 0.5

    result = skip_smoke_overflow(Scaler(), optimizer, counter)
    assert result["optimizer_step_skipped"]
    assert result["scale_before"] == 65536 and result["scale_after"] == 32768
    assert counter["steps"] == 0 and float(parameter) == 2.0
    assert torch.isinf(parameter.grad)


def test_amp_backoff_rejects_an_optimizer_that_was_not_skipped():
    parameter = nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    counter = {"steps": 0}

    class InvalidScaler:
        def is_enabled(self):
            return True

        def get_scale(self):
            return 65536.0

        def step(self, _optimizer):
            counter["steps"] += 1

        def update(self):
            pass

    with pytest.raises(RuntimeError, match="did not skip"):
        skip_smoke_overflow(InvalidScaler(), optimizer, counter)
