"""Tracking stays local in tests; a hostile SDK stub exercises RNG isolation."""

import csv
import json
import random
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rcr.common.config import load_config, override_config, validate_config
from rcr.common.provenance import config_digest
from rcr.common.runtime import rng_state, seed_everything
from rcr.common.torch_io import tensor_digest
from rcr.common.tracking import (
    Tracker,
    authenticated,
    gpu_metrics,
    track_evaluation_summary,
)


def _consume_rng():
    random.random()
    np.random.rand()
    torch.rand(3)


class PoisonDict(dict):
    def update(self, *args, **kwargs):
        _consume_rng()
        kwargs.pop("allow_val_change", None)
        super().update(*args, **kwargs)


class Stub:
    def __init__(self):
        self.runs = []

    def init(self, **settings):
        _consume_rng()
        run = SimpleNamespace(
            settings=settings,
            logs=[],
            axes={},
            summary=PoisonDict(),
            config=PoisonDict(),
            finished=False,
        )

        def define_metric(name, **kwargs):
            _consume_rng()
            run.axes[name] = kwargs.get("step_metric")

        def log(values, *, step):
            _consume_rng()
            run.logs.append((step, deepcopy(values)))

        def finish():
            _consume_rng()
            run.finished = True

        run.define_metric, run.log, run.finish = define_metric, log, finish
        self.runs.append(run)
        return run

    def Table(self, **kwargs):
        _consume_rng()
        return kwargs


def _cfg():
    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["seed"] = 7
    cfg["wandb"].update(enabled=True, mode="offline", log_every_steps=1)
    return cfg


@pytest.mark.parametrize("mode", ["disabled", "offline"])
def test_tiny_training_rng_weights_and_metrics_are_bit_identical(tmp_path, mode):
    def fit(enabled, folder):
        seed_everything(7)
        cfg = _cfg()
        cfg["wandb"].update(enabled=enabled, mode=mode)
        model = torch.nn.Sequential(
            torch.nn.Linear(3, 4), torch.nn.Dropout(0.3), torch.nn.Linear(4, 1)
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        losses = []
        with Tracker(cfg, folder, "rerank", backend=Stub()) as tracker:
            tracker.provenance({"upstream_sha256": "a" * 64})
            for epoch in range(1, 4):
                x = torch.randn(5, 3) + random.random() + np.random.rand()
                loss = model(x).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
                tracker.step(epoch, {"loss": losses[-1]})
                tracker.epoch(epoch, {"train/loss": losses[-1]})
            tracker.table("selection_table", [{"epoch": 3, "score": losses[-1]}])
            tracker.summary({"best_epoch": 3})
        return tensor_digest(
            (model.state_dict(), optimizer.state_dict(), rng_state())
        ), losses

    assert fit(False, tmp_path / "disabled") == fit(True, tmp_path / "enabled")


def test_grounding_actual_losses_and_tracking_are_neutral(tmp_path):
    from test_whoweave_protocol import _grounding_tiny

    from rcr.whoweave.grounding.train import fit_grounder

    settings, items, tokens = _grounding_tiny()
    plain = fit_grounder(items, settings, tokens, "cpu", seed=7)
    expected = tensor_digest((plain.state_dict(), rng_state()))
    stub = Stub()
    with Tracker(_cfg(), tmp_path, "grounding", backend=stub) as tracker:
        tracked = fit_grounder(items, settings, tokens, "cpu", seed=7, tracker=tracker)
    assert tensor_digest((tracked.state_dict(), rng_state())) == expected
    epoch = [v for _, v in stub.runs[0].logs if "full/epoch" in v][0]
    assert {
        "full/train/loss",
        "full/train/membership_ce",
        "full/train/count_nll",
        "full/train/contrast",
        "full/train/lr/group-0",
        "full/train/lr/group-1",
    } <= epoch.keys()
    assert epoch["full/train/loss"] == pytest.approx(
        sum(
            epoch[k]
            for k in (
                "full/train/membership_ce",
                "full/train/count_nll",
                "full/train/contrast",
            )
        ),
        abs=1e-6,
    )


def test_resume_replays_no_epochs_steps_or_tables_and_retains_id(tmp_path):
    cfg, stub = _cfg(), Stub()
    with Tracker(cfg, tmp_path, "grounding", backend=stub) as tracker:
        tracker.epoch(1, {"train/loss": 0.5}, namespace="fold-2")
        tracker.step(2, {"loss": 0.4}, namespace="fold-2")
        saved = tracker.state_dict()
    with Tracker(cfg, tmp_path, "grounding", backend=stub) as tracker:
        tracker.check_resume(saved)
        tracker.epoch(1, {"train/loss": 0.5}, namespace="fold-2")
        tracker.step(2, {"loss": 0.4}, namespace="fold-2")
        tracker.epoch(2, {"train/loss": 0.3}, namespace="fold-2")
        assert tracker.state_dict()["last_epoch"] == {"fold-2": 2}
    first, second = stub.runs
    assert first.settings["id"] == second.settings["id"] == saved["id"]
    assert second.settings["resume"] == "must"
    assert second.axes["fold-2/*"] == "fold-2/epoch"
    assert [v["fold-2/epoch"] for _, v in second.logs] == [2]
    assert first.settings["group"] == "whoweave-main"
    assert first.settings["job_type"] == "grounding"
    events = [
        json.loads(line)
        for line in (tmp_path / "tracking/scalars.jsonl").read_text().splitlines()
    ]
    assert len(events) == len({event["key"] for event in events}) == 3
    with (tmp_path / "tracking/scalars.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == sum(len(event["values"]) for event in events)


def test_sdk_failure_retains_local_values_and_rng_without_secrets(tmp_path):
    def broken(**kwargs):
        _consume_rng()
        raise RuntimeError("SECRET must never be rendered")

    before = tensor_digest(rng_state())
    with pytest.warns(RuntimeWarning, match="W&B unavailable") as caught:
        with Tracker(
            _cfg(), tmp_path, "coarse", backend=SimpleNamespace(init=broken)
        ) as tracker:
            tracker.epoch(1, {"train/loss": 2.0})
    assert tensor_digest(rng_state()) == before
    assert "SECRET" not in str(caught[0].message)
    assert "train/loss" in (tmp_path / "tracking/scalars.jsonl").read_text()


def test_torn_tail_and_csv_are_repaired_without_duplicate_delivery(tmp_path):
    cfg, stub = _cfg(), Stub()
    with Tracker(cfg, tmp_path, "coarse", backend=stub) as tracker:
        tracker.epoch(1, {"loss": 0.5})
    with (tmp_path / "tracking/scalars.jsonl").open("a") as handle:
        handle.write('{"key":')
    (tmp_path / "tracking/scalars.csv").write_text("interrupted CSV")
    with Tracker(cfg, tmp_path, "coarse", backend=stub) as tracker:
        tracker.epoch(1, {"loss": 0.5})
        tracker.epoch(2, {"loss": 0.4})
    assert len(stub.runs[1].logs) == 1
    assert len((tmp_path / "tracking/scalars.jsonl").read_text().splitlines()) == 2
    with (tmp_path / "tracking/scalars.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 4


def test_missing_registration_refuses_before_sdk_init(tmp_path):
    (tmp_path / "last.pt").write_bytes(b"checkpoint placeholder")
    stub = Stub()
    with pytest.raises(ValueError, match="original tracking"):
        Tracker(_cfg(), tmp_path, "rerank", backend=stub)
    assert stub.runs == []


def test_auto_authentication_checks_presence_only(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    # Stub the netrc parser: no credential is ever written by the test.
    import rcr.common.tracking as module

    monkeypatch.setattr(
        module.netrc, "netrc", lambda _: SimpleNamespace(authenticators=lambda _: None)
    )
    assert not authenticated()
    cfg, stub = _cfg(), Stub()
    cfg["wandb"]["mode"] = "auto"
    with Tracker(cfg, tmp_path / "off", "coarse", backend=stub):
        pass
    assert stub.runs[-1].settings["mode"] == "offline"
    monkeypatch.setattr(
        module.netrc,
        "netrc",
        lambda _: SimpleNamespace(
            authenticators=lambda _: ("user", None, "private-auth-sentinel")
        ),
    )
    assert authenticated()
    with Tracker(cfg, tmp_path / "on", "coarse", backend=stub):
        pass
    assert stub.runs[-1].settings["mode"] == "online"
    assert capsys.readouterr().out == ""
    assert all(
        "private-auth-sentinel" not in p.read_text() for p in tmp_path.rglob("*.json")
    )


def test_tracking_config_is_strict_and_scientifically_neutral():
    cfg = _cfg()
    changed = override_config(cfg, {"wandb.mode": "auto", "wandb.log_every_steps": 3})
    validate_config(changed)
    assert config_digest(changed) == config_digest(cfg)
    for change in (
        {"wandb.name": "old"},
        {"rerank.run_name": "old"},
        {"wandb.mode": "bad"},
        {"wandb.log_every_steps": 0},
    ):
        with pytest.raises(ValueError):
            validate_config(override_config(cfg, change))


def test_reranker_tracking_keeps_weights_metrics_and_rng(tmp_path):
    import test_whoweave
    from test_whoweave_protocol import _fit_stage

    from rcr.whoweave.ablation import load_reranker_evidence
    from rcr.whoweave.rerank import train as stage

    root = tmp_path / "inputs"
    root.mkdir()
    cfg = test_whoweave.config.__wrapped__(root)
    cfg["rerank"]["train"].update(epochs=2, validation_epochs=[1, 2])
    ev = load_reranker_evidence(cfg, ("train", "val"), "cpu")
    model, stats, history = _fit_stage(stage, cfg, ev, 0)
    expected = tensor_digest((model.state_dict(), stats, rng_state()))
    cfg["wandb"].update(enabled=True, mode="offline", log_every_steps=1)
    stub = Stub()
    with Tracker(cfg, tmp_path / "tracking", "rerank", backend=stub) as tracker:
        tracked, moments, records = _fit_stage(stage, cfg, ev, 0, tracker=tracker)
    assert tensor_digest((tracked.state_dict(), moments, rng_state())) == expected
    assert [r["loss"] for r in records] == [r["loss"] for r in history]
    vals = [v for _, v in stub.runs[0].logs if "val/full_map" in v]
    assert len(vals) == 2
    assert {
        "val/id_map",
        "val/id_filtered_full_map",
        "val/id_r1",
        "val/id_r5",
        "val/id_r10",
        "selection/mean_full_macro_map",
        "apsi/crop_share",
        "apsi/scene_share",
    } <= vals[0].keys()


def test_ownership_progress_resume_is_exact(tmp_path, monkeypatch):
    from rcr.whoweave.evidence import ownership as stage

    cfg = _cfg()
    cfg["evidence"]["ownership_fit"].update(
        steps=3, groups_per_step=1, binding_weight=0.2
    )

    class Tower(torch.nn.Module):
        def forward(self, ids, visibility=None):
            v = torch.ones_like(ids) if visibility is None else visibility
            return torch.nn.functional.normalize(
                torch.sin((ids * v).float() @ torch.arange(1.0, 9.0).reshape(4, 2)),
                dim=-1,
            )

    ids = torch.tensor([[2, 4, 5, 1], [3, 6, 5, 1]])
    mention = torch.tensor([[[1, 0, 0, 0], [0, 0, 1, 0]]] * 2).bool()
    content = torch.tensor([[1, 1, 1, 0]] * 2).bool()
    g = torch.Generator().manual_seed(3)
    rows = {
        "group": torch.tensor([0, 0, 1, 1]),
        "text": torch.tensor([0, 0, 1, 1]),
        "label": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "offset": torch.zeros(4),
        "people": torch.randn(4, 2, 3, 2, generator=g),
        "scene": torch.randn(4, 2, generator=g),
        "pairs": torch.randn(4, 3, 2, generator=g),
    }
    args = (cfg, Tower(), ids, mention, content, rows)
    reference = stage.fit_ownership_tensors(*args, device="cpu")
    expected_rng = tensor_digest(rng_state())
    output, stub = tmp_path / "progress.pt", Stub()
    save = stage.save_torch

    def interrupt(value, path):
        save(value, path)
        if value["steps"] == 1:
            raise InterruptedError

    with Tracker(cfg, tmp_path, "evidence", backend=stub) as tracker:
        with monkeypatch.context() as patch:
            patch.setattr(stage, "save_torch", interrupt)
            with pytest.raises(InterruptedError):
                stage.fit_ownership_tensors(
                    *args, device="cpu", tracker=tracker, output=output
                )
    with Tracker(cfg, tmp_path, "evidence", backend=stub) as tracker:
        resumed = stage.fit_ownership_tensors(
            *args, device="cpu", tracker=tracker, output=output
        )
    assert tensor_digest(resumed) == tensor_digest(reference)
    assert tensor_digest(rng_state()) == expected_rng
    assert [v["update"] for _, v in stub.runs[1].logs if "update" in v] == [2, 3]
    assert stub.runs[1].settings["resume"] == "must"


def test_completed_resume_recovers_selection_without_evaluation(tmp_path, monkeypatch):
    import test_whoweave
    from test_whoweave_protocol import _fit_stage

    from rcr.whoweave.ablation import load_reranker_evidence
    from rcr.whoweave.rerank import evaluate, train

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    cfg = test_whoweave.config.__wrapped__(inputs)
    cfg["rerank"]["train"].update(epochs=1, validation_epochs=[1])
    cfg["wandb"].update(enabled=True, mode="offline")
    output = tmp_path / "fit"
    output.mkdir()
    ev = load_reranker_evidence(cfg, ("train", "val"), "cpu")
    stub, save = Stub(), train.save_torch

    def interrupt(value, path):
        save(value, path)
        if path.name == "last.pt":
            raise InterruptedError

    with Tracker(cfg, output, "rerank", backend=stub) as tracker:
        with monkeypatch.context() as patch:
            patch.setattr(train, "save_torch", interrupt)
            with pytest.raises(InterruptedError):
                _fit_stage(
                    train, cfg, ev, 0, tracker=tracker, output=output, signature="fixed"
                )

    def forbidden(*args, **kwargs):
        raise AssertionError("completed resume must not evaluate")

    monkeypatch.setattr(evaluate, "score_shortlist", forbidden)
    with Tracker(cfg, output, "rerank", backend=stub) as tracker:
        _fit_stage(train, cfg, ev, 0, tracker=tracker, output=output, signature="fixed")
    assert stub.runs[1].summary["best_epoch"] == 1
    assert "best_checkpoint_sha256" in stub.runs[1].summary
    assert not any("epoch" in row for _, row in stub.runs[1].logs)
    assert sum("epoch" in row for run in stub.runs for _, row in run.logs) == 1


def test_evaluation_reads_saved_summary_exactly_once(tmp_path, monkeypatch):
    from test_whoweave_results import _cohort

    from rcr.whoweave.rerank.results import aggregate_results

    root = tmp_path / "results"
    _cohort(root)
    _cohort(root, split="test")
    summary = aggregate_results(root)
    cfg, stub = _cfg(), Stub()
    cfg["pipeline"]["output_root"] = str(tmp_path / "output")
    monkeypatch.setitem(__import__("sys").modules, "wandb", stub)
    track_evaluation_summary(cfg, root / "summary.json")
    track_evaluation_summary(cfg, root / "summary.json")
    assert [r.settings["job_type"] for r in stub.runs] == ["evaluation"] * 4
    assert not stub.runs[2].logs and not stub.runs[3].logs
    expected = summary["rows"][0]["metrics"]["full_map"]
    scalars = [
        v
        for _, v in stub.runs[0].logs
        if "val/WhoWeave/fit_seed_summary/full_map/mean" in v
    ][0]
    assert scalars["val/WhoWeave/fit_seed_summary/full_map/mean"] == expected["mean"]
    assert scalars["val/WhoWeave/fit_seed_summary/full_map/std"] == expected["std"]
    assert expected["num_fit_seeds"] == 3
    diagnostic = next(
        row
        for row in summary["rows"]
        if row["split"] == "val" and row["row_type"] == "binding_diagnostic"
    )
    name = (
        f"val/{diagnostic['configuration']}/binding_diagnostic/delta/Full-mAP/estimate"
    )
    recorded = next(row for _, row in stub.runs[0].logs if name in row)
    assert recorded[name] == diagnostic["delta"]["Full-mAP"][0]
    assert gpu_metrics("cpu") == {}


def test_repository_defaults_never_send_even_with_credentials(tmp_path, monkeypatch):
    cfg = load_config("configs/whoweave.yaml")
    assert cfg["wandb"]["enabled"] is False and cfg["wandb"]["mode"] == "disabled"
    monkeypatch.setenv("WANDB_API_KEY", "synthetic-credential-for-test")
    stub = Stub()
    with Tracker(cfg, tmp_path, "coarse", backend=stub) as tracker:
        tracker.epoch(1, {"train/loss": 1.0})
    assert not stub.runs
