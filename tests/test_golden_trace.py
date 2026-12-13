"""The audit comparator must expose small, early divergences and damaged dumps."""

import json
import shutil

import pytest
import torch

from rcr.common.io import sha256_file
from tools.audit.golden_trace import FORMAT, Recorder, compare, main


def test_compare_first_stage_bitwise_and_final_rank_changes(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    (left / "manifest.json").write_text(
        json.dumps({"format": FORMAT, "arms": ["main"]})
    )
    trace = Recorder(left / "main", {})
    trace.record("first-gradient", {"weight": torch.tensor([0.0, 1.0])})
    trace.record("trained-scores", {"scores": torch.tensor([[1.0, 2.0]])})
    trace.close()
    shutil.copytree(left, right)
    assert main(["compare", str(left), str(right)]) == 0
    stages_path = right / "main/stages.json"
    stages = json.loads(stages_path.read_text())
    for index, tensor in (
        (0, torch.tensor([-0.0, 1.0])),
        (1, torch.tensor([[3.0, 2.0]])),
    ):
        path = right / "main" / stages[index]["file"]
        values = torch.load(path, weights_only=True)
        key = "/values/weight" if index == 0 else "/values/scores"
        values[key] = tensor
        torch.save(values, path)
        stages[index]["sha256"] = sha256_file(path)
    stages_path.write_text(json.dumps(stages))
    result = compare(left, right)["main"]
    assert result["first"] == {
        "stage": "first-gradient",
        "key": "/values/weight",
        "bitwise": False,
        "max_abs": 0.0,
        "max_rel": 0.0,
    }
    assert result["final"]["max_abs"] == 2.0
    assert result["final"]["max_rel"] == pytest.approx(2 / 3)
    assert result["final"]["rank_changed_queries"] == 1
    assert main(["compare", str(left), str(right)]) == 1


def test_compare_refuses_corrupt_stage(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"format": FORMAT, "arms": ["main"]})
    )
    trace = Recorder(tmp_path / "main", {})
    trace.record("trained-scores", {"scores": torch.tensor([[1.0]])})
    trace.close()
    (tmp_path / "main/0000.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="corrupt trace stage"):
        compare(tmp_path, tmp_path)


def test_historical_policy_keys_on_complete_recording_runtime(monkeypatch):
    import golden_runtime

    recorded = {"runtime": {"os": "recorded", "threads": 2}}
    golden = {"initial_scores": torch.ones(2), "trained_scores": torch.ones(2)}
    monkeypatch.setattr(golden_runtime, "runtime_key", lambda: recorded["runtime"])
    assert golden_runtime.compare_historical(golden, golden, recorded)
    changed = {**golden, "trained_scores": torch.zeros(2)}
    with pytest.raises(AssertionError, match="trained_scores"):
        golden_runtime.compare_historical(changed, golden, recorded)
    for field, value in (("os", "Linux"), ("threads", 1)):
        monkeypatch.setattr(
            golden_runtime,
            "runtime_key",
            lambda field=field, value=value: {**recorded["runtime"], field: value},
        )
        assert not golden_runtime.compare_historical(changed, golden, recorded)
        with pytest.raises(AssertionError, match="initial_scores"):
            golden_runtime.compare_historical(
                {**changed, "initial_scores": torch.zeros(2)}, golden, recorded
            )
