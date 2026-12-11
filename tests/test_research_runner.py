"""Verify preregistration does not commit unrelated shared workspace changes."""

import json
import subprocess

import pytest

from tools import research_runner as runner


def test_preregistration_preserves_unrelated_staged_work(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Research test")
    git("config", "user.email", "research@example.invalid")
    (tmp_path / "unrelated.txt").write_text("existing work\n")
    git("add", "unrelated.txt")
    folder = tmp_path / "runs" / "pilot"
    folder.mkdir(parents=True)
    (folder / "protocol.md").write_text("Locked hypothesis\n")
    (folder / "pilot.py").write_text("pass\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    commit = runner.preregister(folder)
    assert git("show", "--pretty=format:", "--name-only", commit).splitlines() == [
        "runs/pilot/pilot.py", "runs/pilot/protocol.md"
    ]
    assert git("diff", "--cached", "--name-only") == "unrelated.txt"
    assert runner.preregister(folder) == commit


def test_runner_rejects_receipt_for_different_staged_inputs(tmp_path, monkeypatch):
    folder = tmp_path / "runs" / "pilot"
    folder.mkdir(parents=True)
    (folder / "protocol.md").write_text("Locked test\n")
    (folder / "pilot.py").write_text("pass\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "preregister", lambda _: "commit")
    monkeypatch.setattr(runner, "stage_train_inputs", lambda: ("/cache", {"train": "sha"}))

    def remote(command, **kwargs):
        if "owned = False" in command:
            return b'unowned\n{"run_id":"previous","exit_code":0}\n'
        return b""

    monkeypatch.setattr(runner, "remote", remote)
    with pytest.raises(ValueError, match="does not belong"):
        runner.run(folder)
    record = json.loads((folder / "runner-inputs.json").read_text())
    assert record["remote_dir"].endswith(record["run_id"][:24])
    assert not (folder / "remote-receipt.json").exists()

    (folder / "pilot.py").write_text("print('changed')\n")
    with pytest.raises(ValueError, match="different or unbound inputs"):
        runner.run(folder)
