"""Verify preregistration does not commit unrelated shared workspace changes."""

import subprocess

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
