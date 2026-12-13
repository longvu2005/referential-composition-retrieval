"""Fail-closed checks for the source-only anonymous builder."""

import json
from pathlib import Path

import pytest

from tools.review_bundle import build, problems, scan_tree


@pytest.mark.parametrize(
    "text",
    [
        "/Users/alice/private",
        "/Volumes/disk/private",
        "TODO unfinished",
        "alice@example.org",
        "https://github.com/private-owner/repo",
        "sk-" + "x" * 25,
    ],
)
def test_anonymous_scanner_rejects_identity_or_secret(text):
    assert problems(text)


def test_allowlist_excludes_every_unlisted_file_and_derives_environment(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "README.md").write_text("# Anonymous review\n")
    (source / "secret.env").write_text("not allowed")
    allow = tmp_path / "allow.json"
    allow.write_text(json.dumps({"files": ["README.md"]}))
    output = tmp_path / "bundle"
    assert build(output, source=source, allowlist=allow)["status"] == "PASS"
    assert not (output / "secret.env").exists()
    assert not (output / ".git").exists()
    assert scan_tree(output)["status"] == "PASS"
    (output / "README.md").write_text("# Changed anonymously\n")
    assert any(
        "bundle SHA differs or missing" in row["issues"]
        for row in scan_tree(output)["failures"]
    )
    with pytest.raises(FileExistsError):
        build(output, source=source, allowlist=allow)
    allow.write_text(json.dumps({"files": ["../secret.env"]}))
    with pytest.raises(ValueError, match="unsafe"):
        build(tmp_path / "unsafe", source=source, allowlist=allow)


def test_scan_metadata_and_broken_links(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"nested": {"path": "/home/alice/secret"}})
    )
    (tmp_path / "README.md").write_text(
        "# Present\n[missing](missing.md)\n[fragment](#absent)\n"
    )
    report = scan_tree(tmp_path)
    assert report["counts"]["metadata_files"] == 1
    assert report["status"] == "FAIL" and len(report["failures"]) == 2
    assert any("broken local fragment" in row["issues"] for row in report["failures"])
    (tmp_path / "config.yaml").write_text("wandb:\n  entity: private-account\n")
    report = scan_tree(tmp_path)
    assert any("private metadata field" in row["issues"] for row in report["failures"])


def test_official_environment_is_projected_without_changing_pins():
    from tools.review_bundle import transformed

    path = Path("requirements/whoweave-environment.json")
    original = json.loads(path.read_bytes())
    derived = json.loads(transformed(str(path), path.read_bytes()))
    assert derived["packages"] == original["packages"]
    assert derived["gpu"] == original["gpu"]
    assert "files" not in derived["source"]
    assert derived["source"]["original_sha256"]
