"""Main-only per-seed workflow authorization and immutable shared assets."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rcr.common.config import load_config, save_config
from rcr.common.protocol import seed_config


@pytest.mark.parametrize("seed", [0, 7, 21])
def test_seed_driver_orders_training_lock_and_TEST(tmp_path, seed):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/whoweave.yaml")
    path = tmp_path / "config.yaml"
    save_config(path, cfg)
    recorder = tmp_path / "python"
    recorder.write_text(
        f"#!{sys.executable}\n"
        + """import json, os, sys
if sys.argv[1] == '-c':
    code = sys.argv[2]
    sys.argv = ['-c', *sys.argv[3:]]
    exec(code)
else:
    with open(os.environ['FLOW_LOG'], 'a') as out:
        row = {'args': sys.argv[1:], 'gate': os.environ.get('WHOWEAVE_TEST_GATE')}
        out.write(json.dumps(row) + '\\n')
"""
    )
    recorder.chmod(0o755)
    log = tmp_path / "flow.jsonl"
    env = {
        **os.environ,
        "PYTHON": str(recorder),
        "CONFIG": str(path),
        "FLOW_LOG": str(log),
        "ALLOW_TEST": "1",
    }
    subprocess.run(
        ["bash", str(root / "scripts/whoweave.bash"), "seed", str(seed)],
        env=env,
        check=True,
    )
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    names = [r["args"][1] for r in rows]
    assert names == [
        "register-seed",
        "prepare-assets",
        "build-features",
        "train-grounding",
        "train-coarse",
        "fit-evidence",
        "build-evidence",
        "train-role-reader",
        "train-position-reader",
        "train-reranker",
        "train-role-term",
        "evaluate-reranker",
        "lock-seed",
        "verify-official",
        "extend-test-features",
        "predict-grounding",
        "build-evidence",
        "evaluate-reranker",
    ]
    assert all(r["gate"] is None for r in rows[:13])
    assert all(r["gate"] == "test" for r in rows[13:])
    assert all(
        "--seed" not in r["args"]
        or r["args"][r["args"].index("--seed") + 1] == str(seed)
        for r in rows
    )
    assert not any(
        "ablation=" in value and value != "ablation=null"
        for r in rows
        for value in r["args"]
    )
    log.unlink()
    subprocess.run(
        ["bash", str(root / "scripts/whoweave.bash"), "seeds-report"],
        env=env,
        check=True,
    )
    assert json.loads(log.read_text())["args"][1] == "seeds-report"
    log.unlink()
    env["ALLOW_TEST"] = "0"
    stopped = subprocess.run(
        ["bash", str(root / "scripts/whoweave.bash"), "seed", str(seed)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert stopped.returncode == 2
    assert "TEST requires" in stopped.stderr
    assert [json.loads(line)["args"][1] for line in log.read_text().splitlines()][
        -1
    ] == "lock-seed"


def test_campaign_rejects_changed_source_config_and_is_seed_order_independent(
    tmp_path, monkeypatch
):
    from rcr.common import campaign

    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["output_root"] = str(tmp_path / "runs")
    cfg["runtime"]["device"] = "cpu"
    cfg["runtime"]["environment_lock"] = None
    for seed in (21, 0, 7, 0):
        campaign.register_seed(seed_config(cfg, seed))
    before = campaign.campaign_path(cfg).read_bytes()
    changed = seed_config(cfg, 7)
    changed["role_reader"]["lr"] *= 2
    with pytest.raises(ValueError, match="changed"):
        campaign.register_seed(changed)
    monkeypatch.setattr(campaign, "source_digest", lambda: "altered")
    with pytest.raises(ValueError, match="changed"):
        campaign.register_seed(seed_config(cfg, 7))
    assert campaign.campaign_path(cfg).read_bytes() == before


def test_read_only_feature_and_supervision_paths_are_not_written(
    cached_workflow, monkeypatch
):
    from conftest import protected_tree_snapshot

    from rcr.whoweave.coarse.supervision import prepare_train_supervision
    from rcr.whoweave.features import build

    cfg = cached_workflow
    prepare_train_supervision(cfg)
    roots = [Path(cfg["data"][key]) for key in build.CACHE_KEYS] + [
        Path(cfg["supervision"]["cache_path"]).parent
    ]
    before = protected_tree_snapshot(roots)
    cfg["runtime"]["shared_features_read_only"] = True

    def never(*a, **kw):
        pytest.fail("read-only source extraction/publication attempted")

    for name in (
        "build_crop_cache",
        "build_detection_cache",
        "_prepare_scene",
        "build_pooled_text_cache",
        "record_artifact",
    ):
        monkeypatch.setattr(build, name, never)
    build.prepare_encoders(cfg)
    build.build_feature_caches(cfg)
    prepare_train_supervision(cfg)
    assert protected_tree_snapshot(roots) == before


def test_read_only_missing_text_fails_without_building(cached_workflow, monkeypatch):
    from rcr.whoweave.features.build import build_feature_caches
    from rcr.whoweave.features.encoders import PooledTextCache

    cfg = cached_workflow
    cfg["runtime"]["shared_features_read_only"] = True
    monkeypatch.setattr(PooledTextCache, "missing", lambda self, texts: list(texts))
    with pytest.raises(ValueError, match="read-only feature cache lacks public text"):
        build_feature_caches(cfg)


def test_main_seed_lock_retains_official_namespace_guard(tmp_path):
    from rcr.common.campaign import lock_seed, verify_seed

    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"].update(
        seed=0,
        output_root=str(tmp_path / "reproduction/runs"),
        results_root=str(tmp_path / "reproduction/results"),
    )
    cfg["runtime"]["device"] = "cpu"
    cfg["runtime"]["environment_lock"] = None
    for action in (lock_seed, verify_seed):
        with pytest.raises(ValueError, match="official output/results roots"):
            action(seed_config(cfg, 0))
