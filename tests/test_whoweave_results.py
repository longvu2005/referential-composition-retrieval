"""Synthetic release artifacts: aggregation, immutability and TEST authorization."""

import hashlib
import json
import shutil

import numpy as np
import pytest

from rcr.common.config import load_config
from rcr.common.protocol import test_gate_record as gate_record
from rcr.whoweave import scorer_schema
from rcr.whoweave.rerank.results import (
    aggregate_results,
    fit_seed_directory,
    metric_values,
    paired_delta,
    seed_statistics,
    write_bundle,
)


def _query(seed=0, shift=0.0, split="val"):
    ap = np.array([0.11, 0.32, 0.53, 0.74]) + seed / 100 + shift
    return {
        "split": np.array(split),
        "sample_ids": np.array(["a", "b", "c", "d"]),
        "case_types": np.array(["INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL"]),
        "album_components": np.array(["album-a", "album-a", "album-b", "album-c"]),
        "full_ap": ap,
        "id_filtered_full_ap": ap + 0.1,
        "id_r1": np.ones(4),
        "full_r1": np.array([0.0, 1.0, 0.0, 1.0]),
        "initial_full_ap": np.full(4, 0.1),
        "initial_id_filtered_full_ap": np.full(4, 0.2),
        "initial_id_r1": np.ones(4),
        "reassigned_full_ap": ap - 0.05,
        "membership_swap_full_ap": ap - 0.1,
    }


def _cohort(root, *, ablation=None, split="val", shift=0.0):
    for seed in (0, 7, 21):
        query = _query(seed, shift, split)
        manifest = {
            "created_at": "2026-12-12T00:00:00+00:00",
            "format": "whoweave-evaluation-5",
            "shortlist_size": 500,
            "scorer_schema": scorer_schema(
                {**load_config("configs/whoweave.yaml"), "ablation": ablation}
            ),
            "config_digest": hashlib.sha256(f"cfg-{ablation}".encode()).hexdigest(),
            "comparison_config_digest": "common-scoring",
            "data_snapshot": {"md5": "md5", "sha256": "data"},
            "membership_sha256": "a" * 64,
            "coarse_checkpoint_sha256": {"0": "b" * 64},
            "reranker_checkpoint_sha256": f"rerank-{ablation}-{seed}",
            "evidence_fingerprint": {
                "candidate_banks": "bank",
                "condition_sentences": "views",
            },
            "source_digest": "source",
            "gallery_ids_sha256": "c" * 64,
            "runtime": {"torch": "2.5.1", "cuda": None, "gpu": None},
            "deterministic": True,
            "seeds": {"fit": [0, 7, 21], "coarse": [0, 21]},
            "fit_seed": seed,
            "expected_fit_seeds": [0, 7, 21],
            "split": split,
            "ablation": ablation,
            "test_gate": {
                "allow_test": True,
                "driver": "scripts/whoweave.bash",
                "stage": "test",
            }
            if split == "test"
            else None,
        }
        write_bundle(
            fit_seed_directory(root, ablation, split, seed),
            {"metrics": metric_values(query, query["case_types"])},
            query,
            manifest,
        )


def test_fit_seed_mean_and_sample_std(tmp_path):
    _cohort(tmp_path)
    summary = aggregate_results(tmp_path)
    row = summary["rows"][0]["metrics"]["full_map"]
    expected = [
        metric_values(_query(s), _query(s)["case_types"])["full_map"]
        for s in (0, 7, 21)
    ]
    assert row == {
        "mean": np.mean(expected),
        "std": np.std(expected, ddof=1),
        "num_fit_seeds": 3,
    }
    assert seed_statistics([{"metric": 3.0}])["metric"]["std"] is None
    assert {"summary.md", "summary.csv", "summary.json"} <= {
        p.name for p in tmp_path.iterdir()
    }
    assert "Relational Full-mAP" in (tmp_path / "summary.md").read_text()
    assert any(r["configuration"] == "Initial retrieval" for r in summary["rows"])


@pytest.mark.parametrize(
    "field",
    [
        "config_digest",
        "data_snapshot",
        "membership_sha256",
        "coarse_checkpoint_sha256",
        "evidence_fingerprint",
        "source_digest",
    ],
)
def test_aggregation_refuses_mixed_manifests(tmp_path, field):
    _cohort(tmp_path)
    path = tmp_path / "val" / "seed-7" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = "different"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=f"disagree on {field}"):
        aggregate_results(tmp_path)


@pytest.mark.parametrize(
    "defect",
    ["missing", "duplicate", "expected_duplicate", "orphan", "tampered", "test_gate"],
)
def test_aggregation_refuses_incomplete_or_unauthorized_results(tmp_path, defect):
    split = "test" if defect == "test_gate" else "val"
    _cohort(tmp_path, split=split)
    directory = tmp_path / split / "seed-7"
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    if defect == "missing":

        def ignore_missing(function, path, error):
            if not isinstance(error[1], FileNotFoundError):
                raise error[1]

        shutil.rmtree(directory, onerror=ignore_missing)
    elif defect == "orphan":
        path.unlink()
    elif defect == "tampered":
        (directory / "metrics.json").write_text("{}")
    else:
        if defect == "duplicate":
            manifest["fit_seed"] = 0
        elif defect == "expected_duplicate":
            manifest["expected_fit_seeds"] = [0, 7, 7]
        else:
            manifest["test_gate"] = None
        path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, PermissionError)):
        aggregate_results(tmp_path)


def test_paired_delta_bootstrap_is_deterministic_and_aligns_queries(tmp_path):
    _cohort(tmp_path)
    _cohort(tmp_path, ablation="without-apsi", shift=-0.03)
    first = aggregate_results(tmp_path)
    before = (tmp_path / "summary.md").read_bytes()
    assert aggregate_results(tmp_path) == first
    assert (tmp_path / "summary.md").read_bytes() == before
    delta = next(r for r in first["rows"] if r["row_type"] == "delta_vs_main")
    assert delta["delta"]["Full-mAP"] == [-3.0, -3.0, -3.0]
    base = [_query(s) for s in (0, 7, 21)]
    other = [_query(s, -0.02) for s in (0, 7, 21)]
    other[0] = {k: v[::-1] if v.ndim else v for k, v in other[0].items()}
    assert paired_delta(base, other)["Full-mAP"] == [-2.0, -2.0, -2.0]
    # Nonconstant differences exercise the actual bootstrap quantiles.
    other[0]["full_ap"] += np.array([0.0, 0.1, -0.2, 0.3])
    assert paired_delta(base, other) == paired_delta(base, other)


def test_bundle_retries_preserve_bytes_and_refuse_changed_inputs(tmp_path):
    manifest = {"created_at": "original", "data_snapshot": "data"}
    write_bundle(tmp_path, {"x": 1}, {"x": np.array([0.1])}, manifest)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    write_bundle(
        tmp_path, {"x": 1}, {"x": np.array([0.1])}, {**manifest, "created_at": "later"}
    )
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(FileExistsError, match="manifest differs"):
        write_bundle(tmp_path, {"x": 2}, {"x": np.array([0.1])}, manifest)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_ablation_requires_main_and_same_evidence(tmp_path):
    _cohort(tmp_path, ablation="without-apsi")
    with pytest.raises(ValueError, match="main-model seeds missing"):
        aggregate_results(tmp_path)
    _cohort(tmp_path)
    for path in (tmp_path / "ablations").rglob("manifest.json"):
        manifest = json.loads(path.read_text())
        manifest["evidence_fingerprint"]["condition_sentences"] = "different"
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="evidence_fingerprint.condition_sentences"):
        aggregate_results(tmp_path)


def test_test_gate_requires_both_environment_records(monkeypatch):
    monkeypatch.delenv("ALLOW_TEST", raising=False)
    monkeypatch.delenv("WHOWEAVE_TEST_GATE", raising=False)
    with pytest.raises(PermissionError, match="ALLOW_TEST=1 bash"):
        gate_record()
    monkeypatch.setenv("ALLOW_TEST", "1")
    with pytest.raises(PermissionError):
        gate_record()
    monkeypatch.setenv("WHOWEAVE_TEST_GATE", "test")
    assert gate_record()["stage"] == "test"


def test_val_test_require_identical_selected_pipeline(tmp_path):
    _cohort(tmp_path)
    _cohort(tmp_path, split="test")
    aggregate_results(tmp_path)
    path = tmp_path / "test/seed-7/manifest.json"
    saved = json.loads(path.read_text())
    saved["reranker_checkpoint_sha256"] = "different-selected-model"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="VAL/TEST selected checkpoint differs"):
        aggregate_results(tmp_path)


@pytest.mark.parametrize("arm", ["unary-position", "sentence-free-position"])
def test_only_position_replacement_may_change_position_artifact(tmp_path, arm):
    import copy

    from rcr.whoweave.rerank.results import _same_pipeline

    _cohort(tmp_path)
    main = json.loads((tmp_path / "val/seed-0/manifest.json").read_text())
    main["evidence_fingerprint"]["position_reader"] = "main-position"
    other = copy.deepcopy(main)
    other["ablation"] = arm
    other["evidence_fingerprint"]["position_reader"] = "local-position"
    _same_pipeline(main, other, same_split=True)
    _same_pipeline(other, main, same_split=True)
    tampered = copy.deepcopy(other)
    tampered["evidence_fingerprint"]["position_reader"] = "wrong-local-position"
    with pytest.raises(ValueError, match="position_reader"):
        _same_pipeline(other, tampered, same_split=True)
    tampered = copy.deepcopy(other)
    tampered["ablation"] = "without-role-term"
    with pytest.raises(ValueError, match="position_reader"):
        _same_pipeline(main, tampered, same_split=True)
    other["evidence_fingerprint"]["condition_sentences"] = "changed"
    with pytest.raises(ValueError, match="condition_sentences"):
        _same_pipeline(main, other, same_split=True)
