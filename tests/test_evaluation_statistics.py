"""Independent reference calculations for album inference and reporting metrics."""

import numpy as np
import pytest
from test_whoweave_results import _cohort, _query

from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.statistics import album_bootstrap
from rcr.whoweave.rerank.results import paired_comparison


def test_cluster_bootstrap_matches_expanded_queries_and_macro_per_draw():
    cases = np.array([*CASE_TYPES, *CASE_TYPES, CASE_TYPES[0]])
    albums = np.array(["a", "a", "b", "b", "c", "d", "d", "e", "a"])
    delta = np.array([0.1, -0.2, 0.7, 0.4, -0.5, 0.3, 0.1, -0.1, 0.9])
    result = album_bootstrap(delta, cases, albums)
    # Independent expansion, retaining repeated copies of every sampled cluster.
    groups = sorted(set(albums))
    draws = np.random.default_rng(94).integers(len(groups), size=(8000, len(groups)))
    full, macro, by_case = [], [], {c: [] for c in CASE_TYPES}
    for draw in draws:
        ids = np.concatenate([np.flatnonzero(albums == groups[i]) for i in draw])
        full.append(delta[ids].mean())
        means = []
        for case in CASE_TYPES:
            use = ids[cases[ids] == case]
            if len(use):
                means.append(delta[use].mean())
                by_case[case].append(means[-1])
        if len(means) == 4:
            macro.append(np.mean(means))
    np.testing.assert_allclose(result["ci95"], 100 * np.quantile(full, [0.025, 0.975]))
    np.testing.assert_allclose(
        result["macro"]["ci95"], 100 * np.quantile(macro, [0.025, 0.975])
    )
    assert result["macro"]["valid_draws"] == len(macro)
    assert result["macro"]["invalid_draws"] == 8000 - len(macro)
    for case in CASE_TYPES:
        assert result["by_case"][case]["valid_draws"] == len(by_case[case])
        np.testing.assert_allclose(
            result["by_case"][case]["ci95"],
            100 * np.quantile(by_case[case], [0.025, 0.975]),
        )
    # Macro of draw means is not a query-weighted Full mean, or CI endpoint mean.
    assert not np.allclose(result["macro"]["ci95"], result["ci95"])
    assert not np.allclose(
        result["macro"]["ci95"],
        np.mean([result["by_case"][c]["ci95"] for c in CASE_TYPES], axis=0),
    )


def test_missing_case_draws_never_get_imputed_and_single_cluster_is_explicit():
    result = album_bootstrap([0.1, 0.2], ["DUAL", "GROUP"], ["a", "b"])
    assert result["macro"]["ci95"] is None
    assert result["macro"]["invalid_draws"] == 8000
    assert result["macro"]["excluded_fraction"] == 1
    one = album_bootstrap([0.1] * 4, CASE_TYPES, ["a"] * 4)
    assert one["albums"] == 1 and one["macro"]["valid_draws"] == 8000
    assert one["macro"]["ci95"] == pytest.approx([10, 10])
    empty = album_bootstrap([], [], [])
    assert empty["n"] == 0 and empty["ci95"] is None


def test_seed_pairing_precedes_bootstrap_and_rejects_wrong_album():

    main = [_query(s) for s in (0, 7, 21)]
    other = [_query(s) for s in (0, 7, 21)]
    shifts = [np.array([0.1, -0.2, 0.3, -0.4]), np.full(4, 0.1), np.full(4, -0.05)]
    for q, shift in zip(other, shifts, strict=True):
        q["full_ap"] += shift
    other[1] = {k: v[::-1] if v.ndim else v for k, v in other[1].items()}
    result = paired_comparison(main, other)
    direct = album_bootstrap(
        np.mean(shifts, axis=0), main[0]["case_types"], main[0]["album_components"]
    )
    assert result["bootstrap_accounting"]["ci95"] == pytest.approx(direct["ci95"])
    assert "Macro Full-mAP" in result["delta"]
    other[0]["album_components"][0] = "wrong"
    with pytest.raises(ValueError, match="albums"):
        paired_comparison(main, other)


@pytest.mark.parametrize(
    "delta,cases,albums,draws",
    [
        ([float("nan")], ["DUAL"], ["a"], 8000),
        ([0.1], ["bad"], ["a"], 8000),
        ([0.1], ["DUAL"], [], 8000),
        ([0.1], ["DUAL"], ["a"], 0),
    ],
)
def test_bootstrap_refuses_invalid_inputs(delta, cases, albums, draws):
    with pytest.raises(ValueError, match="aligned"):
        album_bootstrap(delta, cases, albums, draws=draws)


def test_full_filtered_tail_candidate_fraction_and_success_are_distinct():
    from rcr.evaluation.evaluate import evaluate_rankings

    sample = {
        "sample_id": "q",
        "case_type": "DUAL",
        "query_image_id": "ref",
        "subjects": [{"subject_id": 1, "identity_ids": ["id"]}],
        "positive_image_ids": ["p1", "p2"],
    }
    # ID-negative n is per query, independent of how negatives rank.
    result = evaluate_rankings(
        [sample],
        ["ref", "p1", "p2", "neg", "other"],
        {i: {"id"} for i in ("ref", "p1", "p2", "neg")},
        {"q": ["p1", "other", "neg", "p2"]},
        initial_rankings={"q": ["p1", "other", "neg", "p2"]},
        candidate_ks=(2,),
    )
    row = result["per_query"][0]
    assert row["candidate_recall_2"] == 0.5 and row["candidate_success_at_2"] == 1
    assert row["full_ap"] == 0.75
    assert row["id_filtered_full_ap"] == pytest.approx((1 + 2 / 3) / 2)
    assert result["overall"]["id_negative_subset_n"] == 1
    assert result["overall"]["macro_full_map"] is None


def test_component_probes_copy_inputs_and_preserve_nonzero_residual():
    import torch
    from test_whoweave_pass4 import synthetic_case

    from rcr.common.torch_io import tensor_digest
    from rcr.whoweave.rerank.evaluate import score_shortlist
    from rcr.whoweave.rerank.probes import COMPONENT_PROBES, component_probe_inputs

    case = synthetic_case()
    ev, run, stats = case.ev, case.run_data, case.stats
    run["split"] = "val"
    original = tensor_digest({"run": run, "stats": stats})
    scene = ev.scene_tokens.coordinates.clone()
    for kind in COMPONENT_PROBES:
        evidence, modified, moments = component_probe_inputs(
            ev, run, stats, kind, [0.5, 1, 1, 0.5]
        )
        scores = score_shortlist(evidence, case.model, moments, modified, 2)
        assert torch.isfinite(scores).all()
        assert tensor_digest({"run": run, "stats": stats}) == original
        assert torch.equal(scene, ev.scene_tokens.coordinates)
    run["split"] = "test"
    with pytest.raises(PermissionError, match="VAL-only"):
        component_probe_inputs(ev, run, stats, COMPONENT_PROBES[0], [0.5, 1, 1, 0.5])


def test_frozen_baseline_is_one_deterministic_full_gallery_run():
    from tools.baselines import sentence_rankings

    images = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    text = np.array([[1.0, 0.0], [0.0, 1.0]])
    order = sentence_rankings(images, text, [1, 2]).tolist()
    assert order == [[0, 3, 2], [0, 1, 3]]
    assert order == sentence_rankings(images, text, [1, 2]).tolist()
    assert all(len(set(row)) == 3 for row in order)
    with pytest.raises(ValueError, match="public"):
        sentence_rankings(images, text, [10, 2])


def test_benchmark_audit_only_decodes_permitted_labels(tmp_path, monkeypatch):
    from pathlib import Path

    from conftest import prepared_workflow

    from rcr.common import json_views
    from tools.data.audit import main

    cfg = prepared_workflow(tmp_path / "inputs")
    final = Path(cfg["data"]["final_dir"])
    test_ids = set((final / "splits/test.txt").read_text().splitlines())
    original = json_views.json.loads

    def guarded(text, *args, **kwargs):
        value = original(text, *args, **kwargs)
        if isinstance(value, dict) and value.get("sample_id") in test_ids:
            raise AssertionError("audit decoded TEST annotation")
        return value

    monkeypatch.setattr(json_views.json, "loads", guarded)
    output = tmp_path / "audit.json"
    main(
        [
            "--final-dir",
            str(final),
            "--image-root",
            cfg["data"]["image_root"],
            "--output",
            str(output),
        ]
    )
    report = original(output.read_text())
    assert set(report["full_positives"]["splits"]) == {"train", "val"}
    assert report["scope"]["test_labels"] == "not opened"
    assert "test" not in report.get("splits", {})


def test_unused_query_batch_key_has_explicit_migration(tmp_path):
    import yaml

    from rcr.common.config import load_config
    from rcr.whoweave.coarse.ranking import retrieval_settings

    settings = yaml.safe_load(open("configs/whoweave.yaml"))
    settings["coarse"]["retrieve"]["query_batch_size"] = 16
    path = tmp_path / "stale.yaml"
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="never implemented"):
        load_config(path)
    with pytest.raises(ValueError, match="never implemented"):
        retrieval_settings({"query_batch_size": 16, "candidate_batch_size": 500})


def test_export_only_val_ignores_test_arrays_and_checks_gallery(tmp_path):
    import json

    from rcr.whoweave.rerank.results import aggregate_results

    root = tmp_path / "saved"
    _cohort(root)
    (root / "test/seed-0").mkdir(parents=True)
    (root / "test/seed-0/per-query.npz").write_bytes(b"never decode TEST")
    output = tmp_path / "tables"
    report = aggregate_results(root, output_root=output, splits=("val",))
    assert all(row["split"] == "val" for row in report["rows"])
    assert not (root / "summary.json").exists()
    path = root / "val/seed-7/manifest.json"
    changed = json.loads(path.read_text())
    changed["gallery_ids_sha256"] = "d" * 64
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="gallery_ids_sha256"):
        aggregate_results(root, output_root=output, splits=("val",))


def test_missing_case_is_not_reported_as_four_case_macro():

    from rcr.whoweave.rerank.results import metric_values

    query = _query()
    query = {k: v[:2] if v.ndim else v for k, v in query.items()}
    assert "macro_full_map" not in metric_values(
        query, query["case_types"], reporting=True
    )
    # Selection on tiny fixtures retains its accepted available-case criterion.
    assert "macro_full_map" in metric_values(query, query["case_types"])


def test_partial_hungarian_null_threshold_and_exclusive_targets():
    import torch

    from rcr.whoweave.coarse.matching import partial_identity_matching

    membership = torch.eye(2)[None]
    valid = torch.tensor([[True, True]])
    similarity = torch.tensor([[[0.30, 0.29], [0.9, 0.30]]])
    assignment, coverage = partial_identity_matching(
        similarity, membership, valid, 0.30
    )
    assert assignment.tolist() == [[-1, 0]]
    assert coverage.tolist() == [0.5]
    # Both roles prefer the same person; the lower utility uses its private NULL.
    similarity = torch.tensor([[[0.9, 0.99], [0.8, 0.99]]])
    assignment, coverage = partial_identity_matching(
        similarity, membership, torch.tensor([[True, False]]), 0.30
    )
    assert assignment.tolist() == [[0, -1]]
    assert coverage.tolist() == [0.5]
    assignment, coverage = partial_identity_matching(
        torch.empty(1, 2, 0), membership, torch.empty(1, 0, dtype=torch.bool), 0.30
    )
    assert assignment.tolist() == [[-1, -1]] and coverage.tolist() == [0.0]
