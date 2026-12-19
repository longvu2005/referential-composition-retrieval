"""Main WhoWeave flows on frozen synthetic inputs (CPU; no benchmark data)."""

import copy
import io
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from historical_rerank import (
    fit_normalization_moments as historical_normalization_moments,
)
from historical_rerank import historical_reassignment
from PIL import Image
from test_naming_contracts import GOLDEN_ABLATIONS

from rcr.common.albums import album_components
from rcr.common.config import load_config, override_config, save_config
from rcr.common.io import sha256_file
from rcr.whoweave import PUBLIC_TEXT_POLICY, bank_schema, scorer_schema
from rcr.whoweave.ablation import (
    ABLATION_REGISTRY,
    build_reranker,
    load_reranker_evidence,
)
from rcr.whoweave.evidence import scene_inputs, scene_tokens
from rcr.whoweave.features.image_features import _LetterboxProcessor
from rcr.whoweave.grounding.model import GEOMETRY
from rcr.whoweave.grounding.train import fit_grounder as fit_grounding
from rcr.whoweave.grounding.train import predict_member_sets
from rcr.whoweave.rerank.evaluate import score_shortlist
from rcr.whoweave.rerank.train import fit_normalization_moments
from tools.run import main

PEOPLE = (2, 3, 1, 2, 3, 2, 2, 1)  # detections per gallery image
K, R_BASIS = 4, 8


@pytest.fixture(autouse=True)
def results_directory(tmp_path, monkeypatch):
    from rcr.common import provenance

    # All evaluations in a test execute one imported source snapshot. Pin its real
    # digest before running either cohort, so edits to this checkout during a test
    # cannot give the main and ablation different on-disk source identities.
    digest = provenance.source_digest()
    monkeypatch.setattr(provenance, "source_digest", lambda: digest)
    root = tmp_path / "results" / "whoweave"
    return root


def _authorize_test(monkeypatch):
    monkeypatch.setenv("ALLOW_TEST", "1")
    monkeypatch.setenv("WHOWEAVE_TEST_GATE", "test")
    # Component-only tests use a stub for the all-method orchestration boundary.
    # The protocol and split isolation tests cover the full matrix lock.
    from rcr.common import official

    monkeypatch.setattr(
        official, "verify_official_manifest", lambda cfg: {"synthetic": True}
    )


def _save_evidence(value, path):
    torch.save({"format": "whoweave-frozen-evidence-4", **value}, path)


def _bundle(root):
    g = torch.Generator().manual_seed(0)
    offsets = torch.tensor([0, *np.cumsum(PEOPLE).tolist()])
    n_det, n_img = int(offsets[-1]), len(PEOPLE)
    image_ids = [f"a{i % 3}_{i}" for i in range(n_img)]
    boxes = torch.rand(n_det, 2, generator=g) * 10
    torch.save(
        {
            "format": "whoweave-frozen-evidence-4",
            "image_ids": image_ids,
            "offsets": offsets,
            "head_valid": torch.rand(n_det, generator=g) > 0.2,
            "boxes": torch.cat((boxes, boxes + 10), 1),
            "head_boxes": torch.cat((boxes, boxes + 10), 1),
            "image_sizes": torch.full((n_img, 2), 20),
        },
        root / "gallery-geometry.pt",
    )
    torch.save(
        {
            "format": "whoweave-frozen-evidence-4",
            "body": torch.randn(n_det, 768, generator=g),
            "head": torch.randn(n_det, 768, generator=g),
        },
        root / "crop-vectors.pt",
    )
    texts = {}
    samples = []
    banks = {}
    for split, queries in (("train", 6), ("val", 4)):
        rows = []
        for q in range(queries):
            sid = f"{split}__q{q}"
            texts[sid] = len(texts)
            two = q % 2 == 0
            samples.append(
                {
                    "sample_id": sid,
                    "case_type": "DUAL" if two else "INDIVIDUAL",
                    "subjects": [{"subject_id": i + 1} for i in range(2 if two else 1)],
                    "final_change": "Subject 1 is standing while Subject 2 is sitting"
                    if two
                    else "Subject 1 is standing",
                    "query_image_id": image_ids[q % n_img],
                    "target_image_id": image_ids[(q + 1) % n_img],
                    "positive_image_ids": [image_ids[(q + 2) % n_img]],
                }
            )
            rows.append((sid, two))
        Q = len(rows)
        cand = torch.stack([torch.randperm(n_img, generator=g)[:K] for _ in range(Q)])
        count = torch.tensor(PEOPLE)[cand]
        refs = torch.full((Q, 6), -1)
        subj = torch.full((Q, 6), -1, dtype=torch.int8)
        for q, (_, two) in enumerate(rows):
            refs[q, 0], subj[q, 0] = int(offsets[q % n_img]), 0
            if two:
                refs[q, 1], subj[q, 1] = int(offsets[q % n_img]) + 1, 1
        full = torch.zeros(Q, K, dtype=torch.bool)
        full[:, 1] = True
        full[0] = False
        # Historical draws stay isolated from the production bank contract.
        archived_score = torch.randn(Q, K, generator=g)
        archived_parts = torch.randn(Q, K, 4, generator=g).half()
        torch.save((archived_score, archived_parts), root / f"golden-{split}.pt")
        banks[split] = {
            "format": "whoweave-frozen-evidence-4",
            "sample_ids": [r[0] for r in rows],
            "bank_schema": bank_schema(),
            "candidate_image_indices": cand.int(),
            "initial_z_id": archived_parts[..., 0].float(),
            "candidate_detection_counts": count.short(),
            "image_features": torch.stack(
                (archived_parts[..., 1].float(), count.float().log1p()), -1
            ),
            "reference_detection_rows": refs.int(),
            "reference_subject_indices": subj,
            "public_subject_counts": torch.tensor([1 + int(two) for _, two in rows]),
            "full_positive_mask": full,
            "id_positive_mask": full | (torch.rand(Q, K, generator=g) > 0.5),
            "num_full_positives": full.sum(1).float() + 1,
            "tail_full_positive_mask": torch.zeros(Q, 3, dtype=torch.bool).index_fill(
                1, torch.tensor([2]), True
            ),
            "tail_id_positive_mask": torch.ones(Q, 3, dtype=torch.bool),
        }
        # Metadata adds no RNG draws and leaves every golden model input intact.
        split_samples = samples[-Q:]
        banks[split].update(
            case_types=[row["case_type"] for row in split_samples],
            album_components=album_components(split_samples).tolist(),
            gallery_image_indices=torch.arange(n_img),
            reference_image_indices=torch.tensor(
                [
                    [i for i in range(n_img) if i not in cand[q].tolist()][-1]
                    for q in range(Q)
                ]
            ),
            tail_image_indices=torch.stack(
                [
                    torch.tensor(
                        [i for i in range(n_img) if i not in cand[q].tolist()]
                    )[:3]
                    for q in range(Q)
                ]
            ).int(),
        )
        # The synthetic metric query is the one image omitted by Top-K + tail;
        # model inputs retain the original random candidate order.
    del (
        banks["train"]["tail_full_positive_mask"],
        banks["train"]["tail_id_positive_mask"],
    )  # TRAIN banks keep no coarse tail
    # Synthetic TEST reuses VAL evidence solely to exercise the explicit split guard.
    banks["test"] = copy.deepcopy(banks["val"])
    torch.save(
        {"format": "whoweave-reference-memberships-2", "predictions": {}, "seed": 0},
        root / "reference-memberships.pt",
    )
    membership_sha = sha256_file(root / "reference-memberships.pt")
    for seed in (0, 21):
        torch.save(copy.deepcopy(banks), root / f"candidate-bank-seed-{seed}.pt")
        for split, bank in banks.items():
            torch.save(bank, root / f"candidate-bank-seed-{seed}-{split}.pt")
        (root / f"coarse-{seed}").mkdir()
        torch.save(
            {
                "seed": seed,
                "checkpoint_format": 6,
                "architecture_version": "whoweave-reference-grounded-coarse",
                "training": {"membership_sha256": membership_sha},
                "provenance": {"membership_sha256": membership_sha},
                "identity_projections": {
                    "body": torch.randn(32, 768, generator=g),
                    "head": torch.randn(32, 768, generator=g),
                },
            },
            root / f"coarse-{seed}" / "best.pt",
        )
        for split, bank in banks.items():
            bank["seed"] = seed
            bank["split"] = split
            bank["membership_sha256"] = membership_sha
            bank["coarse_checkpoint_sha256"] = sha256_file(
                root / f"coarse-{seed}" / "best.pt"
            )
            torch.save(
                copy.deepcopy(bank), root / f"candidate-bank-seed-{seed}-{split}.pt"
            )
    from rcr.whoweave import sentence_schema

    schema = sentence_schema(load_config("configs/whoweave.yaml"))
    archived = torch.randn(len(texts), 3, 768, generator=g)
    torch.save(archived, root / "golden-text.pt")
    torch.save(
        {
            "format": "whoweave-frozen-evidence-4",
            "sentence_schema": schema,
            "vectors": archived[:, 2].half(),
        },
        root / "condition-sentences.pt",
    )
    texts = {
        "sentence_schema": schema,
        "format": "whoweave-frozen-evidence-4",
        "sample_to_encoding_row": texts,
        "membership_sha256": membership_sha,
        "seed": 0,
    }
    (root / "condition-sentence-index.json").write_text(json.dumps(texts))
    basis = torch.linalg.qr(torch.randn(768, R_BASIS, generator=g)).Q
    torch.save(
        {
            "format": "whoweave-frozen-evidence-4",
            "text_policy": PUBLIC_TEXT_POLICY,
            "coordinates": torch.randn(n_img, 256, R_BASIS, generator=g).half(),
            "image_to_row": torch.arange(n_img),
            "basis": basis,
            "seed": 0,
        },
        root / "scene-tokens.pt",
    )
    lo = torch.rand(n_det, 2, generator=g) * 10
    torch.save(
        {
            "format": "whoweave-frozen-evidence-4",
            "detection_patch_boxes": torch.cat(
                (lo, lo + 1 + torch.rand(n_det, 2, generator=g) * 4), 1
            ),
        },
        root / "detection-patch-boxes.pt",
    )
    (root / "final").mkdir()
    (root / "final/context_pairs.jsonl").write_text("")
    (root / "final" / "samples.jsonl").write_text(
        "\n".join(json.dumps(s) for s in samples) + "\n"
    )
    # Synthetic locked upstream metadata; these records consume no RNG draws.
    for name in ("reference-grounder.pt", "selection.json", "folds.json"):
        (root / name).write_text("{}")
    for seed in (0, 21):
        (root / f"coarse-{seed}/selection.json").write_text("[]")
        (root / f"coarse-{seed}/selected.yaml").write_text(
            "method: whoweave\nschema: whoweave-config-2\n"
        )
    (root / "grounding").mkdir()
    for name in (
        "reference-memberships.pt",
        "reference-grounder.pt",
        "selection.json",
        "folds.json",
    ):
        shutil.copyfile(root / name, root / "grounding" / name)
    del boxes


@pytest.fixture
def config(tmp_path):
    _bundle(tmp_path)
    cfg = load_config("configs/whoweave.yaml")
    cfg["evidence"].update(
        {
            "candidate_bank_dir": str(tmp_path),
            "crop_vectors_path": str(tmp_path / "crop-vectors.pt"),
            "condition_sentences_path": str(tmp_path / "condition-sentences.pt"),
            "condition_sentence_index_path": str(
                tmp_path / "condition-sentence-index.json"
            ),
            "scene_tokens_path": str(tmp_path / "scene-tokens.pt"),
            "detection_patch_boxes_path": str(tmp_path / "detection-patch-boxes.pt"),
        }
    )
    cfg["data"]["final_dir"] = str(tmp_path / "final")
    cfg["grounding"]["predictions_path"] = str(
        tmp_path / "grounding/reference-memberships.pt"
    )
    cfg["pipeline"].update(seed=0, seeds=[0])
    cfg["pipeline"]["output_root"] = str(tmp_path / "runs")
    cfg["coarse"]["checkpoint"] = str(tmp_path / "coarse-0/best.pt")
    cfg["evidence"]["coarse_checkpoint_template"] = str(
        tmp_path / "coarse-{seed}" / "best.pt"
    )
    cfg["architecture"]["scene_basis_rank"] = R_BASIS
    cfg["evidence"]["scene_tokens"]["basis_rank"] = R_BASIS
    cfg["rerank"]["model"]["apsi"]["basis_rank"] = R_BASIS
    cfg["rerank"]["train"] |= {
        "validation_epochs": [1, 2],
        "epochs": 2,
        "batch_size": 4,
        "normalization_batch_size": 3,
    }
    cfg["rerank"]["evaluate"]["batch_size"] = 3
    cfg["wandb"]["enabled"] = False
    cfg["runtime"]["environment_lock"] = None
    cfg["runtime"]["device"] = "cpu"
    cfg["rerank"]["output_dir"] = str(tmp_path / "run")
    cfg["pipeline"]["results_root"] = str(tmp_path / "results/whoweave")
    from conftest import synthetic_fitted_phases

    basis = torch.load(cfg["evidence"]["scene_tokens_path"], weights_only=True)["basis"]
    synthetic_fitted_phases(cfg, basis=basis)
    from conftest import synthetic_completed_upstream

    synthetic_completed_upstream(cfg)
    return cfg


def _historical_golden_fit(cfg, ev):
    """Immutable pre-protocol fixture math, exclusively for golden regression."""
    from rcr.whoweave.rerank.metrics import listwise_loss

    settings = cfg["rerank"]["train"]
    torch.manual_seed(0)
    runs = ev.banks["train"]
    n = len(runs[0]["sample_ids"])
    stats = historical_normalization_moments(ev, runs, torch.arange(n), cfg)
    model = build_reranker(cfg)
    optimizer = torch.optim.Adam(
        model.parameter_groups(
            settings["lr"], settings["condition_reader_lr"], settings["weight_decay"]
        )
    )
    generator = torch.Generator().manual_seed(0)
    for _ in range(2):
        order = torch.randperm(n, generator=generator)
        model.train()
        for start in range(0, n, settings["batch_size"]):
            pick = order[start : start + settings["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            for run in runs:
                scores = run["correspondence_base_scores"][pick] + model(
                    ev, run, pick, stats
                )
                loss = listwise_loss(
                    scores,
                    run["full_positive_mask"][pick],
                )
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            optimizer.step()
    return model.eval(), stats


def _golden_evidence(cfg):
    """Load the historical fixture's two coarse matrices for regression/auditing."""
    ev = load_reranker_evidence(cfg, ("train", "val"), "cpu")
    # Historical fixture includes a second coarse matrix. Pack it only here;
    # production readers and fitters enforce one matching seed.
    from rcr.whoweave.evidence import load_candidate_bank_split

    root = Path(cfg["evidence"]["candidate_bank_dir"])
    ev.historical_text = torch.nn.functional.normalize(
        torch.load(root / "golden-text.pt", weights_only=True), dim=-1
    )
    weights = torch.load(root / "coarse-21/best.pt", weights_only=True)[
        "identity_projections"
    ]
    crop = torch.load(root / "crop-vectors.pt", weights_only=True)
    body = torch.nn.functional.normalize(crop["body"].float(), dim=-1)
    head = torch.nn.functional.normalize(crop["head"].float(), dim=-1)
    identity = [
        torch.nn.functional.normalize(torch.nn.functional.linear(v, weights[k]), dim=-1)
        for k, v in (("body", body), ("head", head))
    ]
    for split in ("train", "val"):
        raw = load_candidate_bank_split(cfg, 21, split)
        ev.banks[split].append(ev._pack(raw, identity))
        score, parts = torch.load(root / f"golden-{split}.pt", weights_only=True)
        for run in ev.banks[split]:
            run["correspondence_base_scores"] = score
            run["image_features"] = torch.cat(
                (parts.float(), run["image_features"][..., 1:]), -1
            )
    return ev


@historical_reassignment()
def _capture(cfg, *, sentence=False):
    """Capture both coarse seeds before and after two TRAIN epochs."""
    cfg = copy.deepcopy(cfg)
    cfg["rerank"]["train"]["epochs"] = 2  # Frozen baseline has two epochs.
    ev = _golden_evidence(cfg)
    if sentence:
        ev.historical_text = ev.historical_text[:, 2:].expand(-1, 3, -1)
    pool = torch.arange(len(ev.banks["train"][0]["sample_ids"]))
    stats = historical_normalization_moments(ev, ev.banks["train"], pool, cfg)
    torch.manual_seed(0)
    model = build_reranker(cfg).eval()
    fresh = torch.stack(
        [score_shortlist(ev, model, stats, run, 3) for run in ev.banks["val"]]
    )
    model, stats = _historical_golden_fit(cfg, ev)
    trained = torch.stack(
        [score_shortlist(ev, model, stats, run, 3) for run in ev.banks["val"]]
    )
    moved = torch.stack(
        [
            score_shortlist(ev, model, stats, r, 3, reassignment_seed=11)
            for r in ev.banks["val"]
        ]
    )
    role = torch.stack(
        [
            score_shortlist(ev, model, stats, r, 3, diagnostic="membership-swap")
            for r in ev.banks["val"]
        ]
    )
    return {
        "initial_scores": fresh,
        "trained_scores": trained,
        "reassigned_scores": moved,
        "membership_swap_scores": role,
        "pair_feature_mean": stats["pair_features"][0],
        "pair_feature_std": stats["pair_features"][1],
    }


def _assert_golden(cfg, *, sentence=False):
    metadata = json.loads(
        (Path(__file__).parent / "data" / "rerank_golden.json").read_text()
    )
    versions = f"running torch {torch.__version__}; recorded torch {metadata['torch']}"
    print(versions)
    # Legacy golden-fixture map: fixture files are immutable.
    legacy_ablations = {
        None: None,
        "without-apsi": "no-apsi",
        "without-bilinear-reader": "reader-rank0",
        "without-max-pooling": "pool-mean",
        "without-image-features": "no-image-scores",
        "with-position-bias": None,
    }
    legacy_tensors = {
        "fresh": "initial_scores",
        "trained": "trained_scores",
        "moved": "reassigned_scores",
        "role": "membership_swap_scores",
        "pair_mean": "pair_feature_mean",
        "pair_std": "pair_feature_std",
    }
    golden = torch.load(
        Path(__file__).parent / "data" / "rerank_golden.pt", weights_only=True
    )["sentence-views" if sentence else legacy_ablations[cfg["ablation"]]]
    golden = {legacy_tensors[k]: v for k, v in golden.items()}
    actual = _capture(cfg, sentence=sentence)
    from golden_runtime import compare_historical

    sidecar = json.loads(
        (Path(__file__).parent / "data/rerank_golden.runtime.json").read_text()
    )
    assert (
        sha256_file(Path(__file__).parent / "data/rerank_golden.pt")
        == sidecar["golden_sha256"]
    )
    exact = compare_historical(actual, golden, sidecar)
    policy = "bit-exact recording runtime" if exact else "portable frozen checks only"
    print(f"historical golden: {policy}")


def _train_and_evaluate(cfg, tmp_path):
    if cfg["ablation"] is not None:
        baseline = copy.deepcopy(cfg)
        baseline["ablation"] = None
        baseline["rerank"]["output_dir"] = str(tmp_path / "main-run")
        _train_and_evaluate(baseline, tmp_path)
    path = tmp_path / "whoweave.yaml"
    save_config(path, cfg)
    main(["train-reranker", "--config", str(path)])
    from conftest import synthetic_role_term

    synthetic_role_term(cfg)
    report = main(["evaluate-reranker", "--config", str(path)])
    assert set(report["metrics"]) >= {
        "full_map",
        "macro_full_map",
        "id_filtered_full_map",
    }
    assert all(np.isfinite(value) for value in report["metrics"].values())
    assert (
        "main_minus_reassigned_ci" in report
        and "main_minus_membership_swap_ci" in report
    )
    output = Path(cfg["rerank"]["output_dir"])
    assert json.loads((output / "val-metrics.json").read_text()) == report
    destination = tmp_path / "results" / "whoweave"
    if cfg["ablation"] is not None:
        destination = destination / "ablations" / cfg["ablation"]
    seed_dir = destination / "val" / "seed-0"
    assert (
        json.loads((seed_dir / "metrics.json").read_text())["metrics"]
        == report["by_checkpoint"][0]
    )
    manifest = json.loads((seed_dir / "manifest.json").read_text())
    assert manifest["fit_seed"] == 0
    assert manifest["membership_sha256"] == sha256_file(
        cfg["grounding"]["predictions_path"]
    )
    assert not (tmp_path / "results" / "whoweave" / "summary.json").exists()
    with np.load(output / "val-per-query.npz") as per_query:
        assert {
            "full_ap",
            "id_filtered_full_ap",
            "id_r1",
            "case_types",
            "album_components",
        } <= set(per_query)
    saved = torch.load(output / "seed-0.pt", weights_only=False)
    assert saved["ablation"] == cfg["ablation"]
    assert saved["scorer_schema"] == manifest["scorer_schema"] == scorer_schema(cfg)
    normalization = torch.load(output / "normalization.pt", weights_only=True)
    assert normalization["scorer_schema"] == scorer_schema(cfg)
    assert normalization["fit_split"] == "train"
    sidecar = output / "seed-0.pt.provenance.json"
    assert json.loads(sidecar.read_text())["scorer_schema"] == scorer_schema(cfg)
    assert "base_reference" not in report and "delta_vs_base_ci" not in report
    assert saved["config"]["rerank"]["model"] == cfg["rerank"]["model"]
    history = saved["history"]
    assert len(history) == saved["epoch"]
    final = torch.load(output / "last.pt", weights_only=True)
    assert final["epoch"] == cfg["rerank"]["train"]["epochs"]
    assert all(np.isfinite(row["loss"]) for row in history)
    return path


def test_grounding_fit_predict_exclusive_nonempty_sets(config):
    settings = {
        **config["grounding"],
        "epochs": 2,
        "batch_size": 2,
        "token_length": 5,
        "matching_rank": 8,
        "matching_dropout": 0.0,
        "geometry_dropout": 0.0,
    }
    g = torch.Generator().manual_seed(42)
    tokens = {
        "states": torch.randn(4, 5, 768, generator=g),
        "token_lengths": torch.tensor([5, 4, 3, 5]),
    }
    items = []
    for row, subjects in enumerate((1, 1, 2)):
        gold = torch.zeros(subjects, 4, dtype=torch.bool)
        gold[0, :2] = True  # A Subject can denote several people.
        if subjects == 2:
            gold[1, 2] = True
        items.append(
            {
                "text_start": row,
                "text": torch.nn.functional.normalize(
                    torch.randn(subjects, 768, generator=g), dim=-1
                ),
                "body": torch.nn.functional.normalize(
                    torch.randn(4, 768, generator=g), dim=-1
                ),
                "head": torch.nn.functional.normalize(
                    torch.randn(4, 768, generator=g), dim=-1
                ),
                "geom": torch.rand(4, GEOMETRY, generator=g),
                "gold": gold,
            }
        )
    model = fit_grounding(items, settings, tokens, "cpu", seed=0)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    # Prediction includes exact MAP decoding.
    rows = predict_member_sets(model, items, settings, tokens, "cpu")
    assert len(rows) == len(items)
    for item, row in zip(items, rows, strict=True):
        members = row["member_detection_indices"]
        assert len(members) == len(item["gold"]) and all(members)
        flat = [k for subject in members for k in subject]
        assert len(flat) == len(set(flat)) and all(0 <= k < 4 for k in flat)
        assert all(
            len(p) == len(m)
            for p, m in zip(row["member_probabilities"], members, strict=True)
        )
        assert all(
            0 <= p <= 1 for subject in row["member_probabilities"] for p in subject
        )


def test_stage2_cli_train_evaluate_and_test_guard(config, tmp_path, monkeypatch):
    ev = load_reranker_evidence(config, ("train", "val"), "cpu")
    pool = torch.arange(len(ev.banks["train"][0]["sample_ids"]))
    stats = fit_normalization_moments(ev, ev.banks["train"], pool, config)
    model = build_reranker(config).eval()
    for run in ev.banks["val"]:
        assert torch.equal(
            score_shortlist(ev, model, stats, run, 3),
            torch.zeros_like(run["image_features"][..., 0]),
        )
    path = _train_and_evaluate(config, tmp_path)
    with pytest.raises(PermissionError, match="TEST is reserved"):
        main(["evaluate-reranker", "--config", str(path), "--split", "test"])
    # Environment variables alone cannot authorize a direct CLI call.
    monkeypatch.setenv("ALLOW_TEST", "1")
    monkeypatch.setenv("WHOWEAVE_TEST_GATE", "test")
    with pytest.raises(ValueError, match="official manifest"):
        main(
            [
                "evaluate-reranker",
                "--config",
                str(path),
                "--split",
                "test",
                "--set",
                "rerank.evaluate.allow_test=true",
            ]
        )


@pytest.mark.parametrize("mismatch", [False, True])
def test_reranker_selection_table(config, results_directory, monkeypatch, mismatch):
    from rcr.whoweave.rerank.evaluate import evaluate_reranker
    from rcr.whoweave.rerank.train import train_reranker

    epochs = [5, 10, 15, 20]
    config["rerank"]["train"].update(epochs=20, validation_epochs=epochs)
    scores = iter([40.0, 60.0, 50.0, 45.0])
    monkeypatch.setattr(
        "rcr.whoweave.rerank.results.metric_values",
        lambda *_: {"full_map": next(scores), "macro_full_map": 50.0},
    )
    train_reranker(config)
    from conftest import synthetic_role_term

    synthetic_role_term(config)
    directory = results_directory / "val" / "seed-0"
    if mismatch:
        config["rerank"]["evaluate"]["checkpoints"] = ["epoch-15.pt"]
        with pytest.raises(ValueError, match=r"epoch 15.*selection\.json.*10"):
            evaluate_reranker(config, "val")
        assert not directory.exists()
        return

    evaluate_reranker(config, "val")
    metrics = json.loads((directory / "metrics.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    assert metrics["selected_epoch"] == 10
    assert [row["epoch"] for row in metrics["selection_table"]] == epochs
    assert metrics["selection_table"] == manifest["selection_tables"]["rerank"]["table"]


def test_ownership_is_not_shipped_in_config():
    cfg = load_config("configs/whoweave.yaml")
    assert "token_ownership_weights" not in cfg["evidence"]["condition_sentences"]
    assert "scene_logit_scale" not in cfg["rerank"]["model"]["apsi"]


@pytest.mark.parametrize(
    "defect", ["views", "encoder", "width", "dtype", "nonfinite", "text_policy"]
)
def test_sentence_schema_rejects_incompatible_inputs(config, defect):
    from rcr.whoweave.evidence.condition_sentences import load_sentences

    path = config["evidence"]["condition_sentences_path"]
    record = torch.load(path, weights_only=True)
    x = record["vectors"]
    if defect == "views":
        record["vectors"] = x[:, None].expand(-1, 3, -1)
    elif defect == "text_policy":
        record["sentence_schema"]["text_policy"] = "obsolete"
    elif defect == "encoder":
        record["sentence_schema"]["encoder"]["revision"] = "stale"
    elif defect == "width":
        record["vectors"] = x[:, :-1]
    elif defect == "dtype":
        record["vectors"] = x.float()
    else:
        x[0, 0] = float("nan")
    torch.save(record, path)
    with pytest.raises(ValueError, match="shared sentence"):
        load_sentences(config)


def test_build_evidence_to_rerank(cached_workflow, tmp_path, monkeypatch):
    """Frozen inference stubs; real partition, membership, views, MAP/PCA, labels."""
    from PIL import Image

    pytest.importorskip("transformers")
    from conftest import prepared_workflow
    from transformers import SiglipVisionConfig, SiglipVisionModel

    from rcr.common.data import load_rcr_data
    from rcr.common.protocol import seed_config
    from rcr.whoweave.evidence import (
        candidate_bank,
        condition_sentences,
        scene_tokens,
    )
    from rcr.whoweave.features import pretrained
    from rcr.whoweave.grounding import train as grounding_train

    workflow = prepared_workflow(
        tmp_path / "inputs", train_queries=1, identity_groups=5
    )
    cfg = override_config(
        workflow,
        {
            "coarse.scoring.shortlist_size": 5,
            "architecture.scene_basis_rank": R_BASIS,
            "pipeline.output_root": str(tmp_path / "pipeline"),
            "pipeline.results_root": str(tmp_path / "results/whoweave"),
            "pipeline.seeds": [0],
            "grounding.epochs": 1,
            "grounding.validation_epochs": [1],
            "grounding.device": "cpu",
        },
    )
    cfg = seed_config(cfg, 0)
    data = load_rcr_data(cfg["data"]["final_dir"])
    data.image_root = Path(cfg["data"]["image_root"])
    ev = cfg["evidence"]
    ev["threads"] = 1
    ev["candidate_bank"].update(
        query_chunk_size=2, reference_capacity=2, train_gallery_partitions=1
    )
    ev["scene_tokens"].update(
        image_sampling_draws=4,
        max_sampled_patches=50,
        max_sampled_crops=20,
    )
    cfg["role_reader"]["epochs"] = 1
    cfg["rerank"]["train"].update(epochs=1, validation_epochs=[1], batch_size=2)
    for image in data.gallery_ids:
        path = data.image_path(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 100), (len(image), 40, 90)).save(path)
    # Coarse and stage 2 read the one membership file the checkpoint was fit on.
    from rcr.whoweave.coarse.membership import load_reference_membership

    def ranking(samples, cache, model, *args, gallery_ids, **kwargs):
        members = load_reference_membership(samples, cache, model.memberships)
        assert all((o.membership.sum(0) <= 1).all() for o in members)
        order = torch.tensor(
            [
                [i for i, g in enumerate(gallery_ids) if g != s["query_image_id"]]
                for s in samples
            ]
        )
        top = order[:, : model.scoring["shortlist_size"]]
        return {
            "gallery_ids": gallery_ids,
            "rankings": order,
            "shortlist_indices": top,
            "z_caption": -top.float(),
            "initial_z_id": top.float(),
            "reference_membership": torch.stack([o.membership for o in members]),
        }

    monkeypatch.setattr(candidate_bank, "retrieve_rankings", ranking)

    def tokenizer(texts, **kwargs):
        assert texts == [
            "a photo where a person is wearing a red hat "
            "while another person is sitting"
        ]
        spans = [[m.span() for m in re.finditer(r"\S+", text)] for text in texts]
        return {
            "input_ids": [[2 + i for i in range(len(s))] for s in spans],
            "offset_mapping": spans,
        }

    def text_tower(ids, visibility=None):
        v = torch.ones_like(ids).float() if visibility is None else visibility
        return torch.nn.functional.normalize(
            torch.sin((ids * v).sum(-1, keepdim=True) + torch.arange(768) / 100), dim=-1
        )

    tokenizer.eos_token_id = 1
    monkeypatch.setattr(
        condition_sentences,
        "load_condition_text_encoder",
        lambda *a: (tokenizer, text_tower),
    )
    vision = SiglipVisionModel(
        SiglipVisionConfig(
            hidden_size=768,
            intermediate_size=8,
            num_hidden_layers=0,
            num_attention_heads=4,
            image_size=256,
            patch_size=16,
        )
    ).eval()
    monkeypatch.setattr(
        scene_tokens,
        "load_scene_encoder",
        lambda *a: (
            lambda images, **kw: {
                "pixel_values": torch.zeros(len(images), 3, 256, 256)
            },
            vision,
        ),
    )

    # Stub only frozen towers/constants. Run every fitting phase on this fixture.
    def descriptions(texts, *args):
        return torch.nn.functional.normalize(
            torch.sin(torch.arange(len(texts) * 768).reshape(-1, 768).float()),
            dim=-1,
        )

    def token_states(texts, output, length, device):
        return {
            "states": descriptions(texts)[:, None].expand(-1, length, -1),
            "token_lengths": torch.full((len(texts),), length),
        }

    monkeypatch.setattr(grounding_train, "cache_description_vectors", descriptions)
    monkeypatch.setattr(grounding_train, "cache_description_token_states", token_states)
    constants = tmp_path / "synthetic-pretrained.pt"
    torch.save({"scene_logit_scale": 20.0, "eos_token_id": 1}, constants)
    monkeypatch.setattr(
        pretrained,
        "read_pretrained_constants",
        lambda cfg: (torch.load(constants, weights_only=True), [constants]),
    )
    path = tmp_path / "build.yaml"
    save_config(path, cfg)
    main(["train-grounding", "--config", str(path)])
    checkpoint = main(["train-coarse", "--config", str(path)])
    cfg = load_config(checkpoint.parent / "selected.yaml")
    ev = cfg["evidence"]
    save_config(path, cfg)
    # Exercise the raw-image fallback while leaving the coarse cache unchanged.
    scene_path = Path(cfg["data"]["image_feature_cache"]) / "index.pt"
    scene = torch.load(scene_path, weights_only=False)
    missing = data.gallery_ids.index(data.samples[0]["query_image_id"])
    scene["roi_available"][missing] = scene["available"][missing] = False
    torch.save(scene, scene_path)
    save_config(path, cfg)
    main(["fit-evidence", "--config", str(path)])
    # A fresh VAL-only command must obtain its APSI calibration from TRAIN.
    report = main(["build-evidence", "--config", str(path), "--split", "val"])
    assert set(report) == {"candidate-bank", "condition-sentences", "scene-tokens"}
    # A different membership file cannot pair with the fitted coarse checkpoint.
    stale = tmp_path / "stale.yaml"
    flipped = copy.deepcopy(cfg)
    flipped["grounding"]["predictions_path"] = str(
        Path(cfg["grounding"]["predictions_path"]).with_name("flipped.pt")
    )
    torch.save(
        {
            "format": "whoweave-reference-memberships-2",
            "seed": cfg["pipeline"]["seed"],
            "predictions": {
                s["sample_id"]: {
                    "member_detection_indices": [[1], [0]],
                    "member_probabilities": [[0.5], [0.5]],
                }
                for s in data.samples
            },
        },
        flipped["grounding"]["predictions_path"],
    )
    save_config(stale, flipped)
    # Check pairing directly: the high-level builder rejects a changed cached
    # provenance even before reaching the checkpoint's membership contract.
    with pytest.raises(ValueError, match="membership sha256 differs"):
        candidate_bank.load_coarse_checkpoints(flipped, data, ["train"])
    with pytest.raises(ValueError, match="evidence cache provenance differs"):
        main(["build-evidence", "--config", str(stale), "--part", "candidate-bank"])
    from rcr.whoweave.evidence.condition_sentences import load_sentences
    from rcr.whoweave.evidence.fitted import load_phase

    vectors, _ = load_sentences(cfg)
    assert vectors.ndim == 2 and vectors.shape[1] == 768
    assert load_phase(cfg, "scene-basis")["details"]["source_rows"]["text"] == 3 * len(
        data.splits["train"]
    )
    assert not torch.load(scene_path, weights_only=False)["available"][missing]
    stored = torch.load(
        Path(ev["candidate_bank_dir"]) / "candidate-bank-seed-0.pt", weights_only=False
    )
    assert (
        "tail_full_positive_mask" not in stored["train"]
        and "tail_full_positive_mask" in stored["val"]
    )
    assert (
        stored["val"]["full_positive_mask"].any()
        and stored["val"]["id_positive_mask"].any()
    )
    assert (stored["train"]["reference_subject_indices"] >= 0).any()
    z = torch.load(ev["scene_tokens_path"], weights_only=False)
    candidates = torch.cat(
        [stored[s]["candidate_image_indices"].flatten() for s in ("train", "val")]
    ).unique()
    assert (z["image_to_row"] >= 0).sum() == len(candidates) and z["coordinates"].shape[
        1:
    ] == (
        256,
        R_BASIS,
    )
    # Every check is exercised against a fresh, independently rebuilt bundle.
    reference = tmp_path / "reference"
    reference.mkdir()
    for source in Path(ev["candidate_bank_dir"]).glob("*.pt"):
        shutil.copyfile(source, reference / source.name)
    for key in (
        "condition_sentences_path",
        "condition_sentence_index_path",
        "scene_tokens_path",
        "detection_patch_boxes_path",
    ):
        shutil.copyfile(ev[key], reference / Path(ev[key]).name)
    replay = override_config(
        cfg,
        {
            "evidence.candidate_bank_dir": str(tmp_path / "replay/banks"),
            **{
                f"evidence.{key}": str(tmp_path / "replay" / Path(ev[key]).name)
                for key in (
                    "condition_sentences_path",
                    "condition_sentence_index_path",
                    "scene_tokens_path",
                    "detection_patch_boxes_path",
                )
            },
        },
    )
    replay_path = tmp_path / "replay.yaml"
    save_config(replay_path, replay)
    check = main(
        [
            "build-evidence",
            "--config",
            str(replay_path),
            "--compare-with",
            str(reference),
        ]
    )
    assert check["candidate-bank"]["runs"]["0/train"]["top_k"]["exact"]
    assert check["condition-sentences"]["cosine_min"] > 0.99999
    assert check["scene-tokens"]["z_max_abs"] == 0
    main(
        [
            "build-evidence",
            "--config",
            str(path),
            "--split",
            "val",
            "--part",
            "condition-sentences",
        ]
    )
    assert len(
        json.loads(Path(ev["condition_sentence_index_path"]).read_text())[
            "sample_to_encoding_row"
        ]
    ) == len(data.splits["train"]) + len(data.splits["val"])
    main(["train-role-reader", "--config", str(path)])
    main(["train-position-reader", "--config", str(path)])
    _train_and_evaluate(cfg, tmp_path)
    with pytest.raises(PermissionError, match="TEST is reserved"):
        main(["build-evidence", "--config", str(path), "--split", "test"])
    from rcr.common.protocol import pipeline_lock

    pipeline_lock(seed_config(cfg, 0), write=True)
    _authorize_test(monkeypatch)
    main(["predict-grounding", "--config", str(path)])
    main(
        [
            "build-evidence",
            "--config",
            str(path),
            "--split",
            "test",
            "--part",
            "candidate-bank",
            "--set",
            "evidence.allow_test=true",
        ]
    )
    bank = torch.load(
        Path(ev["candidate_bank_dir"]) / "test/candidate-bank-seed-0-test.pt",
        weights_only=True,
    )
    assert bank["sample_ids"] == data.splits["test"]
    assert "full_positive_mask" not in bank and "case_types" not in bank
    assert "test" not in torch.load(
        Path(ev["candidate_bank_dir"]) / "candidate-bank-seed-0.pt", weights_only=True
    )


def test_archived_sentence_golden(config):
    _assert_golden(config, sentence=True)


def test_main_model_bit_exact_golden(config):
    _assert_golden(config)


def test_candidate_banks_extend_with_canonical_checkpoint_binding(
    saved_pipeline, tmp_path
):
    from rcr.whoweave.evidence.candidate_bank import build_candidate_banks

    cfg, data, checkpoint = saved_pipeline
    ev = cfg["evidence"]
    cfg["pipeline"].update(seed=0, seeds=[0])
    ev["coarse_checkpoint_template"] = str(checkpoint)
    ev["candidate_bank_dir"] = str(tmp_path / "candidate-banks")
    ev["crop_vectors_path"] = str(tmp_path / "crop-vectors.pt")
    ev["candidate_bank"].update(train_gallery_partitions=1)
    with pytest.raises(ValueError, match="Top-K differs"):
        wrong = copy.deepcopy(cfg)
        wrong["evidence"]["candidate_bank"]["top_k"] += 1
        build_candidate_banks(wrong, data, ["train"], "cpu")
    build_candidate_banks(cfg, data, ["train"], "cpu")
    path = Path(ev["candidate_bank_dir"]) / "candidate-bank-seed-0.pt"
    before = torch.load(path, weights_only=True)
    assert before["coarse_checkpoint_sha256"] == sha256_file(checkpoint)
    build_candidate_banks(cfg, data, ["val"], "cpu")
    after = torch.load(path, weights_only=True)
    for key, value in before["train"].items():
        if isinstance(value, torch.Tensor):
            assert value.numpy().tobytes() == after["train"][key].numpy().tobytes()
        else:
            assert value == after["train"][key]
    assert after["coarse_checkpoint_sha256"] == before["coarse_checkpoint_sha256"]
    assert "val" in after


@pytest.mark.parametrize("ablation", ABLATION_REGISTRY)
@pytest.mark.parametrize("seed", (0, 21))
def test_ablation_shared_initialization(config, ablation, seed):
    torch.manual_seed(seed)
    reference = dict(build_reranker(config).named_parameters())
    rng_after = torch.get_rng_state()
    config["ablation"] = ablation
    torch.manual_seed(seed)
    model = build_reranker(config)
    assert torch.equal(torch.get_rng_state(), rng_after)
    for name, parameter in model.named_parameters():
        if name not in reference:
            continue
        shared = reference[name]
        if ablation == "image-level-fusion" and name == "fusion.hidden_layers.0.weight":
            assert parameter.shape == (shared.shape[0], 3)
        else:
            assert torch.equal(parameter, shared), (ablation, seed, name)


def test_grounding_split_guards_before_any_fit(config, monkeypatch):
    from rcr.whoweave.grounding import train as grounding_train

    def reached_context(cfg):
        raise RuntimeError("guard passed")

    monkeypatch.setattr(grounding_train, "load_grounding_inputs", reached_context)
    config["grounding"]["predict_splits"] = ["train"]
    with pytest.raises(ValueError, match="out-of-fold TRAIN"):
        grounding_train.train_grounding(config)
    config["grounding"]["predict_splits"] = ["val"]
    # Public held-out inputs may be predicted before coarse fitting; labels
    # and evidence remain guarded independently.
    with pytest.raises(RuntimeError, match="guard passed"):
        grounding_train.train_grounding(config)


def test_train_only_bank_and_label_loading(config, monkeypatch):
    from rcr.whoweave.rerank.train import train_reranker

    root = Path(config["evidence"]["candidate_bank_dir"])
    # Annotation files and multi-split banks must not be opened during fitting.
    (root / "final" / "samples.jsonl").write_text("not a JSON annotation\n")
    original = torch.load
    opened = []

    def train_load(path, *args, **kwargs):
        name = Path(path.name if hasattr(path, "read") else path).name
        opened.append(name)
        if name.startswith("candidate-bank-seed-"):
            assert name.endswith(("-train.pt", "-val.pt")), name
        return original(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", train_load)
    config["rerank"]["train"].update(epochs=1, validation_epochs=[1])
    train_reranker(config)
    assert {"candidate-bank-seed-0-train.pt", "candidate-bank-seed-0-val.pt"} <= set(
        opened
    )
    with pytest.raises(PermissionError, match="TEST is reserved"):
        load_reranker_evidence(config, ("test",), "cpu")
    (root / "candidate-bank-seed-0-train.pt").unlink()
    with pytest.raises(FileNotFoundError, match="rebuild with build-evidence"):
        load_reranker_evidence(config, ("train",), "cpu")


@pytest.mark.parametrize(
    "source", ["condition_sentences_path", "bank", "checkpoint", "bank_checkpoint"]
)
def test_stage2_refuses_mismatched_membership_and_coarse_sha(config, source):
    """No stale frozen evidence can bypass the shared membership/checkpoint binding."""
    ev = config["evidence"]
    if source == "condition_sentences_path":
        path = Path(ev["condition_sentence_index_path"])
        index = json.loads(path.read_text())
        index["membership_sha256"] = "different"
        path.write_text(json.dumps(index))
    else:
        path = (
            Path(ev["candidate_bank_dir"]) / "coarse-0" / "best.pt"
            if source == "checkpoint"
            else Path(ev["candidate_bank_dir"]) / "candidate-bank-seed-0-train.pt"
        )
        stored = torch.load(path, weights_only=True)
        if source == "checkpoint":
            stored["provenance"]["membership_sha256"] = "different"
        else:
            key = (
                "coarse_checkpoint_sha256"
                if source == "bank_checkpoint"
                else "membership_sha256"
            )
            stored[key] = "different"
        torch.save(stored, path)
    with pytest.raises(ValueError, match="membership|coarse checkpoint SHA"):
        load_reranker_evidence(config, ("train",), "cpu")


def test_test_flags_cannot_bypass_driver_gate(config, monkeypatch):
    config["evidence"]["allow_test"] = True
    config["rerank"]["evaluate"]["allow_test"] = True
    monkeypatch.delenv("ALLOW_TEST", raising=False)
    monkeypatch.delenv("WHOWEAVE_TEST_GATE", raising=False)
    with pytest.raises(PermissionError, match="ALLOW_TEST=1 bash"):
        load_reranker_evidence(config, ("test",), "cpu")
    from rcr.evaluation.runner import evaluate_run
    from rcr.whoweave.rerank.evaluate import evaluate_reranker

    with pytest.raises(PermissionError, match="ALLOW_TEST=1 bash"):
        evaluate_reranker(config, "test")
    with pytest.raises(PermissionError, match="ALLOW_TEST=1 bash"):
        evaluate_run({**config, "split": "test"})
    from rcr.whoweave.evidence import candidate_bank, condition_sentences

    for build_condition_sentences in (
        candidate_bank.build_candidate_banks,
        condition_sentences.build_condition_sentences,
        scene_tokens.build_scene_token_cache,
    ):
        with pytest.raises(PermissionError, match="ALLOW_TEST=1 bash"):
            build_condition_sentences(config, None, ["test"], "cpu")
    with pytest.raises(PermissionError, match="ALLOW_TEST=1 bash"):
        scene_inputs.candidate_inventory(config, ["test"])


def test_sentences_record_membership_sha_and_refuse_stale_retained_rows(
    cached_workflow, tmp_path, monkeypatch
):
    from rcr.common.data import load_rcr_data
    from rcr.whoweave.evidence import condition_sentences

    cfg = cached_workflow
    ev = cfg["evidence"]
    ev["condition_sentences_path"] = str(tmp_path / "subject-condition_sentences.pt")
    ev["condition_sentence_index_path"] = str(tmp_path / "subject-index.json")
    data = load_rcr_data(cfg["data"]["final_dir"])

    def tokenizer(texts, **kwargs):
        return {
            "input_ids": [[0] for _ in texts],
            "offset_mapping": [[(0, len(text))] for text in texts],
        }

    tokenizer.eos_token_id = 1
    monkeypatch.setattr(
        condition_sentences,
        "load_condition_text_encoder",
        lambda *args: (
            tokenizer,
            lambda ids, visibility=None: torch.ones(len(ids), 768),
        ),
    )
    from conftest import synthetic_fitted_phases

    synthetic_fitted_phases(cfg)
    condition_sentences.build_condition_sentences(
        cfg, data, ["train"], torch.device("cpu")
    )
    index = json.loads(Path(ev["condition_sentence_index_path"]).read_text())
    assert index["membership_sha256"] == sha256_file(
        cfg["grounding"]["predictions_path"]
    )
    previous = Path(ev["condition_sentences_path"]).read_bytes()
    index["membership_sha256"] = "different"
    Path(ev["condition_sentence_index_path"]).write_text(json.dumps(index))
    with pytest.raises(ValueError, match="evidence membership SHA differs"):
        condition_sentences.build_condition_sentences(
            cfg, data, ["val"], torch.device("cpu")
        )
    assert Path(ev["condition_sentences_path"]).read_bytes() == previous


def test_test_banks_require_coarse_val_selection(saved_pipeline, monkeypatch):
    from rcr.whoweave.evidence.candidate_bank import load_coarse_checkpoints

    cfg, data, path = saved_pipeline
    _authorize_test(monkeypatch)
    cfg["evidence"]["allow_test"] = True
    cfg["pipeline"].update(seed=0, seeds=[0])
    cfg["evidence"]["coarse_checkpoint_template"] = str(path)
    assert set(load_coarse_checkpoints(cfg, data, ["test"])) == {0}
    selection = path.parent / "selected.yaml"
    selected = yaml.safe_load(selection.read_text())
    for key in (
        "selected_checkpoint_sha256",
        "selected_validation_sha256",
        "selected_text_policy",
        "selected_retrieval",
    ):
        altered = {**selected, key: None}
        selection.write_text(yaml.safe_dump(altered))
        with pytest.raises(ValueError, match="validation-selected"):
            load_coarse_checkpoints(cfg, data, ["test"])
    selection.unlink()
    with pytest.raises(ValueError, match="selected.yaml"):
        load_coarse_checkpoints(cfg, data, ["test"])


def test_provenance_allows_split_extension_and_storage_reordering(config):
    from rcr.whoweave.rerank.provenance import evidence_fingerprint

    original = evidence_fingerprint(config)
    ev = config["evidence"]
    views = torch.load(ev["condition_sentences_path"], weights_only=True)
    index = json.loads(Path(ev["condition_sentence_index_path"]).read_text())
    n = len(views["vectors"])
    views["vectors"] = torch.cat(
        (torch.ones_like(views["vectors"][:1]), views["vectors"].flip(0))
    )
    index["sample_to_encoding_row"] = {
        sid: n - row for sid, row in index["sample_to_encoding_row"].items()
    } | {
        "new-test-query": 0,
    }
    torch.save(views, ev["condition_sentences_path"])
    Path(ev["condition_sentence_index_path"]).write_text(json.dumps(index))
    patches = torch.load(ev["scene_tokens_path"], weights_only=True)
    n = len(patches["coordinates"])
    patches["coordinates"] = torch.cat(
        (patches["coordinates"].flip(0), patches["coordinates"][:1])
    )
    patches["image_to_row"] = n - 1 - patches["image_to_row"]
    torch.save(patches, ev["scene_tokens_path"])
    # New held-out split content never changes the training-slice fingerprint.
    root = Path(ev["candidate_bank_dir"])
    for seed in [config["pipeline"]["seed"]]:
        test = torch.load(
            root / f"candidate-bank-seed-{seed}-test.pt", weights_only=True
        )
        test["image_features"][..., 0] += 10
        torch.save(test, root / f"candidate-bank-seed-{seed}-test.pt")
    assert evidence_fingerprint(config) == original


@pytest.mark.parametrize(
    "source",
    (
        "bank",
        "crop_vectors_path",
        "condition_sentences_path",
        "scene_tokens_path",
        "detection_patch_boxes_path",
        "identity_projections",
    ),
)
def test_provenance_rejects_same_size_content_changes(config, source):
    from rcr.whoweave.rerank.evaluate import _load_model
    from rcr.whoweave.rerank.train import train_reranker

    config["rerank"]["train"].update(epochs=1, validation_epochs=[1])
    train_reranker(config)
    ev = config["evidence"]
    root = Path(ev["candidate_bank_dir"])
    path = {
        "bank": root / "candidate-bank-seed-0-train.pt",
        "crop_vectors_path": Path(ev["crop_vectors_path"]),
        "condition_sentences_path": Path(ev["condition_sentences_path"]),
        "scene_tokens_path": Path(ev["scene_tokens_path"]),
        "detection_patch_boxes_path": Path(ev["detection_patch_boxes_path"]),
        "identity_projections": root / "coarse-0" / "best.pt",
    }[source]
    data = torch.load(path, weights_only=True)
    key = {
        "bank": "image_features",
        "crop_vectors_path": "body",
        "condition_sentences_path": "vectors",
        "scene_tokens_path": "coordinates",
        "detection_patch_boxes_path": "detection_patch_boxes",
    }.get(source)
    tensor = (
        data["identity_projections"]["body"]
        if source == "identity_projections"
        else data[key]
    )
    if source == "condition_sentences_path":
        row = tensor[0]  # first TRAIN query's view
    else:
        row = tensor
    row.reshape(-1)[0] += 1
    old_size = path.stat().st_size
    torch.save(data, path)
    assert path.stat().st_size == old_size
    with pytest.raises(
        ValueError,
        match="evidence content changed|normalization: upstream artifact.*SHA",
    ):
        _load_model(
            Path(config["rerank"]["output_dir"]) / "seed-0.pt",
            config,
            SimpleNamespace(device="cpu"),
        )


def test_paired_reference_aligns_ids_and_rejects_incompatible_queries(tmp_path):
    from rcr.whoweave.rerank.evaluate import aligned_reference

    ids = np.array(["q1", "q2", "q3"])
    cases = np.array(["DUAL", "GROUP", "INDIVIDUAL"])
    albums = np.array(["a", "b", "b"])
    metrics = np.array([0.2, 0.7, 0.5])
    order = [2, 0, 1]
    data = dict(
        split="val",
        sample_ids=ids[order],
        case_types=cases[order],
        album_components=albums[order],
        full_ap=metrics[order],
        id_filtered_full_ap=metrics[order],
        id_r1=metrics[order],
    )
    path = tmp_path / "reference.npz"
    np.savez(path, **data)
    aligned = aligned_reference(path, "val", ids, cases, albums)
    assert np.array_equal(aligned["full_ap"], metrics)
    for key, value in (
        ("split", "test"),
        ("sample_ids", np.array(["q1", "q1", "q3"])),
        ("sample_ids", np.array(["q1", "q2", "q4"])),
        ("case_types", cases),
        ("album_components", np.array(["x", "x", "x"])),
    ):
        np.savez(path, **(data | {key: value}))
        with pytest.raises(ValueError, match="reference"):
            aligned_reference(path, "val", ids, cases, albums)
    np.savez(path, full_ap=metrics)
    with pytest.raises(ValueError, match="identity metadata"):
        aligned_reference(path, "val", ids, cases, albums)


def test_checkpoint_without_content_provenance_is_refused(config, tmp_path):
    from rcr.whoweave.rerank.evaluate import _load_model
    from rcr.whoweave.rerank.train import CHECKPOINT_FORMAT

    path = tmp_path / "old-checkpoint.pt"
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "scorer_schema": scorer_schema(config),
            "model_state_dict": build_reranker(config).state_dict(),
            "seed": 0,
            "ablation": None,
            "config": config,
            "evidence": {"common": {"bytes": 123}},
        },
        path,
    )
    with pytest.raises(ValueError, match="lacks split content provenance"):
        _load_model(path, config, SimpleNamespace(device="cpu"))


@pytest.mark.parametrize(
    "defect",
    (
        "gallery_image_indices",
        "duplicate",
        "full_subset",
        "tail",
        "num_full_positives",
        "sample_ids",
    ),
)
def test_complete_gallery_metric_guards(config, defect):
    from rcr.whoweave.rerank.metrics import per_query_gallery_metrics

    run = load_reranker_evidence(config, ("val",), "cpu").banks["val"][0]
    assert set(per_query_gallery_metrics(run, run["image_features"][..., 0])) == {
        "full_ap",
        "id_filtered_full_ap",
        "full_r1",
        "id_r1",
    }
    if defect == "gallery_image_indices":
        run["gallery_image_indices"][-1] = run["gallery_image_indices"][0]
    elif defect == "duplicate":
        run["tail_image_indices"][0, 0] = run["candidate_image_indices"][0, 0]
    elif defect == "full_subset":
        run["tail_id_positive_mask"].zero_()
    elif defect == "tail":
        del run["tail_full_positive_mask"]
    elif defect == "num_full_positives":
        run["num_full_positives"] += 1
    else:
        run["sample_ids"][1] = run["sample_ids"][0]
    with pytest.raises(ValueError):
        per_query_gallery_metrics(run, run["image_features"][..., 0])


def test_metrics_match_canonical_ap(config):
    from rcr.evaluation.metrics import average_precision
    from rcr.whoweave.rerank.metrics import per_query_gallery_metrics

    run = load_reranker_evidence(config, ("val",), "cpu").banks["val"][0]
    metrics = per_query_gallery_metrics(run, run["image_features"][..., 0])
    order = run["image_features"][..., 0].argsort(dim=1, descending=True, stable=True)
    full = torch.cat(
        (run["full_positive_mask"].gather(1, order), run["tail_full_positive_mask"]), 1
    )
    same = torch.cat(
        (run["id_positive_mask"].gather(1, order), run["tail_id_positive_mask"]), 1
    )
    for i, (positives, keep) in enumerate(zip(full, same, strict=True)):
        ranking = list(range(len(positives)))
        targets = positives.nonzero().flatten().tolist()
        assert metrics["full_ap"][i] == average_precision(ranking, targets)
        assert metrics["id_filtered_full_ap"][i] == average_precision(
            [r for r in ranking if keep[r]], targets
        )


def test_train_evaluation_refuses_missing_complete_gallery_tail(config):
    from rcr.whoweave.rerank.evaluate import evaluate_reranker

    with pytest.raises(ValueError, match="TRAIN banks omit the coarse tail"):
        evaluate_reranker(config, "train")


def test_album_components_and_determinism_are_shared(config):
    from rcr.common import albums
    from rcr.whoweave.evidence import candidate_bank
    from rcr.whoweave.grounding import train as grounding_train
    from rcr.whoweave.rerank.train import _device

    assert candidate_bank.album_components is albums.album_components
    from rcr.common.crossfit import crossfit_folds

    fold_rows = [
        dict(
            sample_id=str(i),
            subjects=[{"identity_ids": [str(i)]}],
            query_image_id=f"a{i}_1",
            target_image_id=f"a{i}_2",
            positive_image_ids=[f"a{i}_2"],
        )
        for i in range(5)
    ]
    assert grounding_train.grounding_folds(fold_rows, 5) == crossfit_folds(fold_rows)
    rows = [
        dict(query_image_id="a_1", target_image_id="b_2", positive_image_ids=["c_3"]),
        dict(query_image_id="d_4", target_image_id="c_3", positive_image_ids=["d_5"]),
    ]
    components = albums.album_components(rows, ["a_1", "b_2", "d_4", "e_1"])
    assert len(set(components[:3])) == 1 and components[-1] == "e"
    torch.use_deterministic_algorithms(False)
    assert _device(config) == "cpu"
    assert torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("ablation", GOLDEN_ABLATIONS)
def test_ablation_train_evaluate_and_golden(config, tmp_path, ablation):
    config["ablation"] = ablation
    config["rerank"]["train"].update(epochs=1, validation_epochs=[1])
    _train_and_evaluate(config, tmp_path)
    _assert_golden(config)


@pytest.fixture
def patch_config(tmp_path, monkeypatch):
    # Component inventory/pixel tests supply a prebuilt public bank directly;
    # full TEST path resolution is exercised by the complete three-seed flow.
    from rcr.whoweave.features import test_inputs

    monkeypatch.setattr(test_inputs, "test_input_config", lambda cfg: cfg)
    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"].update(seed=0, seeds=[0])
    cfg["grounding"]["predictions_path"] = str(
        tmp_path / "grounding/reference-memberships.pt"
    )
    cfg["architecture"]["scene_basis_rank"] = 8
    cfg["rerank"]["model"]["apsi"]["basis_rank"] = 8
    cfg["evidence"]["scene_tokens"]["basis_rank"] = 8
    cfg["runtime"]["environment_lock"] = None
    ev = cfg["evidence"]
    ev.update(
        candidate_bank_dir=str(tmp_path / "banks"),
        scene_tokens_path=str(tmp_path / "scene-tokens.pt"),
        threads=2,
    )
    # Neither export nor listing should consult the configured GPU or model.
    cfg["runtime"]["device"] = "cuda"
    cfg["data"]["final_dir"] = str(tmp_path / "final")
    cfg["data"]["image_root"] = str(tmp_path / "originals")
    ids = ["z-wide", "a-tall", "m-square", "b-val", "c-seed21", "d-test", "unused"]
    dimensions = [(333, 91), (77, 291), (127, 127)] + [(100, 80)] * 4
    originals = Path(cfg["data"]["image_root"])
    originals.mkdir()
    generator = np.random.default_rng(17)
    rows = []
    for image_id, (width, height) in zip(ids, dimensions, strict=True):
        pixels = generator.integers(0, 256, (height, width, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(originals / f"{image_id}.png")
        rows.append({"image_id": image_id, "path": f"{image_id}.png"})
    Path(cfg["data"]["final_dir"]).mkdir()
    (Path(cfg["data"]["final_dir"]) / "images.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    folder = Path(ev["candidate_bank_dir"])
    folder.mkdir()
    _save_evidence(
        {"image_ids": ids, "image_sizes": torch.tensor(dimensions)},
        folder / "gallery-geometry.pt",
    )
    for seed, val in ((0, [2, 3, 4]), (21, [3, 4])):
        _save_evidence(
            {
                "train": {"candidate_image_indices": torch.tensor([[0, 1], [1, 2]])},
                "val": {"candidate_image_indices": torch.tensor([val])},
                "test": {"candidate_image_indices": torch.tensor([[5]])},
            },
            folder / f"candidate-bank-seed-{seed}.pt",
        )
    for seed in (0, 21):
        bank = torch.load(folder / f"candidate-bank-seed-{seed}.pt", weights_only=True)
        for split in ("train", "val", "test"):
            ids = bank[split]["candidate_image_indices"]
            bank[split].update(
                bank_schema=bank_schema(),
                candidate_detection_counts=torch.zeros_like(ids),
                image_features=torch.zeros(*ids.shape, 2),
            )
            _save_evidence(
                bank[split], folder / f"candidate-bank-seed-{seed}-{split}.pt"
            )
    from conftest import synthetic_fitted_phases

    synthetic_fitted_phases(cfg)
    return cfg


def test_test_patch_extension_never_refits_or_changes_retained_rows(
    patch_config, tmp_path, monkeypatch
):
    cfg = patch_config
    _authorize_test(monkeypatch)
    cfg["evidence"]["allow_test"] = True
    p = cfg["evidence"]["scene_tokens"]
    p["basis_rank"] = 8
    cfg["evidence"]["detection_patch_boxes_path"] = str(
        tmp_path / "detection-patch-boxes.pt"
    )
    common_path = Path(cfg["evidence"]["candidate_bank_dir"]) / "gallery-geometry.pt"
    common = torch.load(common_path, weights_only=True)
    common.update(boxes=torch.zeros(0, 4), offsets=torch.zeros(8, dtype=torch.long))
    _save_evidence(common, common_path)
    data = SimpleNamespace(
        gallery_ids=common["image_ids"],
        image_path=lambda image_id: Path(cfg["data"]["image_root"]) / f"{image_id}.png",
    )
    output = Path(cfg["evidence"]["scene_tokens_path"])
    with pytest.raises(FileNotFoundError, match="fitted TRAIN/VAL patch cache"):
        scene_tokens.build_scene_token_cache(cfg, data, ["test"], "cpu")
    generator = torch.Generator().manual_seed(42)
    previous = {
        "text_policy": PUBLIC_TEXT_POLICY,
        "coordinates": torch.randn(5, 256, 8, generator=generator).half(),
        "image_to_row": torch.tensor([0, 1, 2, 3, 4, -1, -1]),
        "basis": torch.eye(768)[:, :8],
        "basis_source": p["basis_source"],
        "retained_energy_fraction": 1.0,
        "seed": 0,
    }
    _save_evidence(previous, output)
    spatial = {
        "detection_patch_boxes": scene_tokens.detection_patch_boxes(
            common, p["image_size"], p["patch_size"]
        ),
        "image_coverage_mask": previous["image_to_row"] >= 0,
        "native_grid_size": p["native_grid_size"],
    }
    _save_evidence(spatial, cfg["evidence"]["detection_patch_boxes_path"])

    def never_fit(*args):
        pytest.fail("TEST must never refit the TRAIN basis")

    monkeypatch.setattr(scene_tokens, "fit_scene_basis", never_fit)

    class FrozenVision:
        vision_model = SimpleNamespace(head=None)

        def __call__(self, pixel_values):
            return SimpleNamespace(
                last_hidden_state=torch.ones(len(pixel_values), 256, 768)
            )

    monkeypatch.setattr(
        scene_tokens, "load_scene_encoder", lambda *a: (pixel_processor, FrozenVision())
    )
    monkeypatch.setattr(
        scene_tokens, "scene_token_vectors", lambda head, tokens: tokens
    )
    original = scene_tokens.read_scene_input
    opened = []

    def test_only(cfg, data, common, index):
        opened.append(index)
        assert index == 5  # Only the new TEST image; TRAIN/VAL are reused exactly.
        return original(cfg, data, common, index)

    monkeypatch.setattr(scene_tokens, "read_scene_input", test_only)
    scene_tokens.build_scene_token_cache(cfg, data, ["test"], "cpu")
    result = torch.load(output, weights_only=True)
    assert opened == [5]
    assert torch.equal(result["coordinates"][:5], previous["coordinates"])
    assert torch.equal(result["image_to_row"][:5], previous["image_to_row"][:5])
    assert torch.equal(result["basis"], previous["basis"])
    assert result["retained_energy_fraction"] == previous["retained_energy_fraction"]
    assert result["image_to_row"].tolist() == [0, 1, 2, 3, 4, 5, -1]
    assert torch.equal(
        torch.load(cfg["evidence"]["detection_patch_boxes_path"], weights_only=True)[
            "detection_patch_boxes"
        ],
        spatial["detection_patch_boxes"],
    )
    before = output.read_bytes()
    scene_tokens.build_scene_token_cache(cfg, data, ["test"], "cpu")
    assert opened == [5] and output.read_bytes() == before


def cli_config(cfg, tmp_path):
    path = tmp_path / "config.yaml"
    save_config(path, cfg)
    return ["--config", str(path)]


def pixel_processor(images, *, do_resize, return_tensors):
    assert do_resize is False and return_tensors == "pt"
    return {
        "pixel_values": torch.from_numpy(np.stack([np.array(i) for i in images]))
        .permute(0, 3, 1, 2)
        .float()
        / 255
    }


@pytest.mark.parametrize("size,quality", [(256, 95), (32, 81)])
def test_export_image_dir_pixels_are_bit_identical(
    patch_config, tmp_path, size, quality
):
    cfg = patch_config
    p = cfg["evidence"]["scene_tokens"]
    p.update(
        image_size=size, jpeg_quality=quality, native_grid_size=size // p["patch_size"]
    )
    cfg["rerank"]["model"]["apsi"]["grid_size"] = min(8, p["native_grid_size"])
    out = tmp_path / "export"
    args = cli_config(cfg, tmp_path)
    report = main(
        ["export-scene-inputs", *args, "--split", "all", "--output-dir", str(out)]
    )
    common, _, indices = scene_inputs.candidate_inventory(cfg, [], retain_built=True)
    assert report["exported_image_ids"] == sorted(common["image_ids"][:5])
    assert (out / "image-inventory.txt").read_text().splitlines() == report[
        "exported_image_ids"
    ]
    data = SimpleNamespace(
        image_path=lambda image_id: Path(cfg["data"]["image_root"]) / f"{image_id}.png"
    )
    originals = [
        scene_inputs.read_scene_input(cfg, data, common, i) for i in sorted(indices)
    ]
    expected = scene_tokens.scene_input_processor(pixel_processor, size, quality)(
        originals, "pt"
    )

    # Independent reference keeps today's coarse letterbox/JPEG sequence locked.
    def jpeg_reference(images, **kwargs):
        decoded = []
        for image in images:
            with io.BytesIO() as buffer:
                image.save(buffer, format="JPEG", quality=quality)
                buffer.seek(0)
                with Image.open(buffer) as source:
                    decoded.append(source.convert("RGB"))
        return pixel_processor(decoded, **kwargs)

    reference = _LetterboxProcessor(jpeg_reference, [size, size])(originals, "pt")
    assert torch.equal(expected["pixel_values"], reference["pixel_values"])
    p["prepared_image_dir"] = str(out)
    prepared = [
        scene_inputs.read_scene_input(cfg, None, common, i) for i in sorted(indices)
    ]
    actual = scene_tokens.scene_input_processor(
        pixel_processor, size, quality, prepared=True
    )(prepared, "pt")
    assert torch.equal(actual["pixel_values"], expected["pixel_values"])


def test_export_missing_only_and_split_selection(patch_config, tmp_path, monkeypatch):
    cfg = patch_config
    present, out = tmp_path / "present", tmp_path / "export"
    present.mkdir()
    (
        present / "b-val.jpg"
    ).touch()  # Filename inventory suffices for --exclude-present-in.
    original_write = scene_inputs.jpeg_bytes

    def checked_write(image, quality):
        assert (out / "image-inventory.txt").read_text().splitlines() == [
            "c-seed21",
            "m-square",
        ]
        assert quality == cfg["evidence"]["scene_tokens"]["jpeg_quality"]
        return original_write(image, quality)

    monkeypatch.setattr(scene_inputs, "jpeg_bytes", checked_write)
    report = main(
        [
            "export-scene-inputs",
            *cli_config(cfg, tmp_path),
            "--split",
            "val",
            "--exclude-present-in",
            str(present),
            "--output-dir",
            str(out),
        ]
    )
    assert report["exported_image_ids"] == ["c-seed21", "m-square"]
    assert (
        sorted(p.stem for p in out.glob("*.jpg") if not p.name.startswith("._"))
        == report["exported_image_ids"]
    )


def test_list_missing_uses_patch_rebuild_union_without_data_or_encoders(
    patch_config, tmp_path, capsys, monkeypatch
):
    cfg = patch_config
    cfg["data"]["final_dir"] = "absent-final-data"
    cfg["data"]["image_root"] = "absent-originals"
    present = tmp_path / "present"
    present.mkdir()
    (present / "m-square.jpg").touch()
    monkeypatch.setattr(
        scene_tokens, "load_scene_encoder", lambda *a: pytest.fail("loaded encoder")
    )
    report = main(
        [
            "build-evidence",
            *cli_config(cfg, tmp_path),
            "--split",
            "val",
            "--part",
            "scene-tokens",
            "--list-missing-images",
            str(present),
        ]
    )
    # Includes retained TRAIN candidates and both seeds, excludes locked TEST.
    assert report["missing_image_ids"] == ["a-tall", "b-val", "c-seed21", "z-wide"]
    assert capsys.readouterr().out.splitlines() == report["missing_image_ids"]
    assert (present / "image-inventory.txt").read_text().splitlines() == report[
        "missing_image_ids"
    ]
    assert not Path(cfg["evidence"]["scene_tokens_path"]).exists()


def test_missing_image_dir_fails_before_encoder_load(
    patch_config, tmp_path, monkeypatch
):
    cfg = patch_config
    cfg["evidence"]["scene_tokens"]["prepared_image_dir"] = str(tmp_path / "empty")
    common, _, _ = scene_inputs.candidate_inventory(cfg, ["val"])
    data = SimpleNamespace(gallery_ids=common["image_ids"])
    monkeypatch.setattr(
        scene_tokens, "load_scene_encoder", lambda *a: pytest.fail("loaded encoder")
    )
    with pytest.raises(FileNotFoundError, match="missing 5 image ids") as error:
        scene_tokens.build_scene_token_cache(cfg, data, ["val"], "cpu")
    for image_id in common["image_ids"][:5]:
        assert image_id in str(error.value)


def test_build_patches_reads_prepared_pixels(patch_config, tmp_path, monkeypatch):
    cfg = patch_config
    out = tmp_path / "export"
    scene_inputs.export_scene_inputs(cfg, split="all", output_dir=out)
    cfg["evidence"]["scene_tokens"]["prepared_image_dir"] = str(out)
    common, _, chosen = scene_inputs.candidate_inventory(cfg, [], retain_built=True)
    ids = common["image_ids"]
    ordered = sorted(chosen, key=lambda i: ids[i])
    pictures = [scene_inputs.read_scene_input(cfg, None, common, i) for i in ordered]
    expected = pixel_processor(pictures, do_resize=False, return_tensors="pt")

    class Encoded(Exception):
        pass

    def encode(*, pixel_values):
        assert torch.equal(pixel_values, expected["pixel_values"])
        raise Encoded

    model = SimpleNamespace(vision_model=SimpleNamespace(head=None))
    monkeypatch.setattr(
        scene_tokens,
        "load_scene_encoder",
        lambda *a: (pixel_processor, SimpleNamespaceModel(model, encode)),
    )
    # Sorting may use metadata paths, but these paths do not exist on this host.
    data = SimpleNamespace(gallery_ids=ids, image_path=lambda image_id: Path(image_id))
    with pytest.raises(Encoded):
        scene_tokens.build_scene_token_cache(cfg, data, ["val"], "cpu")


class SimpleNamespaceModel:
    def __init__(self, model, encode):
        self.vision_model = model.vision_model
        self.encode = encode

    def __call__(self, **kwargs):
        return self.encode(**kwargs)


def test_prepared_images_require_exact_size(patch_config, tmp_path):
    cfg = patch_config
    cfg["evidence"]["scene_tokens"]["prepared_image_dir"] = str(tmp_path)
    Image.new("RGB", (256, 255)).save(tmp_path / "z-wide.jpg")
    common, _, _ = scene_inputs.candidate_inventory(cfg, ["train"])
    with pytest.raises(ValueError, match=r"z-wide.*expected \(256, 256\)"):
        scene_inputs.read_scene_input(cfg, None, common, 0)
    with pytest.raises(ValueError, match="must already be 256x256"):
        scene_tokens.scene_input_processor(pixel_processor, 256, 95, prepared=True)(
            [Image.new("RGB", (255, 256))], "pt"
        )


def test_test_permission_and_missing_bank_split(patch_config, tmp_path, monkeypatch):
    cfg = patch_config
    args = cli_config(cfg, tmp_path)
    with pytest.raises(PermissionError, match="TEST is reserved"):
        main(
            [
                "export-scene-inputs",
                *args,
                "--split",
                "test",
                "--output-dir",
                str(tmp_path),
            ]
        )
    with pytest.raises(PermissionError, match="TEST is reserved"):
        main(
            [
                "build-evidence",
                *args,
                "--split",
                "test",
                "--part",
                "scene-tokens",
                "--list-missing-images",
                str(tmp_path),
            ]
        )
    _authorize_test(monkeypatch)
    cfg["evidence"]["allow_test"] = True
    report = scene_inputs.export_scene_inputs(
        cfg, split="test", output_dir=tmp_path / "test"
    )
    assert report["exported_image_ids"] == ["d-test"]
    common, _, indices = scene_inputs.candidate_inventory(
        cfg, ["val"], retain_built=True
    )
    assert "d-test" not in [common["image_ids"][i] for i in indices]
    path = Path(cfg["evidence"]["candidate_bank_dir"]) / "candidate-bank-seed-0-val.pt"
    path.unlink()
    with pytest.raises(ValueError, match="build the requested bank splits"):
        scene_inputs.export_scene_inputs(
            cfg, split="val", output_dir=tmp_path / "incomplete"
        )


def test_invalid_list_mode_and_lossless_export(patch_config, tmp_path):
    args = cli_config(patch_config, tmp_path)
    with pytest.raises(
        ValueError, match="requires --part scene-tokens without --compare-with"
    ):
        main(["build-evidence", *args, "--list-missing-images", str(tmp_path)])
    with pytest.raises(
        ValueError, match="requires --part scene-tokens without --compare-with"
    ):
        main(
            [
                "build-evidence",
                *args,
                "--part",
                "scene-tokens",
                "--compare-with",
                str(tmp_path),
                "--list-missing-images",
                str(tmp_path),
            ]
        )
    patch_config["evidence"]["scene_tokens"]["jpeg_quality"] = None
    with pytest.raises(ValueError, match="requires a non-null APSI jpeg_quality"):
        scene_inputs.export_scene_inputs(
            patch_config, split="all", output_dir=tmp_path / "lossless"
        )
    assert (tmp_path / "lossless" / "image-inventory.txt").exists()


def test_lossless_in_memory_path_unchanged():
    image = Image.fromarray(
        np.random.default_rng(18).integers(0, 256, (99, 77, 3), np.uint8)
    )
    expected = _LetterboxProcessor(pixel_processor, [256, 256])([image], "pt")
    actual = scene_tokens.scene_input_processor(pixel_processor, 256, None)(
        [image], "pt"
    )
    assert torch.equal(actual["pixel_values"], expected["pixel_values"])


def test_direct_score_from_gallery_to_loss_and_val(config, monkeypatch):
    """Exercise actual initial retrieval, bank packing, scoring and stable tail."""
    from rcr.whoweave.coarse import ranking
    from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
    from rcr.whoweave.evidence.candidate_bank import pack_candidate_bank
    from rcr.whoweave.rerank.evidence import public_evidence, scoring_run
    from rcr.whoweave.rerank.metrics import listwise_loss, per_query_gallery_metrics

    def forbidden(*args, **kwargs):
        pytest.fail("reference-candidate assignment called")

    # Trap only the former ranking entry points, never the shared GT/decoder solver.
    for name in ("assign_targets", "partial_identity_matching", "shortlist_evidence"):
        monkeypatch.setattr(ranking, name, forbidden, raising=False)
    ev = load_reranker_evidence(config, ("train", "val"), "cpu")
    moments = fit_normalization_moments(ev, ev.banks["train"], torch.arange(6), config)
    assert [tuple(t.shape) for t in moments["image_features"]] == [(2,), (2,)]
    train = ev.banks["train"][0]["image_features"].flatten(0, 1)
    torch.testing.assert_close(moments["image_features"][0], train.mean(0))
    torch.testing.assert_close(moments["image_features"][1], train.std(0))
    # A real empty image at index 7 and a stable tie among three positive cosines.
    ev.offsets[-1] = ev.offsets[-2]
    gallery = ev.image_ids
    pixels = torch.tensor([[1.0, 0.0]] * 4 + [[-1.0, 0.0]] * 3 + [[1.0, 0.0]])
    features = torch.tensor([[1.0, 0.0]]).expand(int(ev.offsets[-1]), 2)
    cache = SimpleNamespace(
        by_id={g: i for i, g in enumerate(gallery)},
        counts=ev.offsets.diff(),
        offsets=ev.offsets,
        require=lambda *a: None,
        slots=lambda rows: rows,
        crop_vectors=lambda slots: (
            features,
            features,
            torch.ones(len(features), dtype=torch.bool),
        ),
        global_features=lambda rows: pixels[rows],
    )
    sid = "val__q1"
    sample = dict(
        sample_id=sid,
        query_image_id=gallery[0],
        subjects=[{"subject_id": 1, "gold": [1]}],
        final_change="then retrieve target images where Subject 1 is smiling",
    )
    coarse = SimpleNamespace(
        identity_weights=(torch.eye(2), torch.eye(2)),
        scoring={"initial_weights": [0.25, 0.75], "shortlist_size": 4},
        memberships=ReferenceMembershipPredictions(
            {sid: dict(member_detection_indices=[[0]], member_probabilities=[[0.8]])},
            "fixture",
        ),
    )
    out = ranking.retrieve_rankings(
        [sample],
        cache,
        coarse,
        SimpleNamespace(get=lambda texts: pixels[:1]),
        "cpu",
        gallery_ids=gallery,
    )
    assert out["rankings"].tolist() == [[1, 2, 3, 7, 4, 5, 6]]
    assert out["shortlist_indices"].tolist() == [[1, 2, 3, 7]]
    assert out["reference_membership"].tolist() == [[[1.0, 0.0]]]
    cosine = pixels[1:, 0]
    expected = (1 - cosine.mean()) / cosine.std(unbiased=False)
    torch.testing.assert_close(out["z_caption"], expected.expand(1, 4))
    row = pack_candidate_bank(out, [sample], cache, width=6)
    assert row["candidate_detection_counts"].tolist() == [[3, 1, 2, 0]]
    assert row["image_features"].shape == (1, 4, 2)
    assert torch.equal(
        row["image_features"][..., 0], expected.half().float().expand(1, 4)
    )
    assert torch.equal(
        row["image_features"][..., 1], torch.tensor([[3.0, 1.0, 2.0, 0.0]]).log1p()
    )
    row.update(
        bank_schema=bank_schema(),
        sample_ids=[sid],
        split="val",
        reference_image_indices=torch.tensor([0]),
        gallery_image_indices=torch.arange(8),
        tail_image_indices=out["rankings"][:, 4:],
        full_positive_mask=torch.tensor([[False, True, False, False]]),
        id_positive_mask=torch.tensor([[False, True, True, False]]),
        tail_full_positive_mask=torch.tensor([[False, True, False]]),
        tail_id_positive_mask=torch.tensor([[False, True, False]]),
        num_full_positives=torch.tensor([2.0]),
    )
    run = ev._pack(row, ev.banks["val"][0]["identity_vectors"])
    assert not any(
        k.startswith(("correspondence_", "assigned_", "subject_coverage"))
        for bundle in (out, row, run)
        for k in bundle
    )
    model = build_reranker(config)
    assert model.fusion.hidden_layers[0].in_features == 18
    with torch.no_grad():
        model.fusion.output_layer.bias.fill_(2.75)
    scores = model(public_evidence(ev), scoring_run(run), torch.tensor([0]), moments)
    assert torch.equal(scores, torch.full((1, 4), 2.75))
    loss = listwise_loss(scores, run["full_positive_mask"])
    assert loss.item() == pytest.approx(np.log(4))
    loss.backward()
    assert model.fusion.output_layer.weight.grad is not None
    val = score_shortlist(ev, model.eval(), moments, run, 1)
    assert torch.equal(val, scores)
    metrics = per_query_gallery_metrics(run, val, diagnostics=True)
    assert metrics["candidate_recall"][0] == 0.5
    assert metrics["full_ap"][0] == pytest.approx((1 / 2 + 2 / 6) / 2)


def test_two_column_contract_rejects_stale_artifacts(config, tmp_path):
    from rcr.whoweave.evidence import load_candidate_bank_split, validate_bank_features
    from rcr.whoweave.evidence.fitted import validate_image_moments
    from rcr.whoweave.rerank.evaluate import _load_model
    from rcr.whoweave.rerank.train import CHECKPOINT_FORMAT

    raw = load_candidate_bank_split(config, 0, "train")
    assert raw["bank_schema"]["image_feature_names"] == ["z_caption", "log1p(n)"]
    for invalid in (
        {"bank_schema": {}},
        {"bank_schema": {**bank_schema(), "text_policy": "obsolete"}},
        {"image_features": torch.ones(6, 4, 5)},
        {
            "bank_schema": {
                **bank_schema(),
                "image_feature_names": ["log1p(n)", "z_caption"],
            }
        },
    ):
        with pytest.raises(ValueError, match="two-column"):
            validate_bank_features({**raw, **invalid})
    with pytest.raises(ValueError, match="two finite TRAIN"):
        validate_image_moments({"image_features": (torch.zeros(5), torch.ones(5))})
    path = tmp_path / "wrong-architecture.pt"
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "scorer_schema": {**scorer_schema(config), "architecture": "per-subject"},
            "model_state_dict": {"fusion.hidden_layers.0.weight": torch.empty(32, 18)},
        },
        path,
    )
    with pytest.raises(ValueError, match="shared sentence"):
        _load_model(path, config, None)
    stale = scorer_schema(config)
    stale["condition"]["text_policy"] = "obsolete"
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "scorer_schema": stale,
            "model_state_dict": build_reranker(config).state_dict(),
        },
        path,
    )
    with pytest.raises(ValueError, match="shared sentence"):
        _load_model(path, config, None)
    path = tmp_path / "five.pt"
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "scorer_schema": scorer_schema(config),
            "model_state_dict": {"fusion.hidden_layers.0.weight": torch.empty(32, 21)},
        },
        path,
    )
    with pytest.raises(ValueError, match="two image inputs"):
        _load_model(path, config, None)
