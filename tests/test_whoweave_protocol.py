"""Official protocol invariants on tiny CPU tensors; no real models or features."""

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from rcr.common.config import load_config
from rcr.common.protocol import seed_config, selection_key
from rcr.common.runtime import isolated_evaluation, rng_state, seed_everything
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.grounding.model import GEOMETRY
from rcr.whoweave.grounding.train import (
    aligned_subject_mean_f1,
    fit_grounder,
    grounding_folds,
)


def _grounding_tiny():
    settings = load_config("configs/whoweave.yaml")["grounding"]
    settings.update(
        epochs=3,
        validation_epochs=[1, 2, 3],
        token_length=3,
        matching_rank=4,
        batch_size=2,
    )
    g = torch.Generator().manual_seed(33)
    items = [
        {
            "text_start": i,
            "text": torch.randn(1, 768, generator=g),
            "body": torch.randn(2, 768, generator=g),
            "head": torch.randn(2, 768, generator=g),
            "geom": torch.randn(2, GEOMETRY, generator=g),
            "gold": torch.tensor([[True, False]]),
        }
        for i in range(4)
    ]
    tokens = {
        "states": torch.randn(4, 3, 768, generator=g),
        "token_lengths": torch.full((4,), 3),
    }
    return settings, items, tokens


def test_locked_schedules_and_seed_paths():
    cfg = load_config("configs/whoweave.yaml")
    assert cfg["pipeline"]["seeds"] == [0, 7, 21]
    assert cfg["coarse"]["train"]["identity"]["epochs"] == 10
    assert cfg["coarse"]["train"]["identity"]["validation_epochs"] == [3, 7, 10]
    assert (1405 + 31) // 32 == 44
    assert round(450 / 44) == 10
    for s in (0, 7, 21):
        bound = seed_config(cfg, s)
        assert f"seed-{s}/grounding" in bound["grounding"]["predictions_path"]
        assert f"seed-{s}/coarse" in bound["coarse"]["checkpoint"]
        assert f"seed-{s}/evidence" in bound["evidence"]["scene_tokens_path"]
        assert f"seed-{s}/rerank" in bound["rerank"]["output_dir"]
        assert bound["data"] == cfg["data"]
    with pytest.raises(ValueError):
        seed_config(cfg, 4)


def test_hand_computed_membership_f1_and_selection_ties():
    items = [{"gold": torch.tensor([[1, 1, 0], [0, 0, 1]], dtype=torch.bool)}]
    pred = [{"member_detection_indices": [[0], [1, 2]]}]
    assert aligned_subject_mean_f1(pred, items) == pytest.approx(2 / 3)
    a = {"candidate_recall": 0.9, "full_map": 0.3}
    b = {"candidate_recall": 0.8, "full_map": 0.99}
    assert selection_key("coarse", a, 10) > selection_key("coarse", b, 3)
    assert selection_key("coarse", a, 3) > selection_key("coarse", a, 10)
    assert selection_key(
        "rerank", {"full_map": 0.4, "macro_full_map": 0.6}, 5
    ) > selection_key("rerank", {"full_map": 0.6, "macro_full_map": 0.4}, 10)


def test_identity_album_fold_isolation():
    rows = [
        {
            "sample_id": "a",
            "query_image_id": "x_1",
            "target_image_id": "y_2",
            "positive_image_ids": ["z_3"],
        },
        {
            "sample_id": "b",
            "query_image_id": "z_4",
            "target_image_id": "w_5",
            "positive_image_ids": ["w_6"],
        },
        {
            "sample_id": "c",
            "query_image_id": "v_1",
            "target_image_id": "v_2",
            "positive_image_ids": ["v_3"],
        },
    ]
    rows.extend(
        dict(
            sample_id=f"extra-{i}",
            query_image_id=f"extra{i}_1",
            target_image_id=f"extra{i}_2",
            positive_image_ids=[f"extra{i}_2"],
        )
        for i in range(3)
    )
    for i, row in enumerate(rows):
        row["subjects"] = [{"identity_ids": [f"person-{i}"]}]
    first, digest = grounding_folds(rows, 5)
    assert first["a"] == first["b"] and first["a"] != first["c"]
    assert grounding_folds(rows, 5) == (first, digest)
    assert grounding_folds(rows[::-1], 5)[0] == first


def test_validation_restores_every_rng_and_module_mode():
    seed_everything(7)
    g, n = torch.Generator().manual_seed(7), np.random.default_rng(7)
    model = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(3, 1)).train()
    before = rng_state(g, n)
    with isolated_evaluation(model, g, n):
        assert not model.training and not torch.is_grad_enabled()
        random.random()
        np.random.rand()
        torch.rand(1)
        torch.rand(1, generator=g)
        n.random()
    assert model.training
    assert tensor_digest(rng_state(g, n)) == tensor_digest(before)


def test_grounding_validation_and_resume_are_bit_exact(tmp_path, monkeypatch):
    from rcr.whoweave.grounding import train as stage

    settings, items, tokens = _grounding_tiny()
    plain = fit_grounder(items, settings, tokens, "cpu", seed=7)

    def validate(model):
        random.random()
        np.random.rand()
        torch.rand(11)
        return {"aligned_subject_mean_f1": 0.5}

    complete = fit_grounder(
        items,
        settings,
        tokens,
        "cpu",
        seed=7,
        output=tmp_path / "complete",
        signature="same",
        validate=validate,
    )
    assert tensor_digest(plain.state_dict()) == tensor_digest(complete.state_dict())
    original_save = stage.save_torch

    def stop_after_epoch(value, path):
        original_save(value, path)
        if path.name == "epoch-1.pt":
            raise InterruptedError("synthetic interruption")

    with monkeypatch.context() as patch:
        patch.setattr(stage, "save_torch", stop_after_epoch)
        with pytest.raises(InterruptedError):
            fit_grounder(
                items,
                settings,
                tokens,
                "cpu",
                seed=7,
                output=tmp_path / "resumed",
                signature="same",
                validate=validate,
            )
    resumed = fit_grounder(
        items,
        settings,
        tokens,
        "cpu",
        seed=7,
        output=tmp_path / "resumed",
        signature="same",
        validate=validate,
    )
    assert tensor_digest(complete.state_dict()) == tensor_digest(resumed.state_dict())
    for key in (
        "optimizer_state_dict",
        "rng_state",
        "epoch",
        "steps",
        "selection_table",
    ):
        a = torch.load(tmp_path / "complete/last.pt", weights_only=True)
        b = torch.load(tmp_path / "resumed/last.pt", weights_only=True)
        assert tensor_digest(a[key]) == tensor_digest(b[key])
    with pytest.raises(ValueError, match="cannot resume"):
        fit_grounder(
            items,
            settings,
            tokens,
            "cpu",
            seed=7,
            output=tmp_path / "resumed",
            signature="changed",
        )


def test_coarse_validation_does_not_perturb_optimizer(tmp_path):
    from rcr.whoweave.coarse.identity import train_identity_projections
    from rcr.whoweave.coarse.training_run import TrainingRun

    cfg = load_config("configs/whoweave.yaml")
    cfg["wandb"]["enabled"] = False
    settings = cfg["coarse"]["train"]["identity"]
    settings.update(epochs=3, validation_epochs=[1, 2, 3])
    g = torch.Generator().manual_seed(3)
    body, head = torch.randn(8, 768, generator=g), torch.randn(8, 768, generator=g)
    labels = torch.arange(4).repeat_interleave(2)
    tables = [[np.array([2 * i, 2 * i + 1]) for i in range(4)]] * 2

    def validate(epoch, weights):
        random.random()
        np.random.rand()
        torch.rand(9)
        return {"full_map": 0.5}

    weights = []
    for name, callback in (("plain", None), ("validation", validate)):
        out = tmp_path / name
        out.mkdir()
        seed_everything(21)
        run = TrainingRun(cfg, out, {}, "cpu", resume=False)
        w, _ = train_identity_projections(
            body, head, labels, tables, 21, settings, "cpu", run=run, validate=callback
        )
        weights.append(w)
    assert tensor_digest(weights[0]) == tensor_digest(weights[1])


def test_three_seed_cpu_flow(tmp_path, monkeypatch):
    """Real orchestration/optimizers, synthetic frozen vectors, no image encoders."""
    from conftest import prepared_workflow
    from reader_helpers import tiny_loader

    from rcr.whoweave.reader import model as reader_model

    monkeypatch.setattr(reader_model, "load_condition_text_encoder", tiny_loader)

    from rcr.common.config import save_config
    from rcr.common.io import sha256_file
    from rcr.common.protocol import pipeline_lock
    from rcr.whoweave.evidence import (
        condition_sentences,
        scene_tokens,
    )
    from rcr.whoweave.grounding import train as grounding
    from tools.run import main

    cfg = prepared_workflow(tmp_path / "inputs", train_queries=1, identity_groups=5)
    cfg["pipeline"].update(
        seed=None,
        seeds=[0, 7, 21],
        output_root=str(tmp_path / "official/pipelines"),
        results_root=str(tmp_path / "official/published"),
    )
    cfg["architecture"].update(token_length=32, scene_basis_rank=4)
    cfg["evidence"]["condition_sentences"]["token_length"] = 32
    cfg["grounding"].update(
        epochs=2,
        validation_epochs=[1, 2],
        matching_rank=4,
        token_length=32,
        threads=1,
        num_folds=5,
    )
    cfg["role_reader"]["epochs"] = 2
    cfg["position_reader"]["epochs"] = 2
    cfg["rerank"]["train"].update(
        epochs=2,
        validation_epochs=[1, 2],
        batch_size=2,
        normalization_batch_size=2,
    )
    cfg["rerank"]["model"]["apsi"].update(basis_rank=4, grid_size=1)
    cfg["evidence"]["scene_tokens"].update(
        basis_rank=4,
        native_grid_size=2,
        image_size=32,
        patch_size=16,
        image_sampling_draws=4,
        max_sampled_patches=8,
        max_sampled_crops=8,
    )
    cfg["coarse"]["scoring"]["shortlist_size"] = 2
    cfg["evidence"]["candidate_bank"].update(top_k=2, train_gallery_partitions=1)
    cfg["evidence"]["threads"] = 1

    def vectors(texts, path, *args):
        if not path.exists():
            path.touch()
        return torch.nn.functional.normalize(torch.ones(len(texts), 768), dim=-1)

    def tokens(texts, path, *args):
        if not path.exists():
            path.touch()
        return {
            "states": torch.ones(len(texts), 32, 768),
            "token_lengths": torch.full((len(texts),), 32),
        }

    monkeypatch.setattr(grounding, "cache_description_vectors", vectors)
    monkeypatch.setattr(grounding, "cache_description_token_states", tokens)

    def public_decoder(model, items, *args):
        return [
            {
                "member_detection_indices": [[s] for s in range(len(it["text"]))],
                "member_probabilities": [[0.9] for _ in it["text"]],
            }
            for it in items
        ]

    monkeypatch.setattr(grounding, "predict_member_sets", public_decoder)

    # Frozen stubs; real sentence and split builders.
    import re
    from contextlib import contextmanager

    from rcr.whoweave.features import pretrained

    def tokenizer(texts, **kwargs):
        offsets = [[m.span() for m in re.finditer(r"\S+", text)] for text in texts]
        return {
            "input_ids": [[i + 2 for i in range(len(row))] for row in offsets],
            "offset_mapping": offsets,
        }

    tokenizer.eos_token_id = 1

    class TextTower(torch.nn.Module):
        def forward(self, ids, visibility=None):
            visible = torch.ones_like(ids).float() if visibility is None else visibility
            phase = (ids * visible).sum(-1, keepdim=True)
            return torch.nn.functional.normalize(
                torch.sin(phase / (torch.arange(768, device=ids.device) + 1)), dim=-1
            )

    monkeypatch.setattr(
        condition_sentences,
        "load_condition_text_encoder",
        lambda *a: (tokenizer, TextTower()),
    )
    monkeypatch.setattr(
        pretrained,
        "read_pretrained_constants",
        lambda cfg: ({"scene_logit_scale": 112.9, "eos_token_id": 1}, []),
    )

    @contextmanager
    def units(config, data, common, images, device):
        all_units = (
            np.random.default_rng(123)
            .normal(size=(len(data.gallery_ids), 4, 768))
            .astype(np.float16)
        )
        yield all_units[images]

    monkeypatch.setattr(scene_tokens, "native_scene_units", units)

    from rcr.whoweave.evidence import candidate_bank
    from rcr.whoweave.features.encoders import PooledTextCache

    prompts = PooledTextCache(cfg["data"]["pooled_text_cache"])

    def caption_replay(texts, *args, **kwargs):
        assert all(t not in prompts for t in texts)
        return -prompts.vectors[0].expand(len(texts), -1)

    monkeypatch.setattr(candidate_bank, "encode_native_text", caption_replay)
    config_path = tmp_path / "flow.yaml"
    save_config(config_path, cfg)

    def call(command, seed=None, split=None, sets=(), part=None):
        args = [command, "--config", str(config_path)]
        if command == "evaluate-reranker":
            args.append("--paper")
        if seed is not None:
            args += ["--seed", str(seed)]
        if split is not None:
            args += ["--split", split]
        if part:
            args += ["--part", part]
        if sets:
            args += ["--set", *sets]
        return main(args)

    from rcr.common import official

    # The fixture completes explicitly shortened budgets; full schedules remain
    # enforced by independent official-authorization tests.
    monkeypatch.setattr(official, "validate_official_schedule", lambda cfg: None)
    hashes = []
    for seed in (0, 7, 21):
        call("register-seed", seed)
        call("train-grounding", seed)
        call("train-coarse", seed)
        call("fit-evidence", seed)
        call("build-evidence", seed)
        call("train-role-reader", seed)
        call("train-position-reader", seed)
        call("train-reranker", seed)
        call("train-role-term", seed)
        bound = seed_config(cfg, seed)
        record = pipeline_lock(bound)
        assert record["seed"] == seed
        from rcr.whoweave.evidence.condition_sentences import training_sentence_digest
        from rcr.whoweave.evidence.fitted import load_phase

        phase = load_phase(bound, "scene-basis")
        assert phase["details"]["train_sentence_digest"] == training_sentence_digest(
            bound
        )
        call("evaluate-reranker", seed, "val")
        call("lock-seed", seed)
        from rcr.common.campaign import verify_seed

        assert verify_seed(bound)["methods"] == ["main"]
        # Regression: the third VAL publication sees only two main TEST seeds.
        with monkeypatch.context() as gate:
            gate.setenv("ALLOW_TEST", "1")
            gate.setenv("WHOWEAVE_TEST_GATE", "test")
            call("predict-grounding", seed)
            flags = ("evidence.allow_test=true", "rerank.evaluate.allow_test=true")
            call("build-evidence", seed, "test", flags)
            call("evaluate-reranker", seed, "test", flags)
        hashes.append(sha256_file(bound["grounding"]["predictions_path"]))
        call("train-grounding", seed)  # compatible reuse
        call("build-evidence", seed)  # provenance checked, no rebuild
        call("train-reranker", seed)  # completed resume
    assert len(set(hashes)) == 3

    from rcr.common.official import lock_official_manifest
    from rcr.whoweave.ablation import TRAINED_METHODS

    before = official.campaign_inputs(cfg)
    # SHA verification alone would not catch an identical rewrite on resume.
    original_times = {p: Path(p).stat().st_mtime_ns for p in before}
    for seed in (0, 7, 21):
        for name in TRAINED_METHODS:
            call("train-reranker", seed, sets=(f"ablation={name}",))
            if name in (
                "without-role-term",
                "joint-role-coefficient",
                "swap-gradient-role-coefficient",
            ):
                from rcr.whoweave.rerank import role_term

                def forbidden_fit(*args, **kwargs):
                    raise AssertionError(
                        "zero/joint coefficient control must not post-fit beta"
                    )

                with monkeypatch.context() as control:
                    control.setattr(role_term, "fit_beta", forbidden_fit)
                    call("train-role-term", seed, sets=(f"ablation={name}",))
            else:
                call("train-role-term", seed, sets=(f"ablation={name}",))
            arm_cfg = seed_config({**cfg, "ablation": name}, seed)
            if name in ("refit-views", "without-cross-fitting"):
                refit = load_phase(arm_cfg, "role-reader-refit")["values"]
                role = load_phase(arm_cfg, "role-reader")["values"]
                assert refit["selected_epochs"] == role["selection"]["selected_epochs"]
                assert len(refit["history"]) == refit["selected_epochs"]
            if name in ("unary-position", "sentence-free-position"):
                position = load_phase(arm_cfg, "position-reader")["values"]
                assert len(position["fold_states"]) == 5
                assert all(len(h) == 2 for h in position["histories"])
            if name == "without-role-term":
                assert (
                    load_phase(arm_cfg, "role-term")["values"]["beta"].count_nonzero()
                    == 0
                )
            # The first completed arm coexists with many partial VAL cohorts.
            call("evaluate-reranker", seed, "val", sets=(f"ablation={name}",))
    assert not (tmp_path / "official/published/summary.json").exists()
    # Fixed-checkpoint diagnostic CLI: source views and statistics stay frozen.
    from tools.probes import main as probes_main

    probes_main(
        [
            "--config",
            str(config_path),
            "--kind",
            "all",
            "--output",
            str(tmp_path / "oracle/probes"),
        ]
    )
    probes = tmp_path / "oracle/probes"
    report = json.loads((probes / "report.json").read_text())
    n = report["paired_membership_swap"]["all"]["n"]
    assert n > 0
    for seed in (0, 7, 21):
        swap = report["seeds"][str(seed)]["membership-swap"]
        assert swap["direction"] == "main - perturbed"
        with np.load(probes / f"membership-swap-seed-{seed}.npz") as arrays:
            assert len(arrays["sample_ids"]) == n
            for case in np.unique(arrays["case_types"]):
                use = arrays["case_types"] == case
                assert swap["groups"][f"{case}/coverage"] == {
                    "n": int(use.sum()),
                    "eligible": int(arrays["swap_eligible"][use].sum()),
                    "missing_sentence": int(arrays["missing_sentence"][use].sum()),
                }

    from rcr.whoweave.grounding.paper import ARMS, evaluate_grounders

    for seed in (0, 7, 21):
        bound = seed_config(cfg, seed)
        for arm in ARMS:
            main(
                [
                    "train-grounding",
                    "--config",
                    str(config_path),
                    "--seed",
                    str(seed),
                    "--grounding-arm",
                    arm,
                ]
            )
        evaluate_grounders(bound, "val")
    from tools.sigir_report import collect, interim, render, render_csv

    call("study-probes", split="val")
    assert "Interim VAL" in render(interim(cfg, 0))
    paper = collect(cfg, "val")
    assert "With APSI position bias" in render(paper)
    assert "appendix,without-cross-fitting" in render_csv(paper)
    assert "ap" in paper["diagnostics"]["main"]
    assert len(paper["grounding"]) == 6
    assert "S_init" in paper["retrieval"]
    assert "main minus fixed_shortlist_full_ap" in paper["probes"]
    lock_official_manifest(cfg)
    control_states = {}
    for seed in (0, 7, 21):
        path = Path(seed_config(cfg, seed)["evidence"]["condition_sentences_path"])
        control_states[path] = path.read_bytes()

    def never_fit(*args, **kwargs):
        raise AssertionError("VAL/TEST must never fit")

    with monkeypatch.context() as guard:
        from rcr.whoweave.coarse import identity
        from rcr.whoweave.coarse import train as coarse_train
        from rcr.whoweave.rerank import train as rerank_train

        for module, names in (
            (grounding, ("train_grounding", "fit_grounder")),
            (coarse_train, ("train",)),
            (identity, ("train_identity_projections",)),
            (scene_tokens, ("fit_scene_basis", "fit_scene_projection")),
            (
                rerank_train,
                (
                    "fit_normalization_moments",
                    "fit_normalization_phase",
                    "fit_reranker",
                ),
            ),
        ):
            for name in names:
                guard.setattr(module, name, never_fit)
        monkeypatch.setenv("ALLOW_TEST", "1")
        monkeypatch.setenv("WHOWEAVE_TEST_GATE", "test")
        call("verify-official")
        for seed in (0, 7, 21):
            evaluate_grounders(seed_config(cfg, seed), "test")
        from rcr.common.official import official_methods

        for name in official_methods()[1:]:
            call(
                "evaluate-reranker",
                split="test",
                sets=(f"ablation={name}", "rerank.evaluate.allow_test=true"),
            )
    call(
        "study-probes",
        split="test",
        sets=("evidence.allow_test=true", "rerank.evaluate.allow_test=true"),
    )
    assert len(collect(cfg, "test")["grounding"]) == 6
    monkeypatch.delenv("WHOWEAVE_TEST_GATE")
    monkeypatch.delenv("ALLOW_TEST")
    for path, original in control_states.items():
        assert path.read_bytes() == original, path
    assert before == official.campaign_inputs(cfg)
    assert original_times == {p: Path(p).stat().st_mtime_ns for p in before}
    from rcr.whoweave.rerank.results import aggregate_results

    summary = aggregate_results(tmp_path / "official/published")
    assert any(row["row_type"] == "paired_seed_delta" for row in summary["rows"])
    main_summary = call("seeds-report")
    assert all(
        r["configuration"] in ("WhoWeave", "Initial retrieval")
        or (
            r["configuration"].startswith("WhoWeave − ")
            and r["row_type"] == "binding_diagnostic"
        )
        for r in main_summary["rows"]
    )
    assert {r["split"] for r in main_summary["rows"]} == {"val", "test"}
    # Every fitted phase must remain present and byte-identical during inference.
    from rcr.whoweave.evidence.fitted import phase_path

    bound = seed_config(cfg, 0)
    for phase in (
        "grounding",
        "identity",
        "pretrained",
        "scene-basis",
        "role-reader",
        "position-reader",
        "role-term",
        "normalization",
    ):
        path = phase_path(bound, phase)
        original = path.read_bytes()
        path.write_bytes(original + b"tampered")
        with pytest.raises(ValueError, match="SHA|locked"):
            call("evaluate-reranker", 0, "val")
        path.write_bytes(original)
        absent = path.with_suffix(".absent")
        path.rename(absent)
        with pytest.raises((ValueError, FileNotFoundError), match="missing|SHA|locked"):
            call("evaluate-reranker", 0, "val")
        absent.rename(path)
    for arm, phase in (
        ("without-cross-fitting", "role-reader-refit"),
        ("sentence-free-position", "position-reader"),
    ):
        local = seed_config({**cfg, "ablation": arm}, 0)
        path = phase_path(local, phase)
        original = path.read_bytes()
        path.write_bytes(original + b"tampered")
        with pytest.raises(ValueError, match="SHA|locked"):
            call("evaluate-reranker", 0, "val", sets=(f"ablation={arm}",))
        path.write_bytes(original)
    wrong = seed_config(cfg, 7)
    wrong["grounding"]["predictions_path"] = seed_config(cfg, 0)["grounding"][
        "predictions_path"
    ]
    from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions

    with pytest.raises(ValueError, match="seed"):
        ReferenceMembershipPredictions.from_config(wrong)


def test_reranker_validation_and_resume_are_bit_exact(tmp_path, monkeypatch):
    import test_whoweave

    from rcr.whoweave.ablation import load_reranker_evidence
    from rcr.whoweave.rerank import train as stage

    root = tmp_path / "bundle"
    root.mkdir()
    cfg = test_whoweave.config.__wrapped__(root)
    cfg["rerank"]["train"].update(epochs=2, validation_epochs=[1, 2])
    ev = load_reranker_evidence(cfg, ("train", "val"), "cpu")
    original = ev.banks.pop("val")
    plain, _, _ = _fit_stage(stage, cfg, ev, 0)
    ev.banks["val"] = original
    complete = tmp_path / "complete"
    complete.mkdir()
    model, _, _ = _fit_stage(stage, cfg, ev, 0, output=complete, signature="same")
    assert tensor_digest(model.state_dict()) == tensor_digest(plain.state_dict())
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    save = stage.save_torch

    def stop(value, path):
        save(value, path)
        if path.name == "epoch-1.pt":
            raise InterruptedError("synthetic interruption")

    with monkeypatch.context() as patch:
        patch.setattr(stage, "save_torch", stop)
        with pytest.raises(InterruptedError):
            _fit_stage(stage, cfg, ev, 0, output=interrupted, signature="same")
    resumed, _, _ = _fit_stage(stage, cfg, ev, 0, output=interrupted, signature="same")
    assert tensor_digest(resumed.state_dict()) == tensor_digest(model.state_dict())
    for key in ("optimizer_state_dict", "rng_state", "steps", "selection_table"):
        a = torch.load(complete / "last.pt", weights_only=True)
        b = torch.load(interrupted / "last.pt", weights_only=True)
        assert tensor_digest(a[key]) == tensor_digest(b[key])


def test_official_environment_lock_and_strict_determinism_refuse():
    from rcr.common.runtime import check_environment, configure_determinism

    cfg = load_config("configs/whoweave.yaml")
    with pytest.raises(ValueError, match="lock differs"):
        check_environment(cfg)
    with pytest.raises(ValueError, match="deterministic=true"):
        configure_determinism(False)


@pytest.mark.parametrize("stage_name", ["grounding", "rerank"])
def test_resume_repairs_final_snapshot_publication(tmp_path, monkeypatch, stage_name):
    if stage_name == "grounding":
        from rcr.whoweave.grounding import train as stage

        settings, items, tokens = _grounding_tiny()
        settings.update(epochs=1, validation_epochs=[1])
        output = tmp_path / "fit"

        def fit():
            return stage.fit_grounder(
                items,
                settings,
                tokens,
                "cpu",
                seed=0,
                output=output,
                signature="same",
                validate=lambda model: {"aligned_subject_mean_f1": 0.5},
            )
    else:
        import test_whoweave

        from rcr.whoweave.ablation import load_reranker_evidence
        from rcr.whoweave.rerank import train as stage

        root = tmp_path / "bundle"
        root.mkdir()
        cfg = test_whoweave.config.__wrapped__(root)
        cfg["rerank"]["train"].update(epochs=1, validation_epochs=[1])
        ev = load_reranker_evidence(cfg, ("train", "val"), "cpu")
        output = tmp_path / "fit"
        output.mkdir()

        def fit():
            return _fit_stage(stage, cfg, ev, 0, output=output, signature="same")

    save = stage.save_torch

    def interrupted(value, path):
        save(value, path)
        if path.name == "last.pt":
            raise InterruptedError("after durable optimizer state, before publication")

    with monkeypatch.context() as patch:
        patch.setattr(stage, "save_torch", interrupted)
        with pytest.raises(InterruptedError):
            fit()
    assert not (output / "epoch-1.pt").exists()
    fit()
    assert (output / "epoch-1.pt").exists()
    assert (output / "selection.json").exists()
    if stage_name == "rerank":
        assert (output / "seed-0.pt").exists()


def _fit_stage(stage, cfg, ev, seed, **kwargs):
    from rcr.common.runtime import rng_state, seed_everything

    seed_everything(seed)
    pool = torch.arange(len(ev.banks["train"][0]["sample_ids"]))
    moments = stage.fit_normalization_moments(ev, ev.banks["train"], pool, cfg)
    normalization = {"moments": moments, "rng_after_probe": rng_state()}
    return stage.fit_reranker(cfg, ev, seed, normalization=normalization, **kwargs)
