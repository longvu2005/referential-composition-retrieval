"""A6 boundaries: synthetic labels, locked matrices and forbidden TEST fitting."""

import copy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rcr.common import official, protocol
from rcr.common.config import load_config, save_config
from rcr.common.data import load_rcr_data, load_rcr_inputs, split_inputs, split_samples
from rcr.common.io import sha256_file, write_json, write_jsonl
from rcr.common.torch_io import tensor_digest


def toy_data(root):
    samples, images, heads = [], [], []
    (root / "splits").mkdir(parents=True)
    for split in ("train", "val", "test"):
        sid = f"{split}-q"
        ids = [f"{split}_{i}" for i in range(3)]
        samples.append(
            {
                "sample_id": sid,
                "query_image_id": ids[0],
                "target_image_id": ids[1],
                "positive_image_ids": [ids[1]],
                "case_type": "INDIVIDUAL",
                "subjects": [{"subject_id": 1, "identity_ids": [f"PRIVATE_{split}"]}],
                "final_desc": "Identify Subject 1 as the person",
                "final_change": (
                    "then retrieve target images where Subject 1 is smiling"
                ),
                "final_instruction": "public instruction",
            }
        )
        for image in ids:
            images.append(
                {
                    "image_id": image,
                    "path": f"{split}/{image}.jpg",
                    "private": f"PRIVATE_{split}",
                }
            )
            heads.append(
                {
                    "image_id": image,
                    "identity_id": f"PRIVATE_{split}",
                    "bbox": [0, 0, 1, 1],
                }
            )
        (root / "splits" / f"{split}.txt").write_text(sid + "\n")
    write_jsonl(root / "samples.jsonl", samples)
    write_jsonl(root / "images.jsonl", images)
    write_jsonl(
        root / "gallery.jsonl", [{"image_id": row["image_id"]} for row in images]
    )
    write_jsonl(root / "head_boxes.jsonl", heads)
    write_json(root / "manifest.json", {"version": "synthetic"})
    return samples


@pytest.fixture
def locked_matrix(tmp_path, monkeypatch):
    cfg = load_config("configs/whoweave.yaml")
    cfg["runtime"].update(device="cpu", environment_lock=None)
    cfg["pipeline"].update(
        output_root=str(tmp_path / "official/runs"),
        results_root=str(tmp_path / "official/results"),
    )
    cfg["data"]["final_dir"] = str(tmp_path / "final")
    toy_data(Path(cfg["data"]["final_dir"]))
    calls = []
    paths = {}
    for seed in (0, 7, 21):
        for method in official.official_methods():
            path = tmp_path / "artifacts" / f"{seed}-{method}"
            path.parent.mkdir(exist_ok=True)
            path.write_text(f"locked {seed} {method}")
            paths[seed, method] = path

    def pipeline(cfg, *, write=False):
        key = (cfg["pipeline"]["seed"], cfg["ablation"] or "main")
        calls.append(key)
        path = paths[key]
        return {
            "seed": key[0],
            "variant": key[1],
            "artifacts": {str(path): sha256_file(path)},
        }

    monkeypatch.setattr(official, "pipeline_lock", pipeline)

    def verify_pipeline(cfg, record, checked):
        if pipeline(cfg) != record:
            raise ValueError("official artifact SHA differs")

    monkeypatch.setattr(official, "verify_locked_pipeline", verify_pipeline)
    official.lock_official_manifest(cfg)
    calls.clear()
    return cfg, paths, calls


def authorize(monkeypatch):
    monkeypatch.setenv("ALLOW_TEST", "1")
    monkeypatch.setenv("WHOWEAVE_TEST_GATE", "test")


def test_complete_matrix_is_verified_before_any_test_decoding(
    locked_matrix, monkeypatch
):
    cfg, _, calls = locked_matrix
    authorize(monkeypatch)
    original = json.loads

    def observed(text, *args, **kwargs):
        if "PRIVATE_test" in text:
            assert calls == [
                (seed, method)
                for seed in (0, 7, 21)
                for method in official.official_methods()
            ]
        return original(text, *args, **kwargs)

    monkeypatch.setattr(json, "loads", observed)
    data = load_rcr_data(cfg["data"]["final_dir"], splits=("test",), cfg=cfg)
    assert len(split_samples(data, "test")) == 1


@pytest.mark.parametrize(
    "defect",
    [
        "missing-seed",
        "wrong-sha",
        "wrong-split",
        "wrong-variant",
        "missing-method",
        "duplicate",
        "source",
        "runtime",
        "edited-labels",
    ],
)
def test_matrix_defects_stop_before_labels(locked_matrix, monkeypatch, defect):
    cfg, paths, _ = locked_matrix
    path = official.manifest_path(cfg)
    saved = json.loads(path.read_text())
    if defect == "missing-seed":
        saved["pipelines"] = [r for r in saved["pipelines"] if r["seed"] != 21]
    elif defect == "wrong-sha":
        paths[7, "without-apsi"].write_text("changed")
    elif defect == "wrong-split":
        saved["pipelines"][-1]["split"] = "val"
    elif defect == "wrong-variant":
        saved["pipelines"][-1]["method"] = "main"
    elif defect == "missing-method":
        saved["pipelines"].pop()
    elif defect == "duplicate":
        saved["pipelines"].append(saved["pipelines"][0])
    elif defect == "source":
        saved["source_digest"] = "wrong"
    elif defect == "runtime":
        cfg["grounding"]["threads"] += 1
    else:
        label_file = Path(cfg["data"]["final_dir"]) / "head_boxes.jsonl"
        label_file.write_text(
            label_file.read_text().replace("PRIVATE_test", "EDITED_test")
        )
    write_json(path, saved)
    authorize(monkeypatch)
    import rcr.common.json_views as views

    monkeypatch.setattr(
        views,
        "selected_jsonl",
        lambda *a, **k: pytest.fail("decoded before verification"),
    )
    with pytest.raises(ValueError, match="official"):
        load_rcr_data(cfg["data"]["final_dir"], splits=("test",), cfg=cfg)


def test_public_reader_never_decodes_private_values_and_train_val_skip_test(
    tmp_path, monkeypatch
):
    toy_data(tmp_path)
    original = json.loads
    mode = "public"

    def no_private(text, *args, **kwargs):
        assert "PRIVATE_test" not in text
        if mode == "public":
            assert "PRIVATE_" not in text
        return original(text, *args, **kwargs)

    monkeypatch.setattr(json, "loads", no_private)
    public = load_rcr_inputs(tmp_path)
    assert len(public.samples) == 2
    assert not hasattr(public, "gt_head_boxes_by_image")
    assert public.samples[0]["subjects"] == [{"subject_id": 1}]
    mode = "train-val"
    data = load_rcr_data(tmp_path)
    assert len(data.samples) == 2
    assert not any(i.startswith("test_") for i in data.gt_head_boxes_by_image)
    # No standalone TEST annotation/split file is needed for TRAIN/VAL.
    (tmp_path / "splits/test.txt").unlink()
    # The same route also works when TEST annotations are physically absent.
    write_jsonl(tmp_path / "samples.jsonl", data.samples)
    write_jsonl(
        tmp_path / "head_boxes.jsonl",
        [row for heads in data.gt_head_boxes_by_image.values() for row in heads],
    )
    assert split_inputs(load_rcr_inputs(tmp_path), "val") == split_inputs(public, "val")
    assert len(load_rcr_data(tmp_path).samples) == 2


def test_public_test_projection_does_not_decode_subject_gt(locked_matrix, monkeypatch):
    cfg, _, _ = locked_matrix
    authorize(monkeypatch)
    original = json.loads

    def no_test_label(text, *args, **kwargs):
        # The manifest only contains byte hashes, not label values.
        assert "PRIVATE_test" not in text
        return original(text, *args, **kwargs)

    monkeypatch.setattr(json, "loads", no_test_label)
    inputs = load_rcr_inputs(cfg["data"]["final_dir"], splits=("test",), cfg=cfg)
    assert inputs.samples[0]["subjects"] == [{"subject_id": 1}]


@pytest.mark.parametrize(
    "command",
    [
        "train-grounding",
        "train-coarse",
        "train-reranker",
        "fit-evidence",
        "build-identity-supervision",
        "lock-official",
    ],
)
@pytest.mark.parametrize(
    "test_request",
    [
        "split=test",
        "evidence.splits=[train,test]",
        "grounding.predict_splits=[val,test]",
        "rerank.evaluate.allow_test=true",
        "cache.splits=[train,val,test]",
    ],
)
def test_direct_training_cli_refuses_test_before_runtime(
    tmp_path, monkeypatch, command, test_request
):
    from rcr.common import runtime
    from tools.run import main

    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["seed"] = 0
    path = tmp_path / "cfg.yaml"
    save_config(path, cfg)
    monkeypatch.setenv("ALLOW_TEST", "1")
    monkeypatch.delenv("WHOWEAVE_TEST_GATE", raising=False)
    monkeypatch.setattr(
        runtime, "check_environment", lambda cfg: pytest.fail("runtime before guard")
    )
    with pytest.raises(PermissionError, match="refuse TEST"):
        main([command, "--config", str(path), "--set", test_request])


@pytest.mark.parametrize(
    "module,name",
    [
        ("grounding.train", "train_grounding"),
        ("grounding.train", "fit_grounder"),
        ("coarse.train", "train"),
        ("coarse.identity", "train_identity_projections"),
        ("coarse.supervision", "prepare_train_supervision"),
        ("evidence", "fit_evidence"),
        ("evidence.ownership", "fit_token_ownership"),
        ("evidence.ownership", "fit_ownership_tensors"),
        ("evidence.scene_tokens", "fit_scene_basis"),
        ("evidence.scene_tokens", "fit_scene_projection"),
        ("rerank.train", "fit_normalization_phase"),
        ("rerank.train", "fit_normalization_moments"),
        ("rerank.train", "fit_reranker"),
        ("rerank.train", "train_reranker"),
        ("fitted", "publish_phase"),
        ("fitted", "export_coarse_phases"),
        ("coarse.selection", "validate_candidate"),
        ("coarse.selection", "ensure_selection"),
    ],
)
def test_test_forbids_direct_fit_and_selection_functions(monkeypatch, module, name):
    import inspect

    authorize(monkeypatch)
    fn = getattr(importlib.import_module("rcr.whoweave." + module), name)
    args = {
        k: None
        for k, p in inspect.signature(fn).parameters.items()
        if p.default is inspect.Parameter.empty
    }
    if "cfg" in args:
        args["cfg"] = {}
    if "run" in args:
        args["run"] = SimpleNamespace(cfg={})
    with pytest.raises(PermissionError, match="fitting is forbidden"):
        fn(**args)
    with pytest.raises(PermissionError):
        protocol.selection_key(
            "coarse", {"candidate_recall_500": 1.0, "full_map": 1.0}, 3
        )


@pytest.mark.parametrize(
    "command",
    [
        "predict-grounding",
        "build-evidence",
        "evaluate-reranker",
        "retrieve-coarse",
        "evaluate-coarse",
        "run-coarse-evaluation",
        "extend-test-features",
    ],
)
def test_direct_test_clis_need_complete_manifest(tmp_path, monkeypatch, command):
    from tools.run import main

    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"].update(seed=0, output_root=str(tmp_path / "official/runs"))
    path = tmp_path / "cfg.yaml"
    save_config(path, cfg)
    authorize(monkeypatch)
    args = [command, "--config", str(path)]
    if command not in ("predict-grounding", "extend-test-features"):
        args += ["--split", "test"]
    with pytest.raises(ValueError, match="official manifest"):
        main(args)


def test_output_namespaces_are_separate_and_not_promoted(locked_matrix):
    cfg, _, _ = locked_matrix
    roots = []
    for namespace in official.OUTPUT_NAMESPACES:
        other = copy.deepcopy(cfg)
        for key in ("output_root", "results_root"):
            other["pipeline"][key] = other["pipeline"][key].replace(
                "/official/", f"/{namespace}/"
            )
        roots.append(other["pipeline"]["results_root"])
        if namespace != "official":
            with pytest.raises(ValueError, match="official output/results"):
                official.lock_official_manifest(other)
    assert len(set(roots)) == 5


def test_evaluator_changes_when_relevance_changes_but_public_inputs_do_not(tmp_path):
    from rcr.evaluation.evaluate import _identity_image_index, positive_sets

    rows = toy_data(tmp_path)
    before = load_rcr_inputs(tmp_path)
    labels = load_rcr_data(tmp_path)
    images = [f"val_{i}" for i in range(3)]
    holder = _identity_image_index(images, {i: {"PRIVATE_val"} for i in images})
    original = positive_sets(split_samples(labels, "val")[0], holder)[0]
    for row in rows:
        row["target_image_id"] = row["query_image_id"].replace("_0", "_2")
        row["positive_image_ids"] = [row["target_image_id"]]
        row["case_type"] = "GROUP"
        row["subjects"][0]["identity_ids"] = ["changed"]
    write_jsonl(tmp_path / "samples.jsonl", rows)
    heads = [
        {"image_id": f"{split}_{i}", "identity_id": "changed", "bbox": [9, 8, 7, 6]}
        for split in ("train", "val", "test")
        for i in range(3)
    ]
    write_jsonl(tmp_path / "head_boxes.jsonl", heads)
    assert load_rcr_inputs(tmp_path) == before
    holder = _identity_image_index(images, {i: {"changed"} for i in images})
    changed = positive_sets(split_samples(load_rcr_data(tmp_path), "val")[0], holder)[0]
    from rcr.evaluation.metrics import average_precision

    ranking = ["val_1", "val_2"]
    assert average_precision(ranking, original) != average_precision(ranking, changed)


def test_fixed_grounder_and_coarse_ignore_all_annotation_perturbations(saved_pipeline):
    from test_whoweave_protocol import _grounding_tiny

    from rcr.common.data import inference_data
    from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
    from rcr.whoweave.coarse.model import CoarseRetrievalModel
    from rcr.whoweave.coarse.ranking import retrieve_rankings
    from rcr.whoweave.features.encoders import PooledTextCache
    from rcr.whoweave.features.store import GalleryCache, gallery_cache_options
    from rcr.whoweave.grounding.model import ReferenceSetGrounder
    from rcr.whoweave.grounding.train import predict_member_sets

    cfg, data, path = saved_pipeline
    changed = copy.deepcopy(data)
    for sample in changed.samples:
        sample["case_type"] = "GROUP"
        sample["target_image_id"] = "edited-target"
        sample["positive_image_ids"] = ["edited-positive"]
        for subject in sample["subjects"]:
            subject["identity_ids"] = ["edited-identity"]
    for heads in changed.gt_head_boxes_by_image.values():
        for row in heads:
            row["identity_id"] = "edited-identity"
            row["bbox"] = [99, 98, 97, 96]
            for key in ("x", "y", "width", "height"):
                row[key] = 1234.0
    assert inference_data(changed) == inference_data(data)
    # Fixed checkpoint + fixed public text/detection tensors; targets never enter
    # the grounder forward pass, even if a collated item also carries TRAIN gold.
    settings, items, tokens = _grounding_tiny()
    model = ReferenceSetGrounder(settings).eval()
    first = predict_member_sets(model, items, settings, tokens, "cpu")
    altered = copy.deepcopy(items)
    for row in altered:
        row["gold"] = ~row["gold"]
    assert predict_member_sets(model, altered, settings, tokens, "cpu") == first
    cache = GalleryCache(**gallery_cache_options(cfg))
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    coarse = CoarseRetrievalModel.from_checkpoint(
        torch.load(path, weights_only=True), memberships
    )
    prompts = PooledTextCache(cfg["data"]["pooled_text_cache"])
    outputs = [
        retrieve_rankings(
            split_inputs(d, "val"),
            cache,
            coarse,
            prompts,
            "cpu",
            gallery_ids=[
                i for i in d.gallery_ids if d.images_by_id[i]["path"].startswith("val/")
            ],
            settings=cfg["coarse"]["retrieve"],
        )
        for d in (data, changed)
    ]
    for key in (
        "reference_membership",
        "shortlist_indices",
        "correspondence_components",
        "correspondence_base_scores",
        "rankings",
    ):
        assert tensor_digest(outputs[0][key]) == tensor_digest(outputs[1][key])


@pytest.mark.parametrize("variant", [None, *official.official_methods()[1:]])
def test_fixed_reranker_scoring_interface_and_ranking_ignore_labels(tmp_path, variant):
    from test_whoweave import config as synthetic_config

    from rcr.whoweave.ablation import build_reranker, load_reranker_evidence
    from rcr.whoweave.rerank.evaluate import score_shortlist
    from rcr.whoweave.rerank.evidence import scoring_run
    from rcr.whoweave.rerank.metrics import per_query_gallery_metrics
    from rcr.whoweave.rerank.train import fit_normalization_moments

    cfg = synthetic_config.__wrapped__(tmp_path)
    cfg["ablation"] = variant
    if variant in ("fixed-token-ownership", "frozen-init-ownership"):
        # This older fixture stores random public vectors only. Construct actual
        # no-learning views from synthetic public tokens before testing leakage.
        from test_whoweave_pass4 import Tower, token_fixture

        from rcr.whoweave.evidence import load_evidence_artifact, save_evidence_artifact
        from rcr.whoweave.evidence.condition_views import (
            encode_condition_vectors,
            initial_ownership_weights,
        )

        original = load_evidence_artifact(cfg["evidence"]["condition_views_path"])
        mode = "fixed" if variant == "fixed-token-ownership" else "frozen-init"
        ids, mention, content = token_fixture()
        vectors = encode_condition_vectors(
            Tower(), ids, mention, content, initial_ownership_weights(cfg), mode=mode
        )
        path = tmp_path / variant / "condition-views.pt"
        save_evidence_artifact(
            {
                "vectors": vectors.repeat(len(original["vectors"]), 1, 96),
                "ownership_mode": mode,
            },
            path,
        )
        cfg["evidence"]["condition_views_path"] = str(path)
    ev = load_reranker_evidence(cfg, ("train", "val"), "cpu")
    train, run = ev.banks["train"][0], ev.banks["val"][0]
    stats = fit_normalization_moments(
        ev, [train], torch.arange(len(train["sample_ids"])), cfg
    )
    model = build_reranker(cfg).eval()
    with torch.no_grad():
        model.residual_fusion.output_layer.weight.fill_(0.03)

    # The production scorer itself must project labels out before model.forward.
    def public_only(module, args):
        assert not hasattr(args[0], "banks")
        assert not hasattr(args[0], "samples_by_id")
        assert set(args[1]) == set(scoring_run(run))
        assert "full_positive_mask" not in args[1]
        assert "case_types" not in args[1]

    hook = model.register_forward_pre_hook(public_only)
    before = score_shortlist(ev, model, stats, run, 2)
    changed = copy.deepcopy(run)
    changed["case_types"] = ["GROUP"] * len(run["sample_ids"])
    changed["album_components"] = ["edited"] * len(run["sample_ids"])
    changed["target_image_id"] = "edited"
    changed["identity_ids"] = ["edited"]
    changed["gt_head_boxes"] = [[99, 98, 97, 96]]
    # Exactly one positive, at the opposite end of the fixed final ranking.
    order = before.argsort(dim=1, descending=True, stable=True)
    changed["full_positive_mask"] = torch.zeros_like(run["full_positive_mask"])
    changed["full_positive_mask"].scatter_(1, order[:, -1:], True)
    changed["id_positive_mask"] = torch.ones_like(run["id_positive_mask"])
    changed["num_full_positives"] = torch.ones_like(run["num_full_positives"])
    changed["tail_full_positive_mask"].zero_()
    changed["tail_id_positive_mask"].fill_(True)
    after = score_shortlist(ev, model, stats, changed, 2)
    hook.remove()
    assert tensor_digest(scoring_run(changed)) == tensor_digest(scoring_run(run))
    assert torch.equal(before, after)
    assert torch.equal(
        before.argsort(dim=1, descending=True, stable=True),
        after.argsort(dim=1, descending=True, stable=True),
    )
    assert not (
        per_query_gallery_metrics(run, before)["full_ap"]
        == per_query_gallery_metrics(changed, after)["full_ap"]
    ).all()


def test_artifact_guard_resolves_directory_descriptors(tmp_path):
    import os

    import artifact_guard

    # Deleting scratch/official/runs is not deleting repository/runs.
    local = tmp_path / "official"
    (local / "runs").mkdir(parents=True)
    fd = os.open(local, os.O_RDONLY)
    try:
        artifact_guard.audit_write("os.rmdir", ("runs", fd))
    finally:
        os.close(fd)
    repo = Path(__file__).resolve().parents[1]
    fd = os.open(repo, os.O_RDONLY)
    try:
        with pytest.raises(AssertionError, match="protected research artifact"):
            artifact_guard.audit_write("os.rmdir", ("runs", fd))
        with pytest.raises(AssertionError, match="protected research artifact"):
            artifact_guard.audit_write("os.utime", ("runs", None, (0, 0), fd))
    finally:
        os.close(fd)


def test_default_cache_build_never_opens_test_pixels_or_private_values(
    tmp_path, monkeypatch
):
    from rcr.whoweave.features import build

    toy_data(tmp_path / "final")
    cfg = load_config("configs/whoweave.yaml")
    cfg["data"]["final_dir"] = str(tmp_path / "final")
    cfg["runtime"]["device"] = "cpu"
    seen = []
    split_calls = []
    original_split_image_ids = build.split_image_ids

    def split_ids_once(data, split):
        split_calls.append(split)
        return original_split_image_ids(data, split)

    monkeypatch.setattr(build, "split_image_ids", split_ids_once)
    monkeypatch.setattr(
        build,
        "build_detection_cache",
        lambda ids, paths, *a, **k: seen.extend(zip(ids, paths, strict=True)),
    )
    monkeypatch.setattr(build, "artifact_provenance", lambda *a, **k: {})
    monkeypatch.setattr(build, "record_artifact", lambda *a, **k: None)
    original = json.loads

    def no_labels(text, *args, **kwargs):
        assert "PRIVATE_" not in text
        return original(text, *args, **kwargs)

    monkeypatch.setattr(json, "loads", no_labels)
    build.build_feature_caches(cfg, part="detections")
    assert len(seen) == 6
    assert all(not image.startswith("test_") for image, _ in seen)
    assert [image for image, _ in seen] == [
        f"{split}_{i}" for split in ("train", "val") for i in range(3)
    ]
    # Resolve each public split once, rather than scanning the full gallery for
    # every registered image (quadratic on the real 37k-image gallery).
    assert split_calls == cfg["cache"]["splits"]


def test_separate_public_test_extension_verifies_parent_and_content(
    locked_matrix, monkeypatch
):
    from rcr.common import detection
    from rcr.whoweave.features import build, test_inputs

    cfg, _, calls = locked_matrix
    authorize(monkeypatch)
    monkeypatch.setattr(
        detection, "DetectionCache", lambda *a: SimpleNamespace(image_ids=["train_0"])
    )

    def extract(view):
        assert len(calls) >= 36  # entire matrix verified before public extraction
        assert view["cache"]["splits"] == ["test"]
        assert view.locked_config is cfg
        for key in (
            "detection_cache",
            "crop_cache",
            "image_feature_cache",
            "pooled_text_cache",
        ):
            path = Path(view["data"][key]) / "index.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"public frozen synthetic vectors")

    monkeypatch.setattr(build, "build_feature_caches", extract)
    test_inputs.extend_test_features(cfg)
    view = test_inputs.test_input_config(cfg)
    test_inputs.verify_test_features(view)
    assert "-test" in view["evidence"]["scene_tokens_path"]
    assert view["evidence"]["candidate_bank_dir"].endswith("/test")
    path = Path(view["data"]["crop_cache"]) / "index.pt"
    path.write_bytes(b"edited")
    with pytest.raises(ValueError, match="extension SHA"):
        test_inputs.verify_test_features(view)


@pytest.mark.parametrize(
    "defect",
    [
        "budget",
        "fold-seed",
        "selected-epoch",
        "variant",
        "val-schedule",
        "ownership-budget",
    ],
)
def test_lock_rejects_incomplete_or_mismatched_training_records(
    tmp_path, defect, monkeypatch
):
    from test_whoweave import config as synthetic_config

    cfg = synthetic_config.__wrapped__(tmp_path)
    output = Path(cfg["rerank"]["output_dir"])
    output.mkdir()
    rows = [
        {"epoch": e, "full_map": 0.5, "macro_full_map": 0.5}
        for e in cfg["rerank"]["train"]["validation_epochs"]
    ]
    selected = output / "seed-0.pt"
    last = output / "last.pt"
    torch.save({"seed": 0, "ablation": None, "epoch": rows[0]["epoch"]}, selected)
    torch.save({"seed": 0, "epoch": cfg["rerank"]["train"]["epochs"]}, last)
    write_json(output / "selection.json", {"table": rows})
    official.verify_training_completion(cfg)
    if defect == "ownership-budget":
        from rcr.whoweave import fitted

        original = fitted.load_phase

        def incomplete(cfg, phase, **kwargs):
            record = original(cfg, phase, **kwargs)
            if phase == "ownership":
                record["values"]["diagnostics"]["updates"] -= 1
                record["values"]["loss"].pop()
            return record

        monkeypatch.setattr(fitted, "load_phase", incomplete)
    elif defect == "budget":
        torch.save({"seed": 0, "epoch": 0}, last)
    elif defect == "fold-seed":
        ground = Path(cfg["grounding"]["predictions_path"]).parent
        torch.save(
            {"seed": 7, "epoch": cfg["grounding"]["epochs"]}, ground / "fold-0/last.pt"
        )
    elif defect == "selected-epoch":
        torch.save({"seed": 0, "epoch": 99, "ablation": None}, selected)
    elif defect == "variant":
        torch.save(
            {"seed": 0, "epoch": rows[0]["epoch"], "ablation": "without-apsi"}, selected
        )
    else:
        write_json(output / "selection.json", {"table": rows[:-1]})
    with pytest.raises(ValueError, match="budget|seed/epoch|variant|incomplete VAL"):
        official.verify_training_completion(cfg)


def test_changing_only_test_annotations_cannot_change_train_or_val_inputs(
    tmp_path, monkeypatch
):
    from rcr.common.data import split_fingerprint

    rows = toy_data(tmp_path)
    before = load_rcr_data(tmp_path)
    fingerprints = [split_fingerprint(before, s) for s in ("train", "val")]
    for row in rows:
        if row["sample_id"] == "test-q":
            row["subjects"][0]["identity_ids"] = ["TEST_LABEL_EDIT"]
            row["target_image_id"] = "test_2"
            row["positive_image_ids"] = ["test_2"]
            row["case_type"] = "GROUP"
    write_jsonl(tmp_path / "samples.jsonl", rows)
    path = tmp_path / "head_boxes.jsonl"
    heads = [json.loads(line) for line in path.read_text().splitlines()]
    for head in heads:
        if head["image_id"].startswith("test_"):
            head.update(identity_id="TEST_LABEL_EDIT", bbox=[99, 98, 97, 96])
    write_jsonl(path, heads)
    original = json.loads

    def forbid_test_decoding(text, *args, **kwargs):
        assert "TEST_LABEL_EDIT" not in text
        return original(text, *args, **kwargs)

    monkeypatch.setattr(json, "loads", forbid_test_decoding)
    after = load_rcr_data(tmp_path)
    assert before == after
    assert [split_fingerprint(after, s) for s in ("train", "val")] == fingerprints


@pytest.mark.parametrize("split", ["val", "test"])
def test_normalization_refuses_nontrain_tensors_even_without_test_environment(split):
    from rcr.whoweave.rerank.train import fit_normalization_moments

    cfg = load_config("configs/whoweave.yaml")
    with pytest.raises(PermissionError, match="normalization fitting requires TRAIN"):
        fit_normalization_moments(None, [{"split": split}], None, cfg)


@pytest.mark.parametrize(
    "key,value",
    [
        ("grounding.num_folds", 2),
        ("grounding.epochs", 2),
        ("coarse.train.identity.epochs", 3),
        ("rerank.train.epochs", 2),
        ("evidence.ownership_fit.steps", 3),
        ("rerank.train.validation_epochs", [20]),
    ],
)
def test_short_smoke_budget_cannot_authorize_official_test(locked_matrix, key, value):
    cfg, _, _ = locked_matrix
    target = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = value
    with pytest.raises(ValueError, match="official schedule"):
        official.lock_official_manifest(cfg)
