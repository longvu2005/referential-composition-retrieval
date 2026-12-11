"""Main proposed flows on frozen synthetic inputs (CPU; no benchmark data)."""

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
from PIL import Image

from rcr.common.albums import album_components
from rcr.common.config import load_config
from rcr.proposed.ablation import REGISTRY, build_evidence, build_model
from rcr.proposed.evidence import patch_images, patches
from rcr.proposed.features.scene import _LetterboxProcessor
from rcr.proposed.grounding.model import GEOMETRY
from rcr.proposed.grounding.run import fit as fit_grounding
from rcr.proposed.grounding.run import predict
from rcr.proposed.rerank.evaluate import score
from rcr.proposed.rerank.train import fit, moments
from tools.run import main

PEOPLE = (2, 3, 1, 2, 3, 2, 2, 1)  # detections per gallery image
K, R_BASIS = 4, 8


def _bundle(root):
    g = torch.Generator().manual_seed(0)
    offsets = torch.tensor([0, *np.cumsum(PEOPLE).tolist()])
    n_det, n_img = int(offsets[-1]), len(PEOPLE)
    image_ids = [f"a{i % 3}_{i}" for i in range(n_img)]
    boxes = torch.rand(n_det, 2, generator=g) * 10
    torch.save(
        {
            "image_ids": image_ids,
            "offsets": offsets,
            "head_valid": torch.rand(n_det, generator=g) > 0.2,
        },
        root / "common.pt",
    )
    torch.save(
        {
            "body": torch.randn(n_det, 768, generator=g),
            "head": torch.randn(n_det, 768, generator=g),
        },
        root / "crops.pt",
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
        banks[split] = {
            "sample_ids": [r[0] for r in rows],
            "base": torch.randn(Q, K, generator=g),
            "cand": cand.int(),
            "count": count.short(),
            "components": torch.randn(Q, K, 4, generator=g).half(),
            "refs_all": refs.int(),
            "ref_subject_all": subj,
            "full": full,
            "same": full | (torch.rand(Q, K, generator=g) > 0.5),
            "total": full.sum(1).float() + 1,
            "tail_full": torch.zeros(Q, 3, dtype=torch.bool).index_fill(
                1, torch.tensor([2]), True
            ),
            "tail_same": torch.ones(Q, 3, dtype=torch.bool),
        }
        # Metadata adds no RNG draws and leaves every golden model input intact.
        split_samples = samples[-Q:]
        banks[split].update(
            cases=[row["case_type"] for row in split_samples],
            albums=album_components(split_samples).tolist(),
            gallery=torch.arange(n_img),
            query=torch.tensor(
                [
                    [i for i in range(n_img) if i not in cand[q].tolist()][-1]
                    for q in range(Q)
                ]
            ),
            tail_cand=torch.stack(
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
        banks["train"]["tail_full"],
        banks["train"]["tail_same"],
    )  # TRAIN banks keep no coarse tail
    # Synthetic TEST reuses VAL evidence solely to exercise the explicit split guard.
    banks["test"] = copy.deepcopy(banks["val"])
    for seed in (0, 21):
        torch.save(copy.deepcopy(banks), root / f"bank-{seed}.pt")
        for split, bank in banks.items():
            torch.save(bank, root / f"bank-{seed}-{split}.pt")
        (root / f"coarse-{seed}").mkdir()
        torch.save(
            {
                "identity": {
                    "body": torch.randn(32, 768, generator=g),
                    "head": torch.randn(32, 768, generator=g),
                }
            },
            root / f"coarse-{seed}" / "best.pt",
        )
    torch.save(
        {"vectors": torch.randn(len(texts), 3, 768, generator=g)}, root / "views.pt"
    )
    (root / "views.json").write_text(json.dumps(texts))
    basis = torch.linalg.qr(torch.randn(768, R_BASIS, generator=g)).Q
    torch.save(
        {
            "z": torch.randn(n_img, 256, R_BASIS, generator=g).half(),
            "slot": torch.arange(n_img),
            "basis": basis,
        },
        root / "z.pt",
    )
    lo = torch.rand(n_det, 2, generator=g) * 10
    torch.save(
        {
            "geometry": torch.cat(
                (lo, lo + 1 + torch.rand(n_det, 2, generator=g) * 4), 1
            )
        },
        root / "geometry.pt",
    )
    torch.save(
        {
            "image_ids": image_ids,
            "global_features": torch.randn(n_img, 768, generator=g),
        },
        root / "scene.pt",
    )
    (root / "final").mkdir()
    (root / "final" / "samples.jsonl").write_text(
        "\n".join(json.dumps(s) for s in samples) + "\n"
    )
    del boxes


@pytest.fixture
def config(tmp_path):
    _bundle(tmp_path)
    with open("configs/proposed.yaml", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["evidence"] = {
        "final_dir": str(tmp_path / "final"),
        "bank_dir": str(tmp_path),
        "crops": str(tmp_path / "crops.pt"),
        "views": str(tmp_path / "views.pt"),
        "views_index": str(tmp_path / "views.json"),
        "patches": str(tmp_path / "z.pt"),
        "geometry": str(tmp_path / "geometry.pt"),
        "scene": str(tmp_path / "scene.pt"),
    }
    cfg["rerank"] |= {
        "coarse_seeds": [0, 21],
        "coarse_checkpoint": str(tmp_path / "coarse-{seed}" / "best.pt"),
    }
    cfg["rerank"]["model"]["apsi"]["basis_rank"] = R_BASIS
    cfg["rerank"]["train"] |= {
        "seeds": [0],
        "epochs": 2,
        "batch_size": 4,
        "moment_queries": 6,
        "moment_batch_size": 3,
    }
    cfg["rerank"]["evaluate"]["batch_size"] = 3
    cfg["wandb"]["enabled"] = False
    cfg["runtime"]["device"] = "cpu"
    cfg["rerank"]["output_dir"] = str(tmp_path / "run")
    return cfg


def _capture(cfg):
    """Capture both coarse seeds before and after two TRAIN epochs."""
    cfg = copy.deepcopy(cfg)
    cfg["rerank"]["train"]["epochs"] = 2  # Frozen baseline has two epochs.
    ev = build_evidence(cfg, ("train", "val"), "cpu")
    pool = torch.arange(len(ev.runs["train"][0]["sample_ids"]))
    stats = moments(ev, ev.runs["train"], pool, cfg)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    fresh = torch.stack([score(ev, model, stats, run, 3) for run in ev.runs["val"]])
    model, stats, _ = fit(cfg, ev, 0)
    trained = torch.stack([score(ev, model, stats, run, 3) for run in ev.runs["val"]])
    moved = torch.stack(
        [score(ev, model, stats, r, 3, move_seed=11) for r in ev.runs["val"]]
    )
    role = torch.stack(
        [score(ev, model, stats, r, 3, variant="role") for r in ev.runs["val"]]
    )
    return {
        "fresh": fresh,
        "trained": trained,
        "moved": moved,
        "role": role,
        "pair_mean": stats["pair"][0],
        "pair_std": stats["pair"][1],
    }


def _assert_golden(cfg):
    metadata = json.loads(
        (Path(__file__).parent / "data" / "rerank_golden.json").read_text()
    )
    exact_runtime = torch.__version__.split("+")[0] == metadata["torch"]
    versions = f"running torch {torch.__version__}; recorded torch {metadata['torch']}"
    print(versions)
    golden = torch.load(
        Path(__file__).parent / "data" / "rerank_golden.pt", weights_only=True
    )[cfg["ablation"]]
    actual = _capture(cfg)
    assert actual.keys() == golden.keys()
    for key, value in actual.items():
        assert value.device.type == "cpu"
        if exact_runtime:
            assert torch.equal(value, golden[key]), (cfg["ablation"], key, versions)
        else:
            # Different PyTorch CPU kernels can round the final FP32 bits.
            assert torch.allclose(value, golden[key], rtol=1e-5, atol=1e-6), (
                cfg["ablation"],
                key,
                versions,
            )


def _train_and_evaluate(cfg, tmp_path):
    path = tmp_path / "proposed.yaml"
    path.write_text(yaml.safe_dump(cfg))
    main(["train-rerank", "--config", str(path)])
    report = main(["evaluate-rerank", "--config", str(path)])
    assert set(report["metrics"]) >= {"full_map", "macro_full_map", "same_id_ap"}
    assert all(np.isfinite(value) for value in report["metrics"].values())
    assert "bound_minus_moved_full" in report and "bound_minus_swapped_full" in report
    output = Path(cfg["rerank"]["output_dir"])
    assert json.loads((output / "val-metrics.json").read_text()) == report
    with np.load(output / "val-per-query.npz") as per_query:
        assert {"full_ap", "same_id_ap", "id_r1", "cases", "albums"} <= set(per_query)
    saved = torch.load(output / "seed-0.pt", weights_only=False)
    assert saved["ablation"] == cfg["ablation"]
    assert saved["config"]["rerank"]["model"] == cfg["rerank"]["model"]
    history = saved["history"]
    assert len(history) == cfg["rerank"]["train"]["epochs"]
    assert all(np.isfinite(row["loss"]) for row in history)
    return path


def test_grounding_fit_predict_exclusive_nonempty_sets(config):
    settings = {
        **config["grounding"],
        "epochs": 2,
        "batch_size": 2,
        "tokens": 5,
        "match_rank": 8,
        "match_dropout": 0.0,
        "dropout": 0.0,
    }
    g = torch.Generator().manual_seed(42)
    tokens = {
        "states": torch.randn(4, 5, 768, generator=g),
        "length": torch.tensor([5, 4, 3, 5]),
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
    model = fit_grounding(items, settings, tokens, "cpu")
    assert all(torch.isfinite(p).all() for p in model.parameters())
    # Prediction includes exact MAP decoding.
    rows = predict(model, items, settings, tokens, "cpu")
    assert len(rows) == len(items)
    for item, row in zip(items, rows, strict=True):
        members = row["members"]
        assert len(members) == len(item["gold"]) and all(members)
        flat = [k for subject in members for k in subject]
        assert len(flat) == len(set(flat)) and all(0 <= k < 4 for k in flat)
        assert all(
            len(p) == len(m) for p, m in zip(row["probability"], members, strict=True)
        )
        assert all(0 <= p <= 1 for subject in row["probability"] for p in subject)


def test_stage2_cli_train_evaluate_and_test_guard(config, tmp_path):
    ev = build_evidence(config, ("train", "val"), "cpu")
    pool = torch.arange(len(ev.runs["train"][0]["sample_ids"]))
    stats = moments(ev, ev.runs["train"], pool, config)
    model = build_model(config).eval()
    for run in ev.runs["val"]:
        assert torch.equal(score(ev, model, stats, run, 3), run["base"])
    path = _train_and_evaluate(config, tmp_path)
    with pytest.raises(PermissionError, match="TEST is reserved"):
        main(["evaluate-rerank", "--config", str(path), "--split", "test"])
    report = main(
        [
            "evaluate-rerank",
            "--config",
            str(path),
            "--split",
            "test",
            "--set",
            "rerank.evaluate.allow_test=true",
        ]
    )
    assert report["split"] == "test" and "metrics" in report
    assert (Path(config["rerank"]["output_dir"]) / "test-metrics.json").exists()


def test_shipped_ownership_weights():
    from rcr.common.config import load_config

    cfg = load_config("configs/proposed.yaml")
    assert cfg["evidence"]["subject_views"]["ownership_weights"] == [
        1.8791476488113403,
        -5.922329425811768,
        -2.98441743850708,
        0.035241443663835526,
        2.3731865882873535,
        -4.27268123626709,
        1.8753043413162231,
        -4.4225664138793945,
        -1.920123815536499,
    ]


@pytest.mark.parametrize("weights", [[0.0] * 8, [[0.0] * 9], [float("nan")] * 9])
def test_subject_views_reject_invalid_ownership_weights(weights):
    from rcr.proposed.evidence.views import build

    cfg = {"evidence": {"subject_views": {"ownership_weights": weights}}}
    with pytest.raises(ValueError, match="nine finite learned weights"):
        build(cfg, None, [], torch.device("cpu"))


def test_build_evidence_to_rerank(saved_pipeline, tmp_path, monkeypatch):
    """Frozen inference stubs; real partition, membership, views, MAP/PCA, labels."""
    from PIL import Image

    pytest.importorskip("transformers")
    from transformers import SiglipVisionConfig, SiglipVisionModel

    from rcr.proposed.evidence import bank, patches, views

    cfg, data, checkpoint = saved_pipeline
    data.image_root = Path(cfg["data"]["image_root"])
    ev = cfg["evidence"]
    for key, name in (
        ("bank_dir", "bank"),
        ("crops", "packed-crops.pt"),
        ("views", "views.pt"),
        ("views_index", "index.json"),
        ("patches", "z.pt"),
        ("geometry", "geometry.pt"),
    ):
        ev[key] = str(tmp_path / "evidence" / name)
    ev.update(final_dir=cfg["data"]["final_dir"], threads=1)
    ev["bank"].update(top_k=3, chunk_size=2, reference_width=2)
    ev["apsi_cache"].update(
        basis_rank=R_BASIS, sample_images=4, sample_patches=50, sample_crops=20
    )
    cfg["rerank"].update(
        coarse_seeds=[0],
        coarse_checkpoint=str(checkpoint),
        output_dir=str(tmp_path / "rerank"),
    )
    cfg["rerank"]["model"]["apsi"]["basis_rank"] = R_BASIS
    cfg["rerank"]["train"].update(seeds=[0], epochs=1, batch_size=2, moment_queries=4)
    for image in data.gallery_ids:
        path = data.image_path(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 100), (len(image), 40, 90)).save(path)
    membership = {s["sample_id"]: {"members": [[1], [0]]} for s in data.samples}
    cfg["grounding"]["output"] = str(tmp_path / "membership.pt")
    torch.save(membership, cfg["grounding"]["output"])

    def ranking(samples, cache, model, *args, gallery_ids, ownership, **kwargs):
        assert all(torch.equal(o.membership, torch.eye(2).flip(0)) for o in ownership)
        order = torch.tensor(
            [
                [i for i, g in enumerate(gallery_ids) if g != s["query_image_id"]]
                for s in samples
            ]
        )
        top = order[:, : model.recipe["top_m"]]
        return {
            "gallery_ids": gallery_ids,
            "coarse_rankings": order,
            "coarse_topm": top,
            "base_scores": -top.float(),
            "components": top[..., None].expand(-1, -1, 4).float(),
            "membership": torch.stack([o.membership for o in ownership]),
        }

    monkeypatch.setattr(bank, "retrieve_rankings", ranking)

    def tokenizer(texts, **kwargs):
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

    monkeypatch.setattr(views, "modules", lambda *a: (tokenizer, text_tower))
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
        patches,
        "modules",
        lambda *a: (
            lambda images, **kw: {
                "pixel_values": torch.zeros(len(images), 3, 256, 256)
            },
            vision,
        ),
    )
    # Exercise the raw-image fallback while leaving the coarse cache unchanged.
    scene_path = Path(cfg["data"]["scene_cache"]) / "index.pt"
    scene = torch.load(scene_path, weights_only=False)
    missing = data.gallery_ids.index(data.samples[0]["query_image_id"])
    scene["roi_available"][missing] = scene["available"][missing] = False
    torch.save(scene, scene_path)
    path = tmp_path / "build.yaml"
    path.write_text(yaml.safe_dump(cfg))
    # A fresh VAL-only command must obtain its APSI calibration from TRAIN.
    report = main(["build-evidence", "--config", str(path), "--split", "val"])
    assert set(report) == {"bank", "views", "patches"}
    torch.testing.assert_close(
        torch.load(ev["views"], weights_only=False)["ownership"],
        torch.tensor(ev["subject_views"]["ownership_weights"], dtype=torch.float32),
        rtol=0,
        atol=0,
    )
    assert not torch.load(scene_path, weights_only=False)["available"][missing]
    stored = torch.load(Path(ev["bank_dir"]) / "bank-0.pt", weights_only=False)
    assert "tail_full" not in stored["train"] and "tail_full" in stored["val"]
    assert stored["val"]["full"].any() and stored["val"]["same"].any()
    assert stored["train"]["ref_subject_all"][0].tolist() == [0, 1]
    z = torch.load(ev["patches"], weights_only=False)
    candidates = torch.cat(
        [stored[s]["cand"].flatten() for s in ("train", "val")]
    ).unique()
    assert (z["slot"] >= 0).sum() == len(candidates) and z["z"].shape[1:] == (
        256,
        R_BASIS,
    )
    # Every check is exercised against a fresh, independently rebuilt bundle.
    reference = tmp_path / "reference"
    reference.mkdir()
    for source in Path(ev["bank_dir"]).glob("*.pt"):
        shutil.copyfile(source, reference / source.name)
    for key in ("views", "views_index", "patches", "geometry"):
        shutil.copyfile(ev[key], reference / Path(ev[key]).name)
    check = main(["build-evidence", "--config", str(path), "--check", str(reference)])
    assert check["bank"]["runs"]["0/train"]["top_k"]["exact"]
    assert min(check["views"]["cosine_min"]) > 0.99999
    assert check["patches"]["z_max_abs"] == 0
    main(["build-evidence", "--config", str(path), "--split", "val", "--part", "views"])
    assert len(json.loads(Path(ev["views_index"]).read_text())) == len(
        data.splits["train"]
    ) + len(data.splits["val"])
    _train_and_evaluate(cfg, tmp_path)
    with pytest.raises(PermissionError, match="TEST is reserved"):
        main(["build-evidence", "--config", str(path), "--split", "test"])
    main(
        [
            "build-evidence",
            "--config",
            str(path),
            "--split",
            "test",
            "--part",
            "bank",
            "--set",
            "evidence.allow_test=true",
        ]
    )
    assert "test" in torch.load(Path(ev["bank_dir"]) / "bank-0.pt", weights_only=False)


def test_main_model_bit_exact_golden(config):
    _assert_golden(config)


@pytest.mark.parametrize("ablation", REGISTRY)
@pytest.mark.parametrize("seed", (0, 21))
def test_ablation_shared_initialization(config, ablation, seed):
    torch.manual_seed(seed)
    reference = dict(build_model(config).named_parameters())
    rng_after = torch.get_rng_state()
    config["ablation"] = ablation
    torch.manual_seed(seed)
    model = build_model(config)
    assert torch.equal(torch.get_rng_state(), rng_after)
    for name, parameter in model.named_parameters():
        if name not in reference:
            continue
        shared = reference[name]
        actual = parameter
        if parameter.shape != shared.shape:
            assert parameter.ndim == 2 and parameter.shape == (
                shared.shape[0],
                shared.shape[1] + 1,
            )
            actual = parameter[:, : shared.shape[1]]
        assert torch.equal(actual, shared), (ablation, seed, name)


def test_grounding_split_guards_before_any_fit(config, monkeypatch):
    from rcr.proposed.grounding import run

    def reached_context(cfg):
        raise RuntimeError("guard passed")

    monkeypatch.setattr(run, "coarse_context", reached_context)
    config["grounding"]["predict_splits"] = ["train"]
    with pytest.raises(ValueError, match="out-of-fold TRAIN"):
        run.train_grounding(config)
    config["grounding"]["predict_splits"] = ["test"]
    with pytest.raises(PermissionError, match="TEST is reserved"):
        run.train_grounding(config)
    config["evidence"]["allow_test"] = True
    with pytest.raises(RuntimeError, match="guard passed"):
        run.train_grounding(config)


def test_train_only_bank_and_label_loading(config, monkeypatch):
    from rcr.proposed.rerank.train import train

    root = Path(config["evidence"]["bank_dir"])
    # Annotation files and multi-split banks must not be opened during fitting.
    (root / "final" / "samples.jsonl").write_text("not a JSON annotation\n")
    original = torch.load
    opened = []

    def train_load(path, *args, **kwargs):
        name = Path(path).name
        opened.append(name)
        if name.startswith("bank-"):
            assert name.endswith("-train.pt"), name
        return original(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", train_load)
    config["rerank"]["train"]["epochs"] = 1
    train(config)
    assert {"bank-0-train.pt", "bank-21-train.pt"} <= set(opened)
    with pytest.raises(PermissionError, match="TEST is reserved"):
        build_evidence(config, ("test",), "cpu")
    (root / "bank-0-train.pt").unlink()
    with pytest.raises(FileNotFoundError, match="rebuild with build-evidence"):
        build_evidence(config, ("train",), "cpu")


def test_test_banks_require_coarse_val_selection(saved_pipeline):
    from rcr.proposed.evidence.bank import coarse_checkpoints

    cfg, data, path = saved_pipeline
    cfg["rerank"].update(coarse_seeds=[0], coarse_checkpoint=str(path))
    assert set(coarse_checkpoints(cfg, data, ["test"])) == {0}
    selection = path.parent / "selected.yaml"
    selected = yaml.safe_load(selection.read_text())
    for key in (
        "selected_checkpoint_sha256",
        "selected_validation_sha256",
        "selected_retrieval",
    ):
        altered = {**selected, key: None}
        selection.write_text(yaml.safe_dump(altered))
        with pytest.raises(ValueError, match="validation-selected"):
            coarse_checkpoints(cfg, data, ["test"])
    selection.unlink()
    with pytest.raises(ValueError, match="selected.yaml"):
        coarse_checkpoints(cfg, data, ["test"])


def test_provenance_allows_split_extension_and_storage_reordering(config):
    from rcr.proposed.rerank.provenance import evidence_fingerprint

    original = evidence_fingerprint(config)
    ev = config["evidence"]
    views = torch.load(ev["views"], weights_only=True)
    index = json.loads(Path(ev["views_index"]).read_text())
    n = len(views["vectors"])
    views["vectors"] = torch.cat(
        (torch.ones_like(views["vectors"][:1]), views["vectors"].flip(0))
    )
    index = {sid: n - row for sid, row in index.items()} | {"new-test-query": 0}
    torch.save(views, ev["views"])
    Path(ev["views_index"]).write_text(json.dumps(index))
    patches = torch.load(ev["patches"], weights_only=True)
    n = len(patches["z"])
    patches["z"] = torch.cat((patches["z"].flip(0), patches["z"][:1]))
    patches["slot"] = n - 1 - patches["slot"]
    torch.save(patches, ev["patches"])
    # New held-out split content never changes the training-slice fingerprint.
    root = Path(ev["bank_dir"])
    for seed in config["rerank"]["coarse_seeds"]:
        test = torch.load(root / f"bank-{seed}-test.pt", weights_only=True)
        test["base"] += 10
        torch.save(test, root / f"bank-{seed}-test.pt")
    assert evidence_fingerprint(config) == original


@pytest.mark.parametrize(
    "source", ("bank", "crops", "views", "patches", "geometry", "identity")
)
def test_provenance_rejects_same_size_content_changes(config, source):
    from rcr.proposed.rerank.evaluate import _load_model
    from rcr.proposed.rerank.train import train

    config["rerank"]["train"]["epochs"] = 1
    train(config)
    ev = config["evidence"]
    root = Path(ev["bank_dir"])
    path = {
        "bank": root / "bank-0-train.pt",
        "crops": Path(ev["crops"]),
        "views": Path(ev["views"]),
        "patches": Path(ev["patches"]),
        "geometry": Path(ev["geometry"]),
        "identity": root / "coarse-0" / "best.pt",
    }[source]
    data = torch.load(path, weights_only=True)
    key = {
        "bank": "base",
        "crops": "body",
        "views": "vectors",
        "patches": "z",
        "geometry": "geometry",
    }.get(source)
    tensor = data["identity"]["body"] if source == "identity" else data[key]
    if source == "views":
        row = tensor[0]  # first TRAIN query's view
    else:
        row = tensor
    row.reshape(-1)[0] += 1
    old_size = path.stat().st_size
    torch.save(data, path)
    assert path.stat().st_size == old_size
    with pytest.raises(ValueError, match="evidence content changed"):
        _load_model(
            Path(config["rerank"]["output_dir"]) / "seed-0.pt",
            config,
            SimpleNamespace(device="cpu"),
        )


def test_paired_reference_aligns_ids_and_rejects_incompatible_queries(tmp_path):
    from rcr.proposed.rerank.evaluate import aligned_reference

    ids = np.array(["q1", "q2", "q3"])
    cases = np.array(["DUAL", "GROUP", "INDIVIDUAL"])
    albums = np.array(["a", "b", "b"])
    metrics = np.array([0.2, 0.7, 0.5])
    order = [2, 0, 1]
    data = dict(
        split="val",
        sample_ids=ids[order],
        cases=cases[order],
        albums=albums[order],
        full_ap=metrics[order],
        same_id_ap=metrics[order],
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
        ("cases", cases),
        ("albums", np.array(["x", "x", "x"])),
    ):
        np.savez(path, **(data | {key: value}))
        with pytest.raises(ValueError, match="reference"):
            aligned_reference(path, "val", ids, cases, albums)
    np.savez(path, full_ap=metrics)
    with pytest.raises(ValueError, match="identity metadata"):
        aligned_reference(path, "val", ids, cases, albums)


def test_checkpoint_without_content_provenance_is_refused(config, tmp_path):
    from rcr.proposed.rerank.evaluate import _load_model
    from rcr.proposed.rerank.train import CHECKPOINT_FORMAT

    path = tmp_path / "old-checkpoint.pt"
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "ablation": None,
            "config": config,
            "evidence": {"common": {"bytes": 123}},
        },
        path,
    )
    with pytest.raises(ValueError, match="lacks split content provenance"):
        _load_model(path, config, SimpleNamespace(device="cpu"))


@pytest.mark.parametrize(
    "defect", ("gallery", "duplicate", "full_subset", "tail", "total", "sample_ids")
)
def test_complete_gallery_metric_guards(config, defect):
    from rcr.proposed.rerank.metrics import query_metrics

    run = build_evidence(config, ("val",), "cpu").runs["val"][0]
    assert set(query_metrics(run, run["base"])) == {
        "full_ap",
        "same_id_ap",
        "full_r1",
        "id_r1",
    }
    if defect == "gallery":
        run["gallery"][-1] = run["gallery"][0]
    elif defect == "duplicate":
        run["tail_cand"][0, 0] = run["cand"][0, 0]
    elif defect == "full_subset":
        run["tail_same"].zero_()
    elif defect == "tail":
        del run["tail_full"]
    elif defect == "total":
        run["total"] += 1
    else:
        run["sample_ids"][1] = run["sample_ids"][0]
    with pytest.raises(ValueError):
        query_metrics(run, run["base"])


def test_metrics_match_canonical_ap(config):
    from rcr.evaluation.metrics import average_precision
    from rcr.proposed.rerank.metrics import query_metrics

    run = build_evidence(config, ("val",), "cpu").runs["val"][0]
    metrics = query_metrics(run, run["base"])
    order = run["base"].argsort(dim=1, descending=True, stable=True)
    full = torch.cat((run["full"].gather(1, order), run["tail_full"]), 1)
    same = torch.cat((run["same"].gather(1, order), run["tail_same"]), 1)
    for i, (positives, keep) in enumerate(zip(full, same, strict=True)):
        ranking = list(range(len(positives)))
        targets = positives.nonzero().flatten().tolist()
        assert metrics["full_ap"][i] == average_precision(ranking, targets)
        assert metrics["same_id_ap"][i] == average_precision(
            [r for r in ranking if keep[r]], targets
        )


def test_train_evaluation_refuses_missing_complete_gallery_tail(config):
    from rcr.proposed.rerank.evaluate import evaluate

    with pytest.raises(ValueError, match="TRAIN banks omit the coarse tail"):
        evaluate(config, "train")


def test_album_components_and_determinism_are_shared(config):
    from rcr.common import albums
    from rcr.proposed.coarse import selector, train
    from rcr.proposed.coarse.ranking import retrieval_settings
    from rcr.proposed.evidence import bank
    from rcr.proposed.grounding import run
    from rcr.proposed.rerank.train import _device

    assert (
        bank.album_components
        is run.album_components
        is train.album_components
        is selector.album_components
        is albums.album_components
    )
    rows = [
        dict(query_image_id="a_1", target_image_id="b_2", positive_image_ids=["c_3"]),
        dict(query_image_id="d_4", target_image_id="c_3", positive_image_ids=["d_5"]),
    ]
    components = albums.album_components(rows, ["a_1", "b_2", "d_4", "e_1"])
    assert len(set(components[:3])) == 1 and components[-1] == "e"
    torch.use_deterministic_algorithms(False)
    assert _device(config) == "cpu"
    assert torch.are_deterministic_algorithms_enabled()
    with pytest.raises(ValueError, match="unknown retrieval"):
        retrieval_settings({"coarse_batch_size": 64})


@pytest.mark.parametrize("ablation", REGISTRY)
def test_ablation_train_evaluate_and_golden(config, tmp_path, ablation):
    config["ablation"] = ablation
    config["rerank"]["train"]["epochs"] = 1
    _train_and_evaluate(config, tmp_path)
    _assert_golden(config)


@pytest.fixture
def patch_config(tmp_path):
    cfg = load_config("configs/proposed.yaml")
    ev = cfg["evidence"]
    ev.update(
        bank_dir=str(tmp_path / "banks"),
        final_dir=str(tmp_path / "final"),
        patches=str(tmp_path / "z.pt"),
        threads=2,
    )
    # Neither export nor listing should consult the configured GPU or model.
    cfg["runtime"]["device"] = "cuda"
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
    Path(ev["final_dir"]).mkdir()
    (Path(ev["final_dir"]) / "images.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    folder = Path(ev["bank_dir"])
    folder.mkdir()
    torch.save(
        {"image_ids": ids, "image_sizes": torch.tensor(dimensions)},
        folder / "common.pt",
    )
    for seed, val in ((0, [2, 3]), (21, [3, 4])):
        torch.save(
            {
                "train": {"cand": torch.tensor([[0, 1], [1, 2]])},
                "val": {"cand": torch.tensor([val])},
                "test": {"cand": torch.tensor([[5]])},
            },
            folder / f"bank-{seed}.pt",
        )
    return cfg


def cli_config(cfg, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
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
    p = cfg["evidence"]["apsi_cache"]
    p.update(image_size=size, jpeg_quality=quality)
    out = tmp_path / "export"
    args = cli_config(cfg, tmp_path)
    report = main(["export-patch-images", *args, "--split", "all", "--out", str(out)])
    common, _, indices = patch_images.candidate_inventory(cfg, [], retain_built=True)
    assert report["exported_ids"] == sorted(common["image_ids"][:5])
    assert (out / "missing.txt").read_text().splitlines() == report["exported_ids"]
    data = SimpleNamespace(
        image_path=lambda image_id: Path(cfg["data"]["image_root"]) / f"{image_id}.png"
    )
    originals = [
        patch_images.read_candidate(cfg, data, common, i) for i in sorted(indices)
    ]
    expected = patches.candidate_processor(pixel_processor, size, quality)(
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
    p["image_dir"] = str(out)
    prepared = [
        patch_images.read_candidate(cfg, None, common, i) for i in sorted(indices)
    ]
    actual = patches.candidate_processor(pixel_processor, size, quality, prepared=True)(
        prepared, "pt"
    )
    assert torch.equal(actual["pixel_values"], expected["pixel_values"])


def test_export_missing_only_and_split_selection(patch_config, tmp_path, monkeypatch):
    cfg = patch_config
    present, out = tmp_path / "present", tmp_path / "export"
    present.mkdir()
    (present / "b-val.jpg").touch()  # Filename inventory suffices for --missing-in.
    original_write = patch_images.jpeg_bytes

    def checked_write(image, quality):
        assert (out / "missing.txt").read_text().splitlines() == [
            "c-seed21",
            "m-square",
        ]
        assert quality == cfg["evidence"]["apsi_cache"]["jpeg_quality"]
        return original_write(image, quality)

    monkeypatch.setattr(patch_images, "jpeg_bytes", checked_write)
    report = main(
        [
            "export-patch-images",
            *cli_config(cfg, tmp_path),
            "--split",
            "val",
            "--missing-in",
            str(present),
            "--out",
            str(out),
        ]
    )
    assert report["exported_ids"] == ["c-seed21", "m-square"]
    assert sorted(p.stem for p in out.glob("*.jpg")) == report["exported_ids"]


def test_list_missing_uses_patch_rebuild_union_without_data_or_encoders(
    patch_config, tmp_path, capsys, monkeypatch
):
    cfg = patch_config
    cfg["evidence"]["final_dir"] = "absent-final-data"
    cfg["data"]["image_root"] = "absent-originals"
    present = tmp_path / "present"
    present.mkdir()
    (present / "m-square.jpg").touch()
    monkeypatch.setattr(patches, "modules", lambda *a: pytest.fail("loaded encoder"))
    report = main(
        [
            "build-evidence",
            *cli_config(cfg, tmp_path),
            "--split",
            "val",
            "--part",
            "patches",
            "--list-missing",
            str(present),
        ]
    )
    # Includes retained TRAIN candidates and both seeds, excludes locked TEST.
    assert report["missing_ids"] == ["a-tall", "b-val", "c-seed21", "z-wide"]
    assert capsys.readouterr().out.splitlines() == report["missing_ids"]
    assert (present / "missing.txt").read_text().splitlines() == report["missing_ids"]
    assert not Path(cfg["evidence"]["patches"]).exists()


def test_missing_image_dir_fails_before_encoder_load(
    patch_config, tmp_path, monkeypatch
):
    cfg = patch_config
    cfg["evidence"]["apsi_cache"]["image_dir"] = str(tmp_path / "empty")
    common, _, _ = patch_images.candidate_inventory(cfg, ["val"])
    data = SimpleNamespace(gallery_ids=common["image_ids"])
    monkeypatch.setattr(patches, "modules", lambda *a: pytest.fail("loaded encoder"))
    with pytest.raises(FileNotFoundError, match="missing 5 image ids") as error:
        patches.build(cfg, data, ["val"], "cpu")
    for image_id in common["image_ids"][:5]:
        assert image_id in str(error.value)


def test_build_patches_reads_prepared_pixels(patch_config, tmp_path, monkeypatch):
    cfg = patch_config
    out = tmp_path / "export"
    patch_images.export(cfg, split="all", out=out)
    cfg["evidence"]["apsi_cache"]["image_dir"] = str(out)
    common, _, chosen = patch_images.candidate_inventory(cfg, [], retain_built=True)
    ids = common["image_ids"]
    ordered = sorted(chosen, key=lambda i: ids[i])
    pictures = [patch_images.read_candidate(cfg, None, common, i) for i in ordered]
    expected = pixel_processor(pictures, do_resize=False, return_tensors="pt")

    class Encoded(Exception):
        pass

    def encode(*, pixel_values):
        assert torch.equal(pixel_values, expected["pixel_values"])
        raise Encoded

    model = SimpleNamespace(vision_model=SimpleNamespace(head=None))
    monkeypatch.setattr(
        patches,
        "modules",
        lambda *a: (pixel_processor, SimpleNamespaceModel(model, encode)),
    )
    # Sorting may use metadata paths, but these paths do not exist on this host.
    data = SimpleNamespace(gallery_ids=ids, image_path=lambda image_id: Path(image_id))
    with pytest.raises(Encoded):
        patches.build(cfg, data, ["val"], "cpu")


class SimpleNamespaceModel:
    def __init__(self, model, encode):
        self.vision_model = model.vision_model
        self.encode = encode

    def __call__(self, **kwargs):
        return self.encode(**kwargs)


def test_prepared_images_require_exact_size(patch_config, tmp_path):
    cfg = patch_config
    cfg["evidence"]["apsi_cache"]["image_dir"] = str(tmp_path)
    Image.new("RGB", (256, 255)).save(tmp_path / "z-wide.jpg")
    common, _, _ = patch_images.candidate_inventory(cfg, ["train"])
    with pytest.raises(ValueError, match=r"z-wide.*expected \(256, 256\)"):
        patch_images.read_candidate(cfg, None, common, 0)
    with pytest.raises(ValueError, match="must already be 256x256"):
        patches.candidate_processor(pixel_processor, 256, 95, prepared=True)(
            [Image.new("RGB", (255, 256))], "pt"
        )


def test_test_permission_and_missing_bank_split(patch_config, tmp_path):
    cfg = patch_config
    args = cli_config(cfg, tmp_path)
    with pytest.raises(PermissionError, match="TEST is reserved"):
        main(["export-patch-images", *args, "--split", "test", "--out", str(tmp_path)])
    with pytest.raises(PermissionError, match="TEST is reserved"):
        main(
            [
                "build-evidence",
                *args,
                "--split",
                "test",
                "--part",
                "patches",
                "--list-missing",
                str(tmp_path),
            ]
        )
    cfg["evidence"]["allow_test"] = True
    report = patch_images.export(cfg, split="test", out=tmp_path / "test")
    assert report["exported_ids"] == ["d-test"]
    common, _, indices = patch_images.candidate_inventory(
        cfg, ["val"], retain_built=True
    )
    assert "d-test" in [common["image_ids"][i] for i in indices]
    path = Path(cfg["evidence"]["bank_dir"]) / "bank-21.pt"
    bank = torch.load(path, weights_only=False)
    del bank["val"]
    torch.save(bank, path)
    with pytest.raises(ValueError, match="build the requested bank splits"):
        patch_images.export(cfg, split="val", out=tmp_path / "incomplete")


def test_invalid_list_mode_and_lossless_export(patch_config, tmp_path):
    args = cli_config(patch_config, tmp_path)
    with pytest.raises(ValueError, match="requires --part patches without --check"):
        main(["build-evidence", *args, "--list-missing", str(tmp_path)])
    with pytest.raises(ValueError, match="requires --part patches without --check"):
        main(
            [
                "build-evidence",
                *args,
                "--part",
                "patches",
                "--check",
                str(tmp_path),
                "--list-missing",
                str(tmp_path),
            ]
        )
    patch_config["evidence"]["apsi_cache"]["jpeg_quality"] = None
    with pytest.raises(ValueError, match="requires a non-null APSI jpeg_quality"):
        patch_images.export(patch_config, split="all", out=tmp_path / "lossless")
    assert (tmp_path / "lossless" / "missing.txt").exists()


def test_lossless_in_memory_path_unchanged():
    image = Image.fromarray(
        np.random.default_rng(18).integers(0, 256, (99, 77, 3), np.uint8)
    )
    expected = _LetterboxProcessor(pixel_processor, [256, 256])([image], "pt")
    actual = patches.candidate_processor(pixel_processor, 256, None)([image], "pt")
    assert torch.equal(actual["pixel_values"], expected["pixel_values"])
