"""Independent FAFA caches, frozen SigLIP features and shared ROI geometry."""

import copy
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from rcr.common import detection
from rcr.common.config import load_config
from rcr.common.detection import DetectionCache, build_detection_cache
from rcr.common.geometry import boxes_to_scene
from rcr.proposed.cache import build, fafa, person_encoder, scene
from rcr.proposed.cache.store import GalleryCache
from tests.helpers import _sample


@pytest.fixture
def encoder_config(tmp_path):
    cfg = load_config("configs/person_encoder.yaml")
    settings = cfg["checkpoint"]
    settings["path"] = str(tmp_path / "weights" / "encoder.pt")
    settings["cache_root"] = str(tmp_path / "runtime")
    settings["runtime_assets_marker"] = str(tmp_path / "ready.json")
    return cfg


def test_prepare_reuses_local_weights_without_downloading(
    encoder_config, tmp_path, monkeypatch
):
    cfg = encoder_config
    local = tmp_path / "mounted.pt"
    local.write_bytes(b"prepared weights")
    cfg["checkpoint"]["local_path"] = str(local)
    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace())
    monkeypatch.setattr(person_encoder, "official_source", lambda *a, **k: tmp_path)
    monkeypatch.setattr(person_encoder, "assets_ready", lambda _: True)
    prepared = []
    monkeypatch.setattr(
        person_encoder,
        "prepare_runtime_assets",
        lambda cfg, *, force: prepared.append(force),
    )

    person_encoder.prepare_fafa_model(cfg)
    checkpoint = Path(cfg["checkpoint"]["path"])
    assert checkpoint.is_symlink() and checkpoint.resolve() == local
    assert checkpoint.read_bytes() == b"prepared weights"
    assert not checkpoint.with_suffix(".pt.part").exists()
    person_encoder.prepare_fafa_model(cfg)
    assert prepared == [False, False]

    other = tmp_path / "other.pt"
    other.write_bytes(b"different weights")
    cfg["checkpoint"]["local_path"] = str(other)
    with pytest.raises(ValueError, match="differs from checkpoint.local_path"):
        person_encoder.prepare_fafa_model(cfg)
    assert checkpoint.resolve() == local


def test_load_restores_weights_and_query_policy_without_network(
    encoder_config, tmp_path, monkeypatch
):
    cfg = encoder_config
    checkpoint = Path(cfg["checkpoint"]["path"])
    checkpoint.parent.mkdir()
    torch.save({"model": {"weight": torch.full((2, 2), 3.0)}}, checkpoint)
    model = nn.Linear(2, 2, bias=False)
    processor = SimpleNamespace(max_words=50)
    monkeypatch.setattr(person_encoder, "official_source", lambda _: tmp_path)
    monkeypatch.setattr(person_encoder, "assets_ready", lambda _: True)
    monkeypatch.setattr(person_encoder, "runtime_cache", lambda *a, **k: tmp_path)

    def load_model(**kwargs):
        with socket.socket() as connection:
            with pytest.raises(RuntimeError, match="Network blocked"):
                connection.connect(("127.0.0.1", 9))
        return model, {}, {"eval": processor}

    monkeypatch.setattr(
        person_encoder,
        "official_api",
        lambda _: (lambda size, *, need_size: (size, need_size), load_model),
    )
    connect = socket.socket.connect
    loaded, processors, preprocess, details = person_encoder.load_fafa(
        cfg, torch.device("cpu")
    )

    torch.testing.assert_close(loaded.weight, torch.full((2, 2), 3.0))
    assert not loaded.training
    assert loaded.max_txt_len == processors["eval"].max_words == 128
    assert details["text_policy"] == {"max_txt_len": 128, "max_words": 128}
    assert details["missing_keys"] == details["unexpected_keys"] == []
    assert preprocess == (224, (384, 192))
    assert socket.socket.connect is connect

    monkeypatch.setattr(person_encoder, "assets_ready", lambda _: False)
    with pytest.raises(RuntimeError, match="runtime assets missing/stale"):
        person_encoder.load_fafa(cfg, torch.device("cpu"))


@pytest.fixture
def inputs(tmp_path):
    cfg = load_config("configs/proposed.yaml")
    cfg["runtime"]["device"] = "cpu"
    for key in (
        "detection_cache",
        "scene_cache",
        "fafa_image_cache",
        "fafa_query_cache",
    ):
        cfg["data"][key] = str(tmp_path / key)
    paths = {}
    for name in ("a", "b"):
        paths[name] = tmp_path / f"{name}.png"
        Image.new("RGB", (100, 50), color="white").save(paths[name])
    data = SimpleNamespace(
        gallery_ids=["a", "b"],
        image_path=paths.__getitem__,
        samples=[_sample("q", "a", "b")],
    )
    return cfg, data


def detect_inputs(cfg, data, monkeypatch):
    boxes = torch.tensor([[7.25, 3.5, 58.75, 47.5], [15.0, 9.0, 80.0, 45.0]])
    values = iter([boxes, torch.empty(0, 4)])

    def detect(*args):
        body = next(values)
        head = torch.zeros_like(body)
        head[:1] = body[:1]
        valid = torch.arange(len(body)) == 0
        return body, head, valid

    monkeypatch.setattr(detection.bpjdet, "detect_persons", detect)
    build_detection_cache(
        data.gallery_ids,
        [data.image_path(i) for i in data.gallery_ids],
        cfg["data"]["detection_cache"],
        cfg["detector"],
        model=nn.Identity(),
    )
    return DetectionCache(cfg["data"]["detection_cache"])


class FakeFAFA(nn.Module):
    def __init__(self):
        super().__init__()
        self.Qformer = SimpleNamespace(config=SimpleNamespace(hidden_size=3))
        self.vision_proj = nn.Linear(3, 2)
        self.query_tokens = torch.zeros(1, 2, 3)
        self.tokenizer = lambda *a, **k: {"input_ids": [1, 2, 3]}

    def extract_features(self, batch, mode):
        count = len(batch["image"])
        if mode == "image":
            return SimpleNamespace(
                image_embeds=torch.ones(count, 2, 3),
                image_embeds_proj=torch.ones(count, 2, 2),
            )
        return SimpleNamespace(multimodal_embeds=torch.ones(count, 2))


def test_frozen_detector_and_scene_start_from_independent_seeds(inputs, monkeypatch):
    cfg, data = inputs
    monkeypatch.setattr(build, "load_rcr_inputs", lambda *args: data)
    draws = []

    def record(*args, **kwargs):
        assert torch.are_deterministic_algorithms_enabled()
        draws.append(torch.rand(4))

    monkeypatch.setattr(build, "load_rcr_data", lambda *args: data)
    monkeypatch.setattr(build, "split_samples", lambda *args: [])
    monkeypatch.setattr(build, "verified_text_negatives", lambda *args: {})
    monkeypatch.setattr(build, "prepare_text_cache", lambda *args: None)
    # Exercise the normal all-stage path up to the independent FAFA worker.
    source = detect_inputs(cfg, data, monkeypatch)
    monkeypatch.setattr(build, "build_detection_cache", record)
    monkeypatch.setattr(build, "_prepare_scene", record)
    monkeypatch.setattr(build, "existing_cache", lambda *a, **kw: source)
    monkeypatch.setattr(build, "query_cache_ready", lambda *a: True)
    build.prepare_cache(cfg)
    cfg["train"]["seed"] += 1
    torch.manual_seed(91)
    build.prepare_cache(cfg, stage="scene")
    assert len(draws) == 3
    assert torch.equal(draws[0], draws[1]) and torch.equal(draws[1], draws[2])


def test_detector_binds_observed_heads_to_cache_identity(inputs, monkeypatch):
    cfg, data = inputs
    cache = detect_inputs(cfg, data, monkeypatch)
    index = torch.load(cache.root / "index.pt", weights_only=True)
    assert index["source"]["weights_sha256"] == detection.bpjdet.SHA256
    assert cache.load_geometry(0)["head_valid"].tolist() == [True, False]
    index["head_boxes_pixel"][0, 0] += 1
    torch.save(index, cache.root / "index.pt")
    with pytest.raises(ValueError, match="cache_id"):
        DetectionCache(cache.root)


def test_legacy_bpjdet_pairs_are_only_reusable_with_historical_features(
    inputs, monkeypatch
):
    cfg, data = inputs
    cache = detect_inputs(cfg, data, monkeypatch)
    index_path = cache.root / "index.pt"
    index = torch.load(index_path, weights_only=True)
    assert index["layout"] == detection.HEAD_LAYOUT
    index["layout"] = detection.LEGACY_HEAD_LAYOUT
    index["cache_id"] = detection._cache_id(index)
    assert index["cache_id"] != cache.cache_id
    torch.save(index, index_path)
    archived = DetectionCache(cache.root)
    archived.check_config(cfg["detector"])
    assert archived.load_geometry(0)["head_valid"].tolist() == [True, False]

    with pytest.raises(ValueError, match="previous body–head association"):
        build_detection_cache(data.gallery_ids, [], cache.root, cfg["detector"])
    monkeypatch.setattr(build, "load_rcr_inputs", lambda *a: data)
    with pytest.raises(ValueError, match="previous body–head association"):
        build.prepare_cache(cfg, stage="fafa")


def test_fafa_and_queries_are_independent_of_scene_but_bind_exact_detections(
    inputs, monkeypatch, tmp_path
):
    cfg, data = inputs
    source = detect_inputs(cfg, data, monkeypatch)
    native = load_config("configs/person_encoder.yaml")
    checkpoint = tmp_path / "fake-fafa.pt"
    checkpoint.write_bytes(b"weights")
    native["checkpoint"]["path"] = str(checkpoint)
    monkeypatch.setattr(fafa, "load_fafa_config", lambda _: native)
    monkeypatch.setattr(build, "load_fafa_config", lambda _: native)
    monkeypatch.setattr(fafa, "load_rcr_inputs", lambda *a: data)

    def load(*args):
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.initial_seed() == 0
        return (
            FakeFAFA(),
            {"eval": lambda text: text},
            lambda image: torch.zeros(3, 4, 4),
            {},
        )

    monkeypatch.setattr(fafa, "load_fafa", load)
    torch.use_deterministic_algorithms(False)
    torch.manual_seed(91)
    # An interrupted build cannot mix shards extracted with different batch shapes.
    with monkeypatch.context() as interrupted:

        def stop(*args):
            raise InterruptedError

        interrupted.setattr(fafa, "_write", stop)
        with pytest.raises(InterruptedError):
            fafa.finish_fafa_cache(cfg, stage="fafa-image")
    changed = copy.deepcopy(cfg)
    changed["person_encoder"]["batch_size"] += 1
    with pytest.raises(ValueError, match="unfinished FAFA cache settings differ"):
        fafa.finish_fafa_cache(changed, stage="fafa-image")
    # Real cache orchestration runs with no scene files present.
    fafa.finish_fafa_cache(cfg)
    image_root = Path(cfg["data"]["fafa_image_cache"])
    query_root = Path(cfg["data"]["fafa_query_cache"])
    before = [
        p.read_bytes() for p in (image_root / "index.pt", query_root / "index.pt")
    ]
    image_index = torch.load(image_root / "index.pt", weights_only=True)
    assert (
        not {"scene_dim", "global_dim", "patch_hw", "image_encoder", "source_cache_id"}
        & image_index.keys()
    )
    assert image_index["detection_cache_id"] == source.cache_id
    monkeypatch.setattr(
        fafa, "load_fafa", lambda *a: pytest.fail("must reuse independent FAFA caches")
    )
    changed = copy.deepcopy(cfg)
    changed["image_encoder"] = {"model": "another-scene-encoder"}
    fafa.finish_fafa_cache(changed)
    assert before == [
        p.read_bytes() for p in (image_root / "index.pt", query_root / "index.pt")
    ]

    class Encoder(nn.Module):
        def forward(self, pixels):
            return (
                torch.ones(len(pixels), 256, 768),
                torch.full((len(pixels), 768), 11.0),
                (16, 16),
            )

    scene_root = Path(cfg["data"]["scene_cache"])
    scene.build_cache(
        data.gallery_ids,
        [data.image_path(i) for i in data.gallery_ids],
        scene_root,
        Encoder(),
        lambda images, **kw: {"pixel_values": torch.zeros(len(images), 3, 256, 256)},
        "cpu",
        encoder_metadata={"image_encoder": cfg["image_encoder"]},
        detections=source,
    )
    gallery = GalleryCache(
        image_root,
        detection_root=source.root,
        scene_root=scene_root,
        query_root=query_root,
        lru_mib=1,
    )
    people, mask = gallery.load_persons(torch.tensor([0, 1]))
    assert people.shape == (2, 2, 7)
    assert people[0, :, -1].tolist() == [1, 0]
    assert not people[0, 1, 3:6].count_nonzero()
    assert mask.tolist() == [[True, True], [False, False]]
    evidence = gallery.load_evidence(torch.tensor([0, 1]))
    assert evidence.roi.shape == (2, 2, 6, 768)
    assert evidence.scene.shape == (2, 64, 768)
    assert evidence.roi_mask[0].all() and not evidence.roi_mask[1].any()
    torch.testing.assert_close(
        evidence.boxes[0],
        boxes_to_scene(source.load_geometry(0)["boxes_pixel"], (100, 50), (256, 256)),
    )
    torch.testing.assert_close(
        gallery.load_global_features(torch.tensor([1, 0])), torch.full((2, 768), 11.0)
    )
    assert gallery.native_queries(data.samples, 2).shape == (1, 1, 2, 2)
    assert gallery.native_targets(torch.tensor([0, 1]), 2).shape == (2, 2, 2, 2)
    packed = gallery.load_evidence(
        torch.tensor([0, 1]), slots=torch.tensor([[1, -1, 0], [-1, -1, -1]])
    )
    torch.testing.assert_close(packed.roi[0, [0, 2]], evidence.roi[0, [1, 0]])
    assert not packed.roi[0, 1].count_nonzero() and not packed.roi[1].count_nonzero()

    bad = tmp_path / "changed-detections"
    values = iter([source.load_geometry(0)["boxes_pixel"].flip(0), torch.empty(0, 4)])

    def detect(*args):
        body = next(values)
        head = torch.zeros_like(body)
        head[:1] = body[:1]
        valid = torch.arange(len(body)) == 0
        return body, head, valid

    monkeypatch.setattr(detection.bpjdet, "detect_persons", detect)
    build_detection_cache(
        data.gallery_ids,
        [data.image_path(i) for i in data.gallery_ids],
        bad,
        cfg["detector"],
        model=nn.Identity(),
    )
    with pytest.raises(ValueError, match="shared detection slots"):
        GalleryCache(image_root, detection_root=bad, scene_root=scene_root)


def test_roialign_reads_original_non_square_patch_grid():
    from torchvision.ops import roi_align

    y, x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    patches = torch.stack((x.square(), y.square()), -1).flatten(0, 1)
    geometry = {
        "image_size": (100, 100),
        "boxes_pixel": torch.tensor(
            [[22.0, 30.0, 56.0, 60.0], [105.0, 110.0, 130.0, 150.0]]
        ),
        "head_boxes_pixel": torch.tensor(
            [[22.0, 30.0, 26.0, 34.0], [0.0, 0.0, 0.0, 0.0]]
        ),
        "head_valid": torch.tensor([True, False]),
    }
    result = scene.scene_regions(patches, geometry)
    expected = (
        roi_align(
            patches.T.reshape(1, 2, 16, 16),
            [geometry["boxes_pixel"][:1] * (16 / 100)],
            output_size=(2, 3),
            sampling_ratio=2,
            aligned=True,
        )
        .flatten(2)
        .transpose(1, 2)[0]
    )
    torch.testing.assert_close(result["roi"][0], expected)
    assert result["roi_mask"][0].all() and not result["roi_mask"][1].any()
    assert not result["boxes"][1].count_nonzero()
    assert result["scene"].shape == (64, 2)
    assert result["head_valid"].tolist() == [True, False]


@pytest.mark.parametrize("image_size", [(100, 51), (51, 100), (1, 1000), (1000, 1)])
def test_letterbox_masks_padding_and_clips_out_of_frame_boxes(image_size):
    width, height = image_size
    geometry = {
        "image_size": image_size,
        "boxes_pixel": torch.tensor(
            [[-3, -5, width + 4, height + 100]], dtype=torch.float32
        ),
        "head_boxes_pixel": torch.zeros(1, 4),
        "head_valid": torch.zeros(1, dtype=torch.bool),
    }
    # A constant feature must stay constant after valid-area normalization.
    raw = torch.full((256, 3), 7.0)
    result = scene.scene_regions(raw, geometry)
    mask = result["scene_mask"]
    assert 0 < int(mask.sum()) < 64
    torch.testing.assert_close(
        result["scene"][mask], torch.full_like(result["scene"][mask], 7.0)
    )
    assert not result["scene"][~mask].count_nonzero()
    torch.testing.assert_close(result["roi"][0], torch.full((6, 3), 7.0))
    low, high = result["boxes"][0, :2], result["boxes"][0, 2:]
    assert (high > low).all()
    assert (low > 0).sum() == (high < 1).sum() == 1


def test_frozen_siglip_text_chunks_keep_all_content_offsets():
    from rcr.proposed.nn.encoders import TextEncoder, _encode_text_rows

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(3.0))

        def forward(self, input_ids):
            assert not self.training
            return SimpleNamespace(last_hidden_state=input_ids[..., None] * self.scale)

    def tokenizer(texts, **kwargs):
        ids = [[i + 2 for i in range(len(text))] for text in texts]
        return {
            "input_ids": ids,
            "offset_mapping": [
                [(i, i + 1) for i in range(len(text))] for text in texts
            ],
        }

    encoder = TextEncoder(Backbone())
    short, long = _encode_text_rows(tokenizer, encoder, ["abcd", "x" * 127], "cpu")
    assert not encoder.backbone.scale.requires_grad
    torch.testing.assert_close(
        short[0].squeeze(-1), torch.tensor([6.0, 9.0, 12.0, 15.0, 3.0])
    )
    assert long[0].shape == (128, 1)
    assert long[1][-2].tolist() == [126, 127]
    assert long[1][-1].tolist() == [0, 0]
    torch.testing.assert_close(long[0][:-1, 0], torch.arange(2.0, 129.0) * 3)


def test_stale_scene_and_text_layouts_are_rejected(tmp_path):
    from rcr.proposed.nn.encoders import QueryTextCache

    torch.save({"layout": "scene-v2"}, tmp_path / "index.pt")
    with pytest.raises(ValueError, match="scene cache layout"):
        scene.SceneCache(tmp_path)
    with pytest.raises(ValueError, match="text cache layout"):
        QueryTextCache(tmp_path)
