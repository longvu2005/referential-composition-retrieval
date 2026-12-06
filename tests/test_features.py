"""BPJDet slots, native SigLIP 2 crop/scene/text caches and their provenance."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from rcr.common import detection
from rcr.common.config import load_config
from rcr.common.detection import DetectionCache, build_detection_cache
from rcr.proposed.cache import build, crops, scene
from rcr.proposed.nn.encoders import encode_native_text


@pytest.fixture
def inputs(tmp_path):
    cfg = load_config("configs/proposed.yaml")
    cfg["runtime"]["device"] = "cpu"
    for key in build.CACHE_KEYS:
        cfg["data"][key] = str(tmp_path / key)
    paths = {}
    for name, color in (("a", "white"), ("b", "black")):
        paths[name] = tmp_path / f"{name}.png"
        image = Image.new("RGB", (100, 50), color=color)
        image.putpixel((10, 10), (255, 0, 0))
        image.save(paths[name])
    data = SimpleNamespace(
        gallery_ids=["a", "b"],
        image_path=paths.__getitem__,
        images_by_id={name: {"path": f"val/{name}.png"} for name in paths},
    )
    return cfg, data


def detect_inputs(cfg, data, monkeypatch, root=None):
    boxes = torch.tensor([[7.25, 3.5, 58.75, 47.5], [15.0, 9.0, 80.0, 45.0]])
    values = iter([boxes, torch.empty(0, 4)])

    def detect(*args):
        body = next(values)
        head = torch.zeros_like(body)
        head[:1] = body[:1]
        valid = torch.arange(len(body)) == 0
        return body, head, valid

    monkeypatch.setattr(detection.bpjdet, "detect_persons", detect)
    root = root or cfg["data"]["detection_cache"]
    build_detection_cache(
        data.gallery_ids,
        [data.image_path(i) for i in data.gallery_ids],
        root,
        cfg["detector"],
        model=nn.Identity(),
    )
    return DetectionCache(root)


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


class Processor:
    """Record letterboxed crops and return their mean pixel as features."""

    def __init__(self):
        self.seen = []

    def __call__(self, images, return_tensors):
        self.seen.extend(image.size for image in images)
        pixels = torch.stack(
            [
                torch.tensor(image.getpixel((0, 0)), dtype=torch.float32)
                for image in images
            ]
        )
        return {"pixel_values": pixels[:, :, None, None].expand(-1, -1, 256, 256)}


class Encoder(nn.Module):
    def forward(self, pixels):
        pooled = pixels.mean((-1, -2)).repeat(1, 256)
        return None, pooled, (16, 16)


def test_crops_read_original_pixels_and_zero_absent_heads(inputs, monkeypatch):
    cfg, data = inputs
    detections = detect_inputs(cfg, data, monkeypatch)
    data.image_path = data.image_path
    processor = Processor()
    rows = crops._encode([0, 1], data, detections, Encoder(), processor, "cpu", 2)
    body, head = rows[0]
    assert body.shape == (2, 768) and head.shape == (2, 768)
    assert head[0].count_nonzero() and not head[1].count_nonzero()
    # Body crops start at the BPJDet pixel box: (7.25, 3.5) rounds into the image.
    assert processor.seen[0] == (52, 44) and len(processor.seen) == 3
    assert rows[1][0].shape == (0, 768)


def test_crop_cache_reuses_sources_by_identical_geometry(inputs, monkeypatch, tmp_path):
    cfg, data = inputs
    detections = detect_inputs(cfg, data, monkeypatch)
    source_root = tmp_path / "source-crops"
    encoded = {"count": 0}

    def fake_encode(images, *args):
        encoded["count"] += len(images)
        result = {}
        for image in images:
            count = int(detections.offsets.diff()[image])
            body = torch.full((count, 768), image + 1.0).half()
            head = body.clone()
            head[~detections.load_geometry(image)["head_valid"]] = 0
            result[image] = (body, head)
        return result

    monkeypatch.setattr(crops, "_encode", fake_encode)
    monkeypatch.setattr(crops, "_load_encoder", lambda *args: (None, None))
    first = crops.build_crop_cache(
        cfg, data, detections, source_root, [0, 1], device="cpu"
    )
    assert encoded["count"] == 2 and first.covered.all()
    cfg["cache"]["crop_sources"] = [
        {"index": str(source_root), "detections": cfg["data"]["detection_cache"]}
    ]
    second = crops.build_crop_cache(
        cfg, data, detections, tmp_path / "reused", [0, 1], device="cpu"
    )
    assert encoded["count"] == 2  # Everything came from the compatible source.
    assert torch.equal(second.body, first.body) and second.sources[0]["images"] == 2
    assert crops.CropCache(tmp_path / "reused").cache_id == first.cache_id


def test_legacy_pilot_crop_index_is_accepted_and_bound_to_detections(
    inputs, monkeypatch, tmp_path
):
    cfg, data = inputs
    detections = detect_inputs(cfg, data, monkeypatch)
    count = int(detections.offsets[-1])
    root = tmp_path / "pilot"
    root.mkdir()
    torch.save(
        {
            "image_ids": detections.image_ids,
            "offsets": detections.offsets,
            "head_valid": detections.head_valid,
            "body": torch.ones(count, 768).half(),
            "head": torch.zeros(count, 768).half(),
            "encoder": cfg["image_encoder"],
            "detection_cache_id": detections.cache_id,
            "source_manifest_sha256": "0" * 64,
            "body_patch_shards": [],
        },
        root / "index.pt",
    )
    cache = crops.CropCache(root)
    cache.validate_detections(detections)
    assert cache.cache_id.startswith("pilot-") and cache.covered.all()
    other = tmp_path / "other"
    other.mkdir()
    torch.save({"layout": "fafa", "format_version": 8}, other / "index.pt")
    with pytest.raises(ValueError, match="unsupported crop cache"):
        crops.CropCache(other)


def test_cache_paths_reject_fafa_keys_and_shared_directories(inputs):
    cfg, _ = inputs
    obsolete = {**cfg, "data": {**cfg["data"], "fafa_image_cache": "x"}}
    with pytest.raises(ValueError, match="archived FAFA"):
        build.cache_paths(obsolete)
    shared = {**cfg, "data": {**cfg["data"], "crop_cache": cfg["data"]["scene_cache"]}}
    with pytest.raises(ValueError, match="must differ"):
        build.cache_paths(shared)


def test_scene_format_five_keeps_rois_only_for_references(tmp_path):
    root = tmp_path / "scene"
    (root / "features").mkdir(parents=True)
    torch.save(
        {
            "layout": scene.SCENE_LAYOUT,
            "format_version": 5,
            "available": torch.tensor([True, True]),
            "roi_available": torch.tensor([True, False]),
            "cache_id": "s",
            "detection_cache_id": "d",
            "counts": torch.tensor([1, 0]),
            "image_ids": ["a", "b"],
            "scene_dim": 768,
            "global_dim": 768,
            "raw_patch_hw": scene.PATCH_HW,
            "patch_hw": scene.SCENE_HW,
            "roi_hw": scene.ROI_HW,
            "image_encoder": {},
            "storage_dtype": "float16",
            "global_features": torch.randn(2, 768),
        },
        root / "index.pt",
    )
    cache = scene.SceneCache(root)
    cache.require(torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="scene ROIs"):
        cache.require(torch.tensor([1]), roi=True)
    with pytest.raises(ValueError, match="no ROI evidence"):
        cache._load_item(1)


def test_native_text_pools_ordered_blocks_by_length_and_zeroes_empty_text():
    class Tokenizer:
        def __call__(self, texts, **kwargs):
            return {"input_ids": [[5] * len(text) for text in texts]}

    class Model(nn.Module):
        def forward(self, input_ids):
            content = (input_ids == 5).sum(-1, keepdim=True).float()
            return SimpleNamespace(
                pooler_output=torch.cat((content, torch.ones_like(content)), -1).repeat(
                    1, 384
                )
            )

    vectors = encode_native_text(
        ["", "ab", "x" * 70], "cpu", modules=(Tokenizer(), Model())
    )
    assert not vectors[0].count_nonzero()
    pair = torch.tensor([2.0, 1.0]).repeat(384)
    torch.testing.assert_close(vectors[1], torch.nn.functional.normalize(pair, dim=0))
    # 63 + 7 content tokens, weighted by length including EOS (64 and 8).
    pooled = torch.tensor([63.0 * 64 + 7 * 8, 64 + 8.0]).repeat(384)
    torch.testing.assert_close(vectors[2], torch.nn.functional.normalize(pooled, dim=0))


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
    assert result["scene"].shape == (64, 2)


def test_stale_scene_and_text_layouts_are_rejected(tmp_path):
    from rcr.proposed.nn.encoders import NativeTextCache, QueryTextCache

    torch.save({"layout": "scene-v2"}, tmp_path / "index.pt")
    with pytest.raises(ValueError, match="scene cache layout"):
        scene.SceneCache(tmp_path)
    with pytest.raises(ValueError, match="text cache layout"):
        QueryTextCache(tmp_path)
    with pytest.raises((ValueError, KeyError)):
        NativeTextCache(tmp_path)
    assert Path(tmp_path / "index.pt").is_file()
