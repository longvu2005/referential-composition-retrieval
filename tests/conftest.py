"""Shared CPU fixtures with the production coarse cache contracts."""

import json
import os
import re
from pathlib import Path

import pytest
import torch

from rcr.common import detection
from rcr.common.albums import album_bucket
from rcr.common.config import load_config
from rcr.common.torch_io import tensor_digest
from rcr.proposed.coarse.conditions import query_prompts, selectors
from rcr.proposed.features.crops import CROP_LAYOUT, CROP_POLICY
from rcr.proposed.features.encoders import (
    NATIVE_TEXT_POLICY,
    TEXT_POLICY,
    QueryTextCache,
    _text_key,
)
from rcr.proposed.features.scene import PATCH_HW, ROI_HW, SCENE_HW, SCENE_LAYOUT

SELECT = (
    "Identify Subject 1 as the person on the left and "
    "Subject 2 as the person on the right"
)
CHANGE = (
    "then retrieve target images where Subject 1 is wearing a red hat "
    "while Subject 2 is sitting"
)
BODY = torch.tensor([[5.0, 8.0, 45.0, 95.0], [55.0, 8.0, 96.0, 95.0]])
HEAD = torch.tensor([[10.0, 10.0, 22.0, 22.0], [60.0, 10.0, 72.0, 22.0]])
LAYOUTS = {
    "query": ("p1", "p2"),
    "positive": ("p1", "p2"),
    "swapped": ("p2", "p1"),
    "partial": ("p1", "o1"),
    "other": ("o1", "o2"),
    "pair": ("p1", "p2"),
    "mirror": ("p2", "p1"),
    "empty": (),
}


def _sample(sample_id, query, target):
    return {
        "sample_id": sample_id,
        "case_type": "INDIVIDUAL",
        "query_image_id": query,
        "target_image_id": target,
        "positive_image_ids": [target],
        "subjects": [{"subject_id": 1, "identity_ids": ["p1"]}],
        "final_desc": "Identify Subject 1 as the person",
        "final_change": "then retrieve images where Subject 1 is standing",
        "final_instruction": "person standing",
    }


def _albums():
    """Album names in and outside the TRAIN calibration hash bucket."""
    inside = [f"album{i}" for i in range(200) if album_bucket(f"album{i}", 5)]
    outside = [f"album{i}" for i in range(200) if not album_bucket(f"album{i}", 5)]
    return inside, outside


def write_text_features(root, samples):
    generator = torch.Generator().manual_seed(417)
    features = root / "features"
    features.mkdir(parents=True)
    signature = {
        "policy": TEXT_POLICY,
        "dtype": "float16",
        "dim": 768,
        "cache_id": "fixture-text",
    }
    texts = sorted({text for row in samples for text in QueryTextCache._texts(row)})
    for text in texts:
        offsets = [match.span() for match in re.finditer(r"\w+", text)] + [(0, 0)]
        key = _text_key(text)
        tokens = torch.randn(len(offsets), 768, generator=generator).half()
        torch.save(
            {
                "key": key,
                "signature": signature,
                "tokens": tokens,
                "offsets": torch.tensor(offsets),
            },
            features / f"{key}.pt",
        )
    torch.save(
        {**signature, "keys": [_text_key(text) for text in texts]}, root / "index.pt"
    )


def write_native_text(root, samples, extra=()):
    generator = torch.Generator().manual_seed(911)
    texts = [text for row in samples for text in query_prompts(row)]
    for row in samples:
        parsed = selectors(row)
        if parsed is not None:
            texts.extend(p for prompts, _ in parsed for p in prompts)
    texts = list(dict.fromkeys([*texts, *extra]))
    vectors = torch.nn.functional.normalize(
        torch.randn(len(texts), 768, generator=generator)
    )
    root.mkdir(parents=True)
    torch.save(
        {
            "policy": NATIVE_TEXT_POLICY,
            "cache_id": "fixture-native",
            "runtime": {"device": "cpu"},
            "texts": texts,
            "vectors": vectors,
        },
        root / "index.pt",
    )


def prepared_workflow(root: Path, *, train_queries=4):
    """TRAIN/VAL/TEST with two-person RELATIONAL queries and shared slot order."""
    cfg = load_config("configs/proposed.yaml")
    final, det, crops, scenes, texts, native = (
        root / name
        for name in ("final", "detections", "crops", "scene", "text", "native")
    )
    (final / "splits").mkdir(parents=True)
    det.mkdir()
    crops.mkdir()
    (scenes / "features").mkdir(parents=True)
    inside, outside = _albums()
    samples, images, heads, identities = [], [], [], []
    counter = 0
    for split in ("train", "val", "test"):
        ids = {}
        for role, layout in LAYOUTS.items():
            # Linked query/positive albums must stay in one calibration bucket.
            # Keep the reversed pair component held out and the others fitted.
            pool = inside if layout == ("p2", "p1") else outside
            name = f"{pool[counter % len(pool)]}_{split}{role}"
            counter += 1
            ids[role] = name
            images.append({"image_id": name, "path": f"{split}/{name}.jpg"})
            identities.append(layout)
            for slot, identity in enumerate(layout):
                x1, y1, x2, y2 = HEAD[slot].tolist()
                heads.append(
                    {
                        "image_id": name,
                        "identity_id": identity,
                        "x": x1,
                        "y": y1,
                        "width": x2 - x1,
                        "height": y2 - y1,
                    }
                )
        query_roles = ["query", "positive", "pair", "mirror"][
            : train_queries if split == "train" else 1
        ]
        split_ids = []
        for n, role in enumerate(query_roles):
            left, right = LAYOUTS[role]
            positives = [
                ids[r]
                for r, layout in LAYOUTS.items()
                if layout == (left, right) and r != role
            ]
            sample = {
                **_sample(f"{split}-sample-{n}", ids[role], positives[0]),
                "case_type": "RELATIONAL",
                "positive_image_ids": positives,
                "final_desc": SELECT,
                "final_change": CHANGE,
                "subjects": [
                    {"subject_id": 1, "identity_ids": [left]},
                    {"subject_id": 2, "identity_ids": [right]},
                ],
            }
            samples.append(sample)
            split_ids.append(sample["sample_id"])
        (final / "splits" / f"{split}.txt").write_text(
            "".join(f"{sample_id}\n" for sample_id in split_ids)
        )

    def jsonl(name, rows):
        (final / name).write_text("".join(json.dumps(row) + "\n" for row in rows))

    jsonl("samples.jsonl", samples)
    jsonl("images.jsonl", images)
    jsonl("gallery.jsonl", [{"image_id": row["image_id"]} for row in images])
    jsonl("head_boxes.jsonl", heads)
    jsonl("context_pairs.jsonl", [])
    (final / "manifest.json").write_text('{"version":"synthetic"}')
    names = [row["image_id"] for row in images]
    counts = torch.tensor([len(layout) for layout in identities])
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
    total = int(offsets[-1])
    index = {
        "layout": detection.HEAD_LAYOUT,
        "source": detection._source(),
        "detector": cfg["detector"],
        "prompt": "person",
        "image_ids": names,
        "image_sizes": torch.full((len(names), 2), 100),
        "offsets": offsets,
        "boxes_pixel": BODY.repeat(total // 2, 1),
        "head_boxes_pixel": HEAD.repeat(total // 2, 1),
        "head_valid": torch.ones(total, dtype=torch.bool),
    }
    index["cache_id"] = detection._cache_id(index)
    torch.save(index, det / "index.pt")

    generator = torch.Generator().manual_seed(837)
    base = {
        name: (
            torch.randn(768, generator=generator),
            torch.randn(768, generator=generator),
        )
        for name in ("p1", "p2", "o1", "o2")
    }
    body = torch.zeros(total, 768)
    head = torch.zeros(total, 768)
    slot = 0
    for layout in identities:
        for identity in layout:
            body[slot] = base[identity][0] + 0.3 * torch.randn(768, generator=generator)
            head[slot] = base[identity][1] + 0.3 * torch.randn(768, generator=generator)
            slot += 1
    content = {
        "image_ids": names,
        "offsets": offsets,
        "head_valid": index["head_valid"],
        "covered": torch.ones(len(names), dtype=torch.bool),
        "body": body.half(),
        "head": head.half(),
        "encoder": cfg["image_encoder"],
        "preprocessing": CROP_POLICY,
        "detection_cache_id": index["cache_id"],
    }
    torch.save(
        {
            "layout": CROP_LAYOUT,
            "format_version": 1,
            "cache_id": tensor_digest(content),
            **content,
            "sources": [{"kind": "synthetic"}],
        },
        crops / "index.pt",
    )
    references = {row["query_image_id"] for row in samples}
    roi = torch.tensor([name in references for name in names])
    for i, (name, count) in enumerate(zip(names, counts.tolist(), strict=True)):
        if not roi[i]:
            continue
        torch.save(
            {
                "cache_id": "fixture-scene",
                "image_id": name,
                "global": torch.randn(768, generator=generator),
                "scene": torch.randn(64, 768, generator=generator).half(),
                "scene_mask": torch.ones(64, dtype=torch.bool),
                "roi": torch.randn(count, 6, 768, generator=generator).half(),
                "roi_mask": torch.ones(count, 6, dtype=torch.bool),
                "boxes": BODY[:count] / 100,
                "heads": HEAD[:count] / 100,
                "head_valid": torch.ones(count, dtype=torch.bool),
            },
            scenes / "features" / f"{i}.pt",
        )
    torch.save(
        {
            "layout": SCENE_LAYOUT,
            "format_version": 5,
            "available": torch.ones(len(names), dtype=torch.bool),
            "roi_available": roi,
            "cache_id": "fixture-scene",
            "detection_cache_id": index["cache_id"],
            "counts": counts,
            "image_ids": names,
            "scene_dim": 768,
            "global_dim": 768,
            "raw_patch_hw": PATCH_HW,
            "patch_hw": SCENE_HW,
            "roi_hw": ROI_HW,
            "image_encoder": cfg["image_encoder"],
            "storage_dtype": "float16",
            "global_features": torch.randn(len(names), 768, generator=generator),
        },
        scenes / "index.pt",
    )
    write_text_features(texts, samples)
    write_native_text(native, samples)
    cfg["data"].update(
        final_dir=str(final),
        image_root=str(root / "images"),
        detection_cache=str(det),
        crop_cache=str(crops),
        scene_cache=str(scenes),
        text_cache=str(texts),
        native_text_cache=str(native),
    )
    cfg["cache"]["supervision_cache"] = str(root / "supervision.json")
    cfg["runtime"]["device"] = "cpu"
    cfg["wandb"]["enabled"] = False
    cfg["recipe"]["identity_threshold"] = -1.0
    cfg["train"]["grounding"].update(epochs=2, batch_size=2)
    cfg["train"]["identity"].update(steps=12, identities=4, crops_per_identity=2)
    cfg["train"]["selector"].update(epochs=3, batch_size=2)
    cfg["retrieval"].update(query_batch_size=2, selector_batch_size=2)
    cfg["output"]["dir"] = str(root / "run")
    cfg["checkpoint"] = str(root / "run" / "best.pt")
    return cfg


@pytest.fixture(scope="session", autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def _restore_determinism_switches():
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    algorithms = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    yield
    torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn
    if workspace is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace


@pytest.fixture
def cached_workflow(tmp_path):
    return prepared_workflow(tmp_path)


@pytest.fixture
def saved_pipeline(cached_workflow):
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data
    from rcr.proposed.coarse.train import train

    cfg = cached_workflow
    checkpoint = train(cfg)
    selected = load_config(checkpoint.parent / "selected.yaml")
    return selected, load_rcr_data(cfg["data"]["final_dir"]), checkpoint
