"""Shared CPU fixtures with the production coarse cache contracts."""

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rcr.common import detection
from rcr.common.albums import album_bucket
from rcr.common.config import load_config
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.coarse.conditions import query_prompts
from rcr.whoweave.features.crops import CROP_LAYOUT, CROP_POLICY
from rcr.whoweave.features.encoders import NATIVE_TEXT_POLICY, image_encoder_record
from rcr.whoweave.features.image_features import (
    PATCH_HW,
    ROI_HW,
    SCENE_HW,
    SCENE_LAYOUT,
)


@pytest.fixture(autouse=True)
def _stub_wandb(monkeypatch, tmp_path):
    """The suite never authenticates or starts a real SDK/network session."""

    def init(**_settings):
        return SimpleNamespace(
            summary={},
            config={},
            define_metric=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
            finish=lambda: None,
        )

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(
            init=init,
            Table=lambda **values: values,
        ),
    )
    from rcr.common.tracking import Tracker

    original = Tracker.__init__

    def local_only(self, cfg, output, *args, **kwargs):
        assert Path(output).resolve().is_relative_to(tmp_path.resolve()), (
            f"tracking must stay in this test's scratch directory: {output}"
        )
        original(self, cfg, output, *args, **kwargs)

    monkeypatch.setattr(Tracker, "__init__", local_only)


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
    "reference_image_indices": ("p1", "p2"),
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


def write_membership(path, samples):
    """Frozen ReferenceSetGrounder output: Subject s owns reference slot s."""
    rows = {
        row["sample_id"]: {
            "member_detection_indices": [[s] for s in range(len(row["subjects"]))],
            "member_probabilities": [
                [0.9 - 0.1 * s] for s in range(len(row["subjects"]))
            ],
        }
        for row in samples
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"format": "whoweave-reference-memberships-2", "predictions": rows, "seed": 0},
        path,
    )


def write_native_text(root, samples, extra=()):
    generator = torch.Generator().manual_seed(911)
    texts = [text for row in samples for text in query_prompts(row)]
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
    cfg = load_config("configs/whoweave.yaml")
    final, det, crops, scenes, native = (
        root / name for name in ("final", "detections", "crops", "scene", "native")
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
        query_roles = ["reference_image_indices", "positive", "pair", "mirror"][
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
        "encoder": image_encoder_record(cfg),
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
            "image_encoder": image_encoder_record(cfg),
            "storage_dtype": "float16",
            "global_features": torch.randn(len(names), 768, generator=generator),
        },
        scenes / "index.pt",
    )
    write_membership(root / "grounding" / "reference-memberships.pt", samples)
    write_native_text(native, samples)
    cfg["data"].update(
        final_dir=str(final),
        image_root=str(root / "images"),
        detection_cache=str(det),
        crop_cache=str(crops),
        image_feature_cache=str(scenes),
        pooled_text_cache=str(native),
    )
    cfg["supervision"]["cache_path"] = str(root / "supervision.json")
    cfg["pipeline"]["seed"] = 0
    cfg["runtime"]["environment_lock"] = None
    cfg["runtime"]["device"] = "cpu"
    cfg["wandb"]["enabled"] = False
    cfg["coarse"]["scoring"]["assignment_threshold"] = -1.0
    cfg["coarse"]["train"]["identity"].update(
        epochs=3,
        validation_epochs=[1, 2, 3],
        max_identities_per_step=4,
        crops_per_identity=2,
    )
    cfg["coarse"]["retrieve"].update(query_batch_size=2)
    cfg["grounding"]["predictions_path"] = str(
        root / "grounding" / "reference-memberships.pt"
    )
    cfg["coarse"]["output_dir"] = str(root / "run")
    cfg["coarse"]["checkpoint"] = str(root / "run" / "best.pt")
    return cfg


@pytest.fixture(scope="session", autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def _small_test_scratch(tmp_path):
    yield
    if os.environ.get("RCR_CLEAN_TEST_TMP") == "1":
        shutil.rmtree(tmp_path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _synthetic_pretrained_provenance(monkeypatch):
    from rcr.common import provenance

    # CPU fixtures contain synthetic vectors, never the local multi-GB HF models.
    monkeypatch.setattr(provenance, "pretrained_hashes", lambda revision: {})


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
    from rcr.whoweave.coarse.train import train

    cfg = cached_workflow
    checkpoint = train(cfg)
    selected = load_config(checkpoint.parent / "selected.yaml")
    return selected, load_rcr_data(cfg["data"]["final_dir"]), checkpoint


@pytest.fixture(autouse=True)
def _cpu_host_lock_bypass(monkeypatch):
    from rcr.common import runtime

    check = runtime.check_environment

    def checked(cfg):
        if cfg["runtime"]["environment_lock"] is None:
            return
        return check(cfg)

    monkeypatch.setattr(runtime, "check_environment", checked)


def synthetic_fitted_phases(cfg, *, basis=None, inputs=()):
    """Explicit synthetic parameters for tests of unchanged inference mathematics."""
    from rcr.whoweave.fitted import publish_phase

    upstream = list(inputs)
    values = {
        "grounding": {},
        "identity": {},
        "calibration": {},
        "pretrained": {"scene_logit_scale": 112.9, "eos_token_id": 1},
        "ownership": {
            "weights": torch.tensor(
                [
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
            )
        },
        "scene-basis": {
            "basis": torch.eye(768)[:, : cfg["evidence"]["scene_tokens"]["basis_rank"]]
            if basis is None
            else basis,
            "retained_energy_fraction": 1.0,
        },
    }
    for phase, value in values.items():
        upstream = [
            publish_phase(
                cfg,
                phase,
                value,
                upstream,
                details={"origin": "synthetic test fixture, no benchmark fitting"},
            )
        ]
