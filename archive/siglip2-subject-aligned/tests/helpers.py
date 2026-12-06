"""Small synthetic features with the production cache formats."""

import json
import re
from pathlib import Path

import torch

from rcr.common import detection
from rcr.common.config import load_config
from rcr.dataset.context_pairs import pair_inputs
from rcr.proposed.cache.build import fafa_spec
from rcr.proposed.cache.native import NATIVE_VERSION, query_entries
from rcr.proposed.cache.scene import PATCH_HW, ROI_HW, SCENE_HW, SCENE_LAYOUT
from rcr.proposed.nn.encoders import TEXT_POLICY, QueryTextCache, _text_key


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
    texts = sorted(
        {text for row in samples for text in QueryTextCache._texts(row, True, True)}
    )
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


def prepared_workflow(root: Path):
    """Three disjoint splits with unchanged detection/FAFA slot order."""
    cfg = load_config("configs/proposed.yaml")
    final, det, scenes, persons, queries, texts = (
        root / name
        for name in ("final", "detections", "scene", "persons", "queries", "text")
    )
    (final / "splits").mkdir(parents=True)
    det.mkdir()
    for path in (scenes / "features", persons / "targets", queries / "features"):
        path.mkdir(parents=True)
    samples, images, heads, splits = [], [], [], {}
    for split in ("train", "val", "test"):
        image_ids = [
            f"{split}-{role}"
            for role in ("query", "positive", "negative", "other", "empty")
        ]
        q, positive = image_ids[:2]
        sample = {
            **_sample(f"{split}-sample", q, positive),
            "case_type": "RELATIONAL",
            "final_desc": (
                "Identify Subject 1 as the person on the left and "
                "Subject 2 as the person on the right"
            ),
            "final_change": (
                "then retrieve target images where Subject 1 hands a ball to Subject 2"
            ),
            "subjects": [
                {"subject_id": 1, "identity_ids": ["p1"]},
                {"subject_id": 2, "identity_ids": ["p2"]},
            ],
        }
        samples.append(sample)
        splits[split] = [sample["sample_id"]]
        (final / "splits" / f"{split}.txt").write_text(sample["sample_id"] + "\n")
        for image_id in image_ids:
            images.append({"image_id": image_id, "path": f"{split}/{image_id}.jpg"})
            for i in range(2 if not image_id.endswith("empty") else 0):
                identity = (
                    f"p{i + 1}" if not image_id.endswith("other") else f"other{i}"
                )
                heads.append(
                    {
                        "image_id": image_id,
                        "identity_id": identity,
                        "x": 10 + 50 * i,
                        "y": 10,
                        "width": 12,
                        "height": 12,
                    }
                )
    train_pair = pair_inputs(samples[:1], images, heads, {"train": splits["train"]})[0]
    negative = "then retrieve target images where Subject 2 hands a ball to Subject 1"
    # Use a different predicate as well so the synthetic text tokens test gradients.
    negative = negative.replace("hands a ball to", "takes a book from")
    verified = {
        "pair_id": train_pair["pair_id"],
        "sample_id": samples[0]["sample_id"],
        "split": "train",
        "case_type": "RELATIONAL",
        "query_image_id": samples[0]["query_image_id"],
        "target_image_id": samples[0]["target_image_id"],
        "negative_change": negative,
        "status": "verified",
    }

    def jsonl(name, rows):
        (final / name).write_text("".join(json.dumps(row) + "\n" for row in rows))

    jsonl("samples.jsonl", samples)
    jsonl("images.jsonl", images)
    jsonl("gallery.jsonl", [{"image_id": row["image_id"]} for row in images])
    jsonl("head_boxes.jsonl", heads)
    jsonl("context_pairs.jsonl", [verified])
    (final / "manifest.json").write_text('{"version":"synthetic"}')
    ids = [row["image_id"] for row in images]
    counts = torch.tensor([0 if name.endswith("empty") else 2 for name in ids])
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
    boxes = torch.tensor([[5.0, 8.0, 45.0, 95.0], [55.0, 8.0, 96.0, 95.0]])
    head_boxes = torch.tensor([[10.0, 10.0, 22.0, 22.0], [60.0, 10.0, 72.0, 22.0]])
    mask = torch.arange(2)[None] < counts[:, None]
    index = {
        "layout": detection.HEAD_LAYOUT,
        "source": detection._source(),
        "detector": cfg["detector"],
        "prompt": "person",
        "image_ids": ids,
        "image_sizes": torch.full((len(ids), 2), 100),
        "offsets": offsets,
        "boxes_pixel": boxes.repeat(len(heads) // 2, 1),
        "head_boxes_pixel": head_boxes.repeat(len(heads) // 2, 1),
        "head_valid": torch.ones(len(heads), dtype=torch.bool),
    }
    index["cache_id"] = detection._cache_id(index)
    torch.save(index, det / "index.pt")
    signature = {
        "detection_cache_id": index["cache_id"],
        "spec": fafa_spec(load_config("configs/person_encoder.yaml")),
        "checkpoint_sha256": "test-encoder",
        "detector": cfg["detector"],
        "encoder_precision": "float32",
    }
    person_meta = {
        key: signature[key]
        for key in ("spec", "checkpoint_sha256", "encoder_precision")
    }
    person_meta.update(backend="fafa", hidden_dim=3)
    fafa_id = "fixture-fafa"
    visual = torch.tensor(
        [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]]
    ).repeat(len(heads) // 2, 1)
    torch.save(
        {
            "layout": "fafa",
            "format_version": 8,
            "cache_id": fafa_id,
            "signature": signature,
            "detection_cache_id": index["cache_id"],
            "image_ids": ids,
            "mask": mask,
            "persons": visual,
            "person_offsets": offsets,
            "detector": cfg["detector"],
            "person_encoder": person_meta,
            "native": {"version": NATIVE_VERSION, "dim": 4, "tokens": 6},
        },
        persons / "index.pt",
    )
    gen = torch.Generator().manual_seed(837)
    for i, count in enumerate(counts.tolist()):
        torch.save(
            {
                "cache_id": fafa_id,
                "key": ids[i],
                "features": torch.randn(count, 6, 4, generator=gen),
            },
            persons / "targets" / f"{i}.pt",
        )
        torch.save(
            {
                "cache_id": "fixture-scene",
                "image_id": ids[i],
                "scene": torch.randn(64, 768, generator=gen).half(),
                "scene_mask": torch.ones(64, dtype=torch.bool),
                "roi": torch.randn(count, 6, 768, generator=gen).half(),
                "roi_mask": torch.ones(count, 6, dtype=torch.bool),
                "boxes": boxes[:count] / 100,
                "heads": head_boxes[:count] / 100,
                "head_valid": torch.ones(count, dtype=torch.bool),
            },
            scenes / "features" / f"{i}.pt",
        )
    torch.save(
        {
            "layout": SCENE_LAYOUT,
            "format_version": 4,
            "cache_id": "fixture-scene",
            "detection_cache_id": index["cache_id"],
            "counts": counts,
            "image_ids": ids,
            "scene_dim": 768,
            "global_dim": 768,
            "raw_patch_hw": PATCH_HW,
            "patch_hw": SCENE_HW,
            "roi_hw": ROI_HW,
            "image_encoder": cfg["image_encoder"],
            "storage_dtype": "float16",
            "global_features": torch.zeros(len(ids), 768),
        },
        scenes / "index.pt",
    )
    entries = query_entries(samples, signature)
    torch.save(
        {
            "layout": "fafa-queries",
            "version": NATIVE_VERSION,
            "cache_id": "fixture-query",
            "signature": signature,
            "dim": 4,
            "queries": entries,
        },
        queries / "index.pt",
    )
    for row in entries.values():
        for key in row["features"]:
            torch.save(
                {
                    "cache_id": "fixture-query",
                    "key": key,
                    "features": torch.randn(2, 4, generator=gen),
                },
                queries / "features" / f"{key}.pt",
            )
    write_text_features(texts, [*samples, {**samples[0], "final_change": negative}])
    cfg["data"].update(
        final_dir=str(final),
        image_root=str(root / "images"),
        detection_cache=str(det),
        scene_cache=str(scenes),
        fafa_image_cache=str(persons),
        fafa_query_cache=str(queries),
        text_cache=str(texts),
    )
    cfg["person_encoder"]["fafa_config"] = str(root / "cache-only-fafa.yaml")
    cfg["cache"]["supervision_cache"] = str(root / "supervision.json")
    cfg["model"].update(dim=16, num_heads=4, identity_dim=4, identity_hidden_dim=8)
    cfg["model"]["fine_matching"]["identity_threshold"] = -1.0
    cfg["retrieval"].update(
        tau_bg=-3.0, coarse_batch_size=2, query_batch_size=2, fine_batch_size=2
    )
    cfg["runtime"]["device"] = "cpu"
    cfg["train"].update(
        epochs=3,
        context_warmup_epochs=1,
        batch_size=1,
        candidates=3,
        context_batch_size=2,
        amp=False,
    )
    cfg["train"]["identity_sampling"]["max_crops"] = 0
    cfg["train"]["sampling"]["partial_id_quota"] = 0
    cfg["evaluation"]["every_epochs"] = 1
    cfg["wandb"]["enabled"] = False
    cfg["output"]["dir"] = str(root / "run")
    return cfg
