"""Deterministic frozen sentence/image cosine baseline on permitted VAL features."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rcr.common.config import load_config
from rcr.common.data import load_rcr_data, split_image_ids, split_samples
from rcr.common.io import sha256_file, write_json
from rcr.common.provenance import source_digest
from rcr.evaluation.evaluate import evaluate_rankings
from rcr.whoweave.features.encoders import CAPTION_TEXT_POLICY


def sentence_rankings(images, text, references):
    """Full gallery cosine, self excluded; stable ties retain gallery order."""
    images, text = torch.as_tensor(images).float(), torch.as_tensor(text).float()
    references = torch.as_tensor(references, dtype=torch.long)
    if (
        images.ndim != 2
        or text.ndim != 2
        or images.shape[1] != text.shape[1]
        or references.shape != (len(text),)
        or len(images) < 2
        or not torch.isfinite(images).all()
        or not torch.isfinite(text).all()
        or (references < 0).any()
        or (references >= len(images)).any()
    ):
        raise ValueError("invalid public frozen baseline tensors")
    scores = F.normalize(text, dim=-1) @ F.normalize(images, dim=-1).T
    scores[torch.arange(len(text)), references] = -torch.inf
    return scores.argsort(dim=1, descending=True, stable=True)[:, :-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--runtime")
    parser.add_argument(
        "--features",
        type=Path,
        required=True,
        help="Public NPZ: image_vectors, sentence_vectors, sample_ids, gallery_ids",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.runtime)
    if cfg["split"] != "val" or cfg["rerank"]["evaluate"]["split"] != "val":
        parser.error("baseline reproduction is VAL-only")
    if args.output.exists():
        parser.error("use a fresh reproduction output")
    data = load_rcr_data(
        cfg["data"]["final_dir"], cfg["data"]["image_root"], splits=("val",)
    )
    samples, gallery = split_samples(data, "val"), split_image_ids(data, "val")
    metadata = json.loads(args.features.with_suffix(".json").read_text())
    if (
        metadata.get("split") != "val"
        or metadata.get("encoder") != cfg["image_encoder"]
        or metadata.get("features_sha256") != sha256_file(args.features)
        or metadata.get("public_text_policy") != CAPTION_TEXT_POLICY
        or not isinstance(metadata.get("pretrained_weights_sha256"), str)
        or len(metadata["pretrained_weights_sha256"]) != 64
        or not metadata.get("source_assets_sha256")
    ):
        raise ValueError(
            "missing or incompatible signed public baseline feature metadata"
        )
    with np.load(args.features, allow_pickle=False) as saved:
        public = dict(saved)
    if set(public) != {
        "image_vectors",
        "sentence_vectors",
        "sample_ids",
        "gallery_ids",
    }:
        raise ValueError("baseline NPZ accepts public fields only")
    if public["gallery_ids"].tolist() != gallery or public["sample_ids"].tolist() != [
        s["sample_id"] for s in samples
    ]:
        raise ValueError(
            "public baseline features disagree with VAL sample/gallery order"
        )
    order = sentence_rankings(
        public["image_vectors"],
        public["sentence_vectors"],
        [gallery.index(s["query_image_id"]) for s in samples],
    )
    rankings = {
        s["sample_id"]: [gallery[i] for i in row]
        for s, row in zip(samples, order.tolist(), strict=True)
    }
    identities = {
        i: {b["identity_id"] for b in data.gt_head_boxes_by_image.get(i, [])}
        for i in gallery
    }
    result = evaluate_rankings(
        samples, gallery, identities, rankings, initial_rankings=rankings
    )
    result["reproduction"] = {
        "method": "frozen-sentence-cosine",
        "runs": 1,
        "fitted": False,
        "split": "val",
        "source_digest": source_digest(),
        "features_sha256": sha256_file(args.features),
        "feature_manifest_sha256": sha256_file(args.features.with_suffix(".json")),
        "warning": "baseline-only; no identity supervision; not an official result",
    }
    args.output.mkdir(parents=True)
    np.savez(
        args.output / "predictions.npz",
        rankings=order.numpy(),
        sample_ids=public["sample_ids"],
        gallery_ids=public["gallery_ids"],
    )
    write_json(args.output / "metrics.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
