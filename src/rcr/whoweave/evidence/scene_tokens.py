"""Project frozen vision pooling-head tokens into a joint TRAIN scene basis."""

from __future__ import annotations

import io
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torch.nn import Module

from rcr.common.geometry import letterbox_geometry
from rcr.common.protocol import pipeline_seed
from rcr.whoweave.evidence import (
    load_condition_index,
    load_crop_vectors,
    load_evidence_artifact,
    save_evidence_artifact,
    validate_splits,
)
from rcr.whoweave.evidence.scene_inputs import (
    candidate_inventory,
    jpeg_bytes,
    letterbox_image,
    missing_image_ids,
    read_scene_input,
    validate_jpeg_quality,
)

if TYPE_CHECKING:
    from rcr.common.data import RCRData


def load_scene_encoder(cfg: dict, device: str | torch.device) -> tuple:
    """Load the pinned frozen scene encoder."""
    from transformers import AutoImageProcessor, SiglipVisionModel

    settings = cfg["image_encoder"]
    processor = AutoImageProcessor.from_pretrained(
        settings["model"], revision=settings["revision"], use_fast=False
    )
    model = (
        SiglipVisionModel.from_pretrained(
            settings["model"], revision=settings["revision"]
        )
        .to(device)
        .eval()
    )
    return processor, model


def scene_token_vectors(head: Module, tokens: Tensor) -> Tensor:
    """Compute each patch's vision pooling-head value projection and residual MLP
    output.
    """
    attention, d = head.attention, tokens.shape[-1]
    value = F.linear(
        tokens, attention.in_proj_weight[2 * d :], attention.in_proj_bias[2 * d :]
    )
    hidden = attention.out_proj(value)
    return hidden + head.mlp(head.layernorm(hidden))


def scene_input_processor(
    processor: Callable, size: int, jpeg_quality: int, *, prepared: bool = False
) -> Callable:
    """Letterbox candidate pixels and apply the configured JPEG transport."""
    if not prepared:
        validate_jpeg_quality(jpeg_quality)

    def encode(images, return_tensors):
        if prepared:
            if any(image.size != (size, size) for image in images):
                raise ValueError(f"APSI prepared images must already be {size}x{size}")
        else:
            images = [letterbox_image(image, size) for image in images]
        if not prepared and jpeg_quality is not None:
            decoded = []
            for image in images:
                with io.BytesIO(jpeg_bytes(image, jpeg_quality)) as buffer:
                    with Image.open(buffer) as source:
                        decoded.append(source.convert("RGB"))
            images = decoded
        return processor(images=images, do_resize=False, return_tensors=return_tensors)

    return encode


def detection_patch_boxes(common: dict, size: int, patch_size: int) -> Tensor:
    """Detection boxes [N, 4] in native scene patch coordinates."""
    boxes, sizes, offsets = (
        common["boxes"].double(),
        common["image_sizes"].double(),
        common["offsets"].long(),
    )
    out = torch.zeros(int(offsets[-1]), 4)
    for i in range(len(sizes)):
        a, b = int(offsets[i]), int(offsets[i + 1])
        w, h = sizes[i].tolist()
        resized, offset = letterbox_geometry((w, h), (size, size))
        factors = torch.tensor(
            [resized[0] / w, resized[1] / h] * 2, dtype=torch.float64
        )
        shift = torch.tensor(list(offset) * 2, dtype=torch.float64)
        out[a:b] = ((boxes[a:b] * factors + shift) / patch_size).float()
    return out


def fit_scene_basis(
    units: np.ndarray,
    slot: Tensor,
    common: dict,
    train: dict,
    cfg: dict,
    *,
    diagnostics=None,
) -> tuple[Tensor, float]:
    """Fit a seeded joint basis from uncentred, trace-normalized TRAIN Grams."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    ev, p = cfg["evidence"], cfg["evidence"]["scene_tokens"]
    g = torch.Generator().manual_seed(pipeline_seed(cfg))
    train_images = torch.unique(train["candidate_image_indices"].long().flatten())
    train_slots = slot[train_images]
    if (train_slots < 0).any() or not len(train_slots):
        raise ValueError("APSI basis requires all TRAIN candidates")
    count = p["image_sampling_draws"]
    pick = train_slots[torch.randint(len(train_slots), (count,), generator=g)]
    # Sample FP16 units before casting selected patches to float32.
    patch = torch.from_numpy(units[pick.numpy()].copy()).reshape(-1, 768)
    patch = patch[
        torch.randperm(count * units.shape[1], generator=g)[: p["max_sampled_patches"]]
    ].float()
    vectors = F.normalize(
        load_evidence_artifact(ev["condition_views_path"])["vectors"].float(), dim=-1
    )
    index = load_condition_index(ev["condition_view_index_path"])[
        "sample_to_encoding_row"
    ]
    texts = torch.tensor([index.get(s, -1) for s in train["sample_ids"]])
    text = vectors[texts[texts >= 0]][:, :3].reshape(-1, 768)
    text = text[text.norm(dim=-1) > 0.5]
    if not len(text):
        raise ValueError("APSI basis has no TRAIN views")
    offsets = common["offsets"].long()
    dets = torch.cat(
        [
            torch.arange(int(offsets[i]), int(offsets[i + 1]))
            for i in train_images[: p["max_crop_images"]].tolist()
        ]
    )
    if not len(dets):
        raise ValueError("APSI basis has no TRAIN crops")
    body = F.normalize(load_crop_vectors(cfg)["body"].float(), dim=-1)
    crop = body[dets[torch.randperm(len(dets), generator=g)[: p["max_sampled_crops"]]]]
    grams = {
        name: x.double().T @ x.double()
        for name, x in (("patch", patch), ("text", text), ("crop", crop))
    }
    if p["basis_source"] == "joint":
        gram = sum(x / torch.trace(x) for x in grams.values())
    elif p["basis_source"] in ("patch", "text"):
        gram = grams[p["basis_source"]]
    else:
        raise ValueError("APSI basis_source must be joint, patch or text")
    energy, vectors = torch.linalg.eigh(gram.double())
    rank = p["basis_rank"]
    if not 0 < rank <= 768:
        raise ValueError("APSI basis_rank must be in [1, 768]")
    if diagnostics is not None:
        from rcr.common.torch_io import tensor_digest

        diagnostics.update(
            train_query_ids=list(train["sample_ids"]),
            train_query_ids_sha256=tensor_digest(sorted(train["sample_ids"])),
            train_candidate_image_ids=[
                common["image_ids"][i] for i in train_images.tolist()
            ],
            crop_prefix_image_ids=[
                common["image_ids"][i]
                for i in train_images[: p["max_crop_images"]].tolist()
            ],
            source_rows={"patch": len(patch), "crop": len(crop), "text": len(text)},
            gram_traces={
                name: float(torch.trace(value)) for name, value in grams.items()
            },
            sampling_policy=(
                "seed-local image draws; crop image prefix retained (audit risk)"
            ),
        )
    return vectors[:, -rank:].flip(1).float().contiguous(), float(
        energy[-rank:].sum() / energy.sum()
    )


def extend_scene_tokens_for_test(
    cfg: dict, data: RCRData, common: dict, chosen: list, device: str | torch.device
) -> None:
    """Add TEST candidates using the fitted basis and exact retained patch rows."""
    validate_splits(cfg, ["test"])
    ev, p = cfg["evidence"], cfg["evidence"]["scene_tokens"]
    output, geometry_path = (
        Path(ev["scene_tokens_path"]),
        Path(ev["detection_patch_boxes_path"]),
    )
    if not output.is_file() or not geometry_path.is_file():
        raise FileNotFoundError(
            "TEST patches require the fitted TRAIN/VAL patch cache; "
            "run the train flow first"
        )
    previous, spatial = (
        load_evidence_artifact(output),
        load_evidence_artifact(geometry_path),
    )
    slot, basis = previous["image_to_row"].clone(), previous["basis"]
    grid = p["native_grid_size"]
    if (
        previous.get("seed") != pipeline_seed(cfg)
        or slot.shape != (len(common["image_ids"]),)
        or basis.shape != (768, p["basis_rank"])
        or previous["coordinates"].shape[1:] != (grid * grid, p["basis_rank"])
        or previous["basis_source"] != p["basis_source"]
        or spatial["native_grid_size"] != grid
        or p["image_size"] != grid * p["patch_size"]
        or not torch.equal(
            spatial["detection_patch_boxes"],
            detection_patch_boxes(common, p["image_size"], p["patch_size"]),
        )
        or not torch.equal(spatial["image_coverage_mask"], slot >= 0)
    ):
        raise ValueError(
            "TEST patch cache differs from the fitted detection_patch_boxes/basis"
        )
    images = sorted(
        (i for i in chosen if slot[i] < 0),
        key=lambda i: str(data.image_path(common["image_ids"][i])),
    )
    if not images:
        return  # Reuse the completed artifact without rewriting its bytes.
    image_dir = p.get("prepared_image_dir")
    if image_dir is not None and (
        missing := missing_image_ids(common, images, image_dir)
    ):
        raise FileNotFoundError(
            "APSI image_dir is missing image ids: " + ", ".join(missing)
        )
    with native_scene_units(cfg, data, common, images, device) as units:
        extra = torch.empty(
            len(images), grid * grid, p["basis_rank"], dtype=torch.float16
        )
        for start in range(0, len(images), p["projection_batch_size"]):
            chunk = torch.from_numpy(
                units[start : start + p["projection_batch_size"]].copy()
            ).float()
            extra[start : start + len(chunk)] = (chunk @ basis).half()
        del units
    slot[images] = torch.arange(
        len(previous["coordinates"]), len(previous["coordinates"]) + len(images)
    )
    save_evidence_artifact(
        {
            **previous,
            "coordinates": torch.cat((previous["coordinates"], extra)),
            "image_to_row": slot,
        },
        output,
    )
    save_evidence_artifact({**spatial, "image_coverage_mask": slot >= 0}, geometry_path)


@torch.inference_mode()
def fit_scene_projection(cfg: dict) -> None:
    """Explicit TRAIN-only basis phase; inference builders have no fitting branch."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    from time import perf_counter

    from rcr.common.data import load_rcr_data
    from rcr.common.runtime import resolve_device
    from rcr.whoweave.fitted import load_phase, phase_path, publish_phase

    load_phase(cfg, "ownership")
    if phase_path(cfg, "scene-basis").exists():
        load_phase(cfg, "scene-basis")
        return
    started = perf_counter()
    data = load_rcr_data(
        cfg["data"]["final_dir"], cfg["data"]["image_root"], splits=("train",)
    )
    common, banks, chosen = candidate_inventory(cfg, ["train"], retain_built=False)
    images = sorted(chosen, key=lambda i: str(data.image_path(common["image_ids"][i])))
    slot = torch.full((len(common["image_ids"]),), -1, dtype=torch.long)
    slot[images] = torch.arange(len(images))
    diagnostics = {}
    with native_scene_units(cfg, data, common, images, resolve_device(cfg)) as units:
        basis, energy = fit_scene_basis(
            units, slot, common, banks[0]["train"], cfg, diagnostics=diagnostics
        )
    train_path = (
        Path(cfg["evidence"]["candidate_bank_dir"])
        / f"candidate-bank-seed-{pipeline_seed(cfg)}-train.pt"
    )
    # The live view table later appends VAL. Freeze only the TRAIN rows actually
    # consumed by the basis, so extension cannot invalidate fitted provenance.
    train = banks[0]["train"]
    index = load_condition_index(cfg["evidence"]["condition_view_index_path"])[
        "sample_to_encoding_row"
    ]
    vectors = load_evidence_artifact(cfg["evidence"]["condition_views_path"])["vectors"]
    train_text_path = phase_path(cfg, "scene-basis").with_name(
        "scene-basis-text-train.pt"
    )
    save_evidence_artifact(
        {
            "sample_ids": train["sample_ids"],
            "vectors": {
                sid: vectors[index[sid]] if sid in index else None
                for sid in train["sample_ids"]
            },
        },
        train_text_path,
    )
    publish_phase(
        cfg,
        "scene-basis",
        {"basis": basis, "retained_energy_fraction": energy},
        [
            phase_path(cfg, "ownership"),
            phase_path(cfg, "pretrained"),
            train_path,
            train_text_path,
        ],
        tracking_metrics={
            "scene-basis/fit_seconds": perf_counter() - started,
            "scene-basis/images": len(images),
            "scene-basis/rank": basis.shape[1],
        },
        details={
            "basis_source": cfg["evidence"]["scene_tokens"]["basis_source"],
            "sampling_seed": pipeline_seed(cfg),
            **diagnostics,
        },
    )


@contextmanager
def native_scene_units(cfg, data, common, images, device):
    """One bounded frozen extraction shared by TRAIN fitting and projection."""
    ev, p = cfg["evidence"], cfg["evidence"]["scene_tokens"]
    output = Path(ev["scene_tokens_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image_dir = p["prepared_image_dir"]
    if image_dir is not None and (
        missing := missing_image_ids(common, images, image_dir)
    ):
        raise FileNotFoundError(
            f"APSI image_dir {image_dir} is missing {len(missing)} image ids: "
            + ", ".join(missing)
        )
    processor, model = load_scene_encoder(cfg, device)
    processor = scene_input_processor(
        processor,
        p["image_size"],
        p["jpeg_quality"],
        prepared=p["prepared_image_dir"] is not None,
    )
    grid = p["native_grid_size"]
    with TemporaryDirectory(prefix="apsi-units-", dir=output.parent) as temporary:
        units = np.memmap(
            Path(temporary) / "units.bin",
            mode="w+",
            dtype=np.float16,
            shape=(len(images), grid * grid, 768),
        )
        for start in range(0, len(images), p["batch_size"]):
            batch = images[start : start + p["batch_size"]]
            pictures = [read_scene_input(cfg, data, common, i) for i in batch]
            pixels = processor(pictures, "pt")["pixel_values"].to(device)
            with torch.no_grad():
                tokens = model(pixel_values=pixels).last_hidden_state.float()
                if tokens.shape[1:] != (grid * grid, 768):
                    raise ValueError(
                        "vision tower patch lattice differs from APSI config"
                    )
                raw = scene_token_vectors(model.vision_model.head, tokens)
            units[start : start + len(batch)] = (
                F.normalize(raw, dim=-1).cpu().half().numpy()
            )
        units.flush()
        yield units
        del units


@torch.inference_mode()
def build_scene_token_cache(cfg, data, splits, device):
    """Apply the frozen TRAIN basis; never fit, including on an empty output root."""
    from rcr.whoweave.fitted import load_phase

    fitted = load_phase(cfg, "scene-basis")["values"]
    splits = validate_splits(cfg, splits)
    ev, p = cfg["evidence"], cfg["evidence"]["scene_tokens"]
    common, _, chosen = candidate_inventory(cfg, splits, retain_built=True)
    if common["image_ids"] != [
        i for i in data.gallery_ids if i in set(common["image_ids"])
    ]:
        raise ValueError("bank gallery differs from finalized data")
    output = Path(ev["scene_tokens_path"])
    basis = fitted["basis"]
    if list(splits) == ["test"] and not output.is_file():
        # A separate TEST-only source cache has its own geometry/indices; apply
        # the already verified TRAIN basis directly, without fitting.
        from rcr.whoweave.features.test_inputs import InferenceConfig

        if not isinstance(cfg, InferenceConfig):
            raise FileNotFoundError("TEST requires the fitted TRAIN/VAL patch cache")
    if output.exists():
        previous = load_evidence_artifact(output)
        if previous.get("seed") != pipeline_seed(cfg) or not torch.equal(
            previous["basis"], basis
        ):
            raise ValueError("scene cache differs from frozen TRAIN basis/seed")
        if all(previous["image_to_row"][i] >= 0 for i in chosen):
            return
        if list(splits) == ["test"]:
            return extend_scene_tokens_for_test(cfg, data, common, chosen, device)
    image_dir = p["prepared_image_dir"]
    if image_dir is not None and (
        missing := missing_image_ids(common, chosen, image_dir)
    ):
        raise FileNotFoundError(
            f"APSI image_dir {image_dir} is missing {len(missing)} image ids: "
            + ", ".join(missing)
        )
    images = sorted(chosen, key=lambda i: str(data.image_path(common["image_ids"][i])))
    slot = torch.full((len(common["image_ids"]),), -1, dtype=torch.long)
    slot[images] = torch.arange(len(images))
    grid = p["native_grid_size"]
    with native_scene_units(cfg, data, common, images, device) as units:
        z = torch.empty(len(images), grid * grid, p["basis_rank"], dtype=torch.float16)
        for start in range(0, len(images), p["projection_batch_size"]):
            chunk = torch.from_numpy(
                units[start : start + p["projection_batch_size"]].copy()
            ).float()
            z[start : start + len(chunk)] = (chunk @ basis).half()
    save_evidence_artifact(
        {
            "coordinates": z,
            "image_to_row": slot,
            "basis": basis,
            "basis_source": p["basis_source"],
            "seed": pipeline_seed(cfg),
            "retained_energy_fraction": fitted["retained_energy_fraction"],
        },
        output,
    )
    save_evidence_artifact(
        {
            "detection_patch_boxes": detection_patch_boxes(
                common, p["image_size"], p["patch_size"]
            ),
            "image_coverage_mask": slot >= 0,
            "native_grid_size": grid,
        },
        ev["detection_patch_boxes_path"],
    )
