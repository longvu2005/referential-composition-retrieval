"""Encode candidate patches and project their frozen MAP vectors into a joint TRAIN
basis."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from rcr.common.geometry import letterbox_geometry
from rcr.proposed.evidence import load, save
from rcr.proposed.evidence.patch_images import (
    candidate_inventory,
    jpeg_bytes,
    letterbox_image,
    missing_ids,
    read_candidate,
    validate_jpeg_quality,
)


def modules(cfg, device):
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


def patch_vectors(head, tokens):
    """Compute each patch's MAP value projection and residual MLP output."""
    attention, d = head.attention, tokens.shape[-1]
    value = F.linear(
        tokens, attention.in_proj_weight[2 * d :], attention.in_proj_bias[2 * d :]
    )
    hidden = attention.out_proj(value)
    return hidden + head.mlp(head.layernorm(hidden))


def candidate_processor(processor, size, jpeg_quality, *, prepared=False):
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


def geometry(common, size, patch_size):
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


def fit_basis(units, slot, common, train, cfg):
    """Fit a seeded joint basis from uncentred, trace-normalized TRAIN Grams."""
    ev, p = cfg["evidence"], cfg["evidence"]["apsi_cache"]
    g = torch.Generator().manual_seed(p["seed"])
    train_images = torch.unique(train["cand"].long().flatten())
    train_slots = slot[train_images]
    if (train_slots < 0).any() or not len(train_slots):
        raise ValueError("APSI basis requires all TRAIN candidates")
    count = p["sample_images"]
    pick = train_slots[torch.randint(len(train_slots), (count,), generator=g)]
    # Sample FP16 units before casting selected patches to float32.
    patch = torch.from_numpy(units[pick.numpy()].copy()).reshape(-1, 768)
    patch = patch[
        torch.randperm(count * units.shape[1], generator=g)[: p["sample_patches"]]
    ].float()
    vectors = F.normalize(load(ev["views"])["vectors"].float(), dim=-1)
    index = json.loads(Path(ev["views_index"]).read_text())
    texts = torch.tensor([index.get(s, -1) for s in train["sample_ids"]])
    text = vectors[texts[texts >= 0]][:, :3].reshape(-1, 768)
    text = text[text.norm(dim=-1) > 0.5]
    if not len(text):
        raise ValueError("APSI basis has no TRAIN views")
    offsets = common["offsets"].long()
    dets = torch.cat(
        [
            torch.arange(int(offsets[i]), int(offsets[i + 1]))
            for i in train_images[: p["crop_images"]].tolist()
        ]
    )
    if not len(dets):
        raise ValueError("APSI basis has no TRAIN crops")
    body = F.normalize(load(ev["crops"])["body"].float(), dim=-1)
    crop = body[dets[torch.randperm(len(dets), generator=g)[: p["sample_crops"]]]]
    grams = {
        name: x.double().T @ x.double()
        for name, x in (("patch", patch), ("text", text), ("crop", crop))
    }
    if p["basis_type"] == "joint":
        gram = sum(x / torch.trace(x) for x in grams.values())
    elif p["basis_type"] in ("patch", "text"):
        gram = grams[p["basis_type"]]
    else:
        raise ValueError("APSI basis_type must be joint, patch or text")
    energy, vectors = torch.linalg.eigh(gram.double())
    rank = p["basis_rank"]
    if not 0 < rank <= 768:
        raise ValueError("APSI basis_rank must be in [1, 768]")
    return vectors[:, -rank:].flip(1).float().contiguous(), float(
        energy[-rank:].sum() / energy.sum()
    )


@torch.inference_mode()
def build(cfg, data, splits, device):
    ev, p = cfg["evidence"], cfg["evidence"]["apsi_cache"]
    common, banks, chosen = candidate_inventory(cfg, splits, retain_built=True)
    if common["image_ids"] != data.gallery_ids:
        raise ValueError("bank gallery differs from finalized data")
    image_dir = p.get("image_dir")
    if image_dir is not None:
        missing = missing_ids(common, chosen, image_dir)
        if missing:
            raise FileNotFoundError(
                f"APSI image_dir {image_dir} is missing {len(missing)} image ids: "
                + ", ".join(missing)
                + ". Run build-evidence --part patches --list-missing DIR."
            )
    if p["basis_seed"] not in cfg["rerank"]["coarse_seeds"]:
        raise ValueError("APSI basis_seed must be a configured coarse seed")
    train = banks[cfg["rerank"]["coarse_seeds"].index(p["basis_seed"])].get("train")
    if train is None:
        raise ValueError("APSI basis must be fitted on a built TRAIN bank first")
    size, grid = p["image_size"], p["grid"]
    if size != grid * p["patch_size"]:
        raise ValueError("APSI image_size must equal grid * patch_size")
    # Sort by image paths; basis sampling uses canonical image IDs.
    images = sorted(chosen, key=lambda i: str(data.image_path(common["image_ids"][i])))
    slot = torch.full((len(common["image_ids"]),), -1, dtype=torch.long)
    slot[images] = torch.arange(len(images))
    processor, model = modules(cfg, device)
    processor = candidate_processor(
        processor, size, p["jpeg_quality"], prepared=image_dir is not None
    )
    head = model.vision_model.head
    # Full units can be tens of GB. Stage and project them on disk in bounded batches.
    output = Path(ev["patches"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="apsi-units-", dir=output.parent) as temporary:
        units = np.memmap(
            Path(temporary) / "units.bin",
            mode="w+",
            dtype=np.float16,
            shape=(len(images), grid * grid, 768),
        )
        for start in range(0, len(images), p["batch_size"]):
            batch = images[start : start + p["batch_size"]]
            pictures = [read_candidate(cfg, data, common, i) for i in batch]
            pixels = processor(pictures, "pt")["pixel_values"].to(device)
            tokens = model(pixel_values=pixels).last_hidden_state.float()
            if tokens.shape[1:] != (grid * grid, 768):
                raise ValueError("vision tower patch lattice differs from APSI config")
            raw = patch_vectors(head, tokens)
            units[start : start + len(batch)] = (
                F.normalize(raw, dim=-1).cpu().half().numpy()
            )
        units.flush()
        basis, energy = fit_basis(units, slot, common, train, cfg)
        z = torch.empty(len(images), grid * grid, p["basis_rank"], dtype=torch.float16)
        for start in range(0, len(images), p["projection_batch_size"]):
            chunk = torch.from_numpy(
                units[start : start + p["projection_batch_size"]].copy()
            ).float()
            z[start : start + len(chunk)] = (chunk @ basis).half()
        save(
            {
                "z": z,
                "slot": slot,
                "basis": basis,
                "basis_name": p["basis_type"],
                "energy": energy,
            },
            output,
        )
        del units
    save(
        {
            "geometry": geometry(common, size, p["patch_size"]),
            "image_covered": slot >= 0,
            "grid": grid,
        },
        ev["geometry"],
    )
