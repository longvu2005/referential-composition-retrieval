"""Bank candidate inventory and portable, final APSI encoder images (CPU only)."""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image
from torch import Tensor

from rcr.common.geometry import letterbox_geometry
from rcr.common.json_views import project_object, selected_jsonl
from rcr.common.protocol import active_seeds
from rcr.whoweave.evidence import (
    load_candidate_bank_split,
    load_evidence_artifact,
    requested_splits,
    validate_splits,
)

if TYPE_CHECKING:
    from rcr.common.data import RCRData


def candidate_inventory(
    cfg: dict, splits: tuple[str, ...] | list[str], *, retain_built: bool = False
) -> tuple[dict, list[dict], set[int]]:
    """Read Top-K indices only; retained splits match a patch cache rebuild."""
    if splits:
        validate_splits(cfg, splits)
    if "test" in splits:
        if list(splits) != ["test"]:
            raise ValueError("export/build TEST inventory separately")
        from rcr.whoweave.features.test_inputs import (
            test_input_config,
            verify_test_features,
        )

        cfg = test_input_config(cfg)
        verify_test_features(cfg)
    folder = Path(cfg["evidence"]["candidate_bank_dir"])
    common = load_evidence_artifact(folder / "gallery-geometry.pt")
    selected = (
        (["test"] if list(splits) == ["test"] else ["train", "val"])
        if retain_built
        else splits
    )
    banks = []
    for seed in active_seeds(cfg):
        bank = {}
        for split in selected:
            path = folder / f"candidate-bank-seed-{seed}-{split}.pt"
            if path.exists():
                bank[split] = load_candidate_bank_split(cfg, seed, split)
            elif split in splits:
                raise ValueError(
                    "build the requested bank splits before patches "
                    "or export_scene_inputs"
                )
        banks.append(bank)
    chosen = set()
    for bank in banks:
        for split in selected:
            if split in bank:
                chosen.update(
                    bank[split]["candidate_image_indices"].long().flatten().tolist()
                )
    if any(i < 0 or i >= len(common["image_ids"]) for i in chosen):
        raise ValueError("bank Top-K indices are outside the common gallery")
    return common, banks, chosen


def missing_image_ids(common: dict, images: Tensor, directory: str | Path) -> list[str]:
    """Sorted candidate image IDs absent from the prepared image directory."""
    directory = Path(directory)
    return sorted(
        common["image_ids"][i]
        for i in images
        if not (directory / f"{common['image_ids'][i]}.jpg").is_file()
    )


def write_image_inventory(ids: Tensor, directory: str | Path) -> Path:
    """Write the candidate image inventory as one ID per line."""
    path = Path(directory) / "image-inventory.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{image_id}\n" for image_id in ids), encoding="utf-8")
    return path


def list_missing_images(
    cfg: dict, splits: tuple[str, ...] | list[str], directory: str | Path
) -> dict:
    """List absent APSI inputs without loading encoders or originals."""
    common, _, images = candidate_inventory(cfg, splits, retain_built=True)
    ids = missing_image_ids(common, images, directory)
    path = write_image_inventory(ids, directory)
    for image_id in ids:
        print(image_id, flush=True)
    return {"missing_image_ids": ids, "inventory_path": str(path)}


def letterbox_image(image: Image.Image, size: int) -> Image.Image:
    """BICUBIC aspect-preserving square canvas for APSI image input."""
    resized, offset = letterbox_geometry(image.size, (size, size))
    canvas = Image.new("RGB", (size, size))
    canvas.paste(image.resize(resized, Image.Resampling.BICUBIC), offset)
    return canvas


def validate_jpeg_quality(quality: int) -> None:
    """Validate JPEG quality or the explicit lossless setting."""
    if quality is not None and (type(quality) is not int or not 1 <= quality <= 100):
        raise ValueError("APSI jpeg_quality must be null or an integer in [1, 100]")


def jpeg_bytes(image: Image.Image, quality: int) -> bytes:
    """Encode a candidate canvas using the configured JPEG quality."""
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality)
        return buffer.getvalue()


def read_scene_input(
    cfg: dict, data: RCRData, common: dict, index: Tensor
) -> Image.Image:
    """Read an original or prepared candidate image, checking its size."""
    p = cfg["evidence"]["scene_tokens"]
    image_id = common["image_ids"][index]
    directory = p.get("prepared_image_dir")
    path = (
        Path(directory) / f"{image_id}.jpg"
        if directory is not None
        else data.image_path(image_id)
    )
    with Image.open(path) as source:
        picture = source.convert("RGB")
    expected = (
        (p["image_size"], p["image_size"])
        if directory is not None
        else tuple(common["image_sizes"][index].tolist())
    )
    if picture.size != expected:
        raise ValueError(
            f"APSI image {image_id} at {path} has size {picture.size}; "
            f"expected {expected}"
        )
    return picture


def export_scene_inputs(
    cfg: dict,
    *,
    split: str,
    output_dir: str | Path,
    exclude_present_in: str | Path | None = None,
) -> dict:
    """Export selected banks; 'all' includes every built, permitted split."""
    splits = [] if split == "all" else requested_splits(cfg, split)
    common, _, images = candidate_inventory(cfg, splits, retain_built=split == "all")
    ids = (
        missing_image_ids(common, images, exclude_present_in)
        if exclude_present_in is not None
        else sorted(common["image_ids"][i] for i in images)
    )
    output_dir = Path(output_dir)
    manifest = write_image_inventory(
        ids, output_dir
    )  # Persist the upload inventory before any JPEG.
    p = cfg["evidence"]["scene_tokens"]
    quality = p["jpeg_quality"]
    validate_jpeg_quality(quality)
    if quality is None:
        raise ValueError(
            "export_scene_inputs-patch-images requires a non-null APSI jpeg_quality"
        )
    threads = cfg["evidence"]["threads"]
    if type(threads) is not int or threads < 1:
        raise ValueError("evidence.threads must be a positive integer")
    if ids:
        rows = selected_jsonl(
            Path(cfg["data"]["final_dir"]) / "images.jsonl",
            "image_id",
            set(ids),
            project=lambda line: project_object(line, ("image_id", "path")),
        )
        paths = {
            r["image_id"]: Path(cfg["data"]["image_root"]) / r["path"] for r in rows
        }
        sizes = dict(
            zip(common["image_ids"], common["image_sizes"].tolist(), strict=True)
        )

        def write(image_id):
            with Image.open(paths[image_id]) as source:
                picture = source.convert("RGB")
            if picture.size != tuple(sizes[image_id]):
                raise ValueError(f"image size changed for {image_id}")
            pixels = letterbox_image(picture, p["image_size"])
            target = output_dir / f"{image_id}.jpg"
            temporary = target.with_suffix(".jpg.tmp")
            temporary.write_bytes(jpeg_bytes(pixels, quality))
            temporary.replace(target)

        with ThreadPoolExecutor(max_workers=threads) as pool:
            for _ in pool.map(write, ids):
                pass
    print(
        f"Exported {len(ids)} APSI images to {output_dir}; inventory: {manifest}",
        flush=True,
    )
    return {"exported_image_ids": ids, "inventory_path": str(manifest)}
