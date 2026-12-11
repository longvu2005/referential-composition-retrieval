"""Bank candidate inventory and portable, final APSI encoder images (CPU only)."""

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from rcr.common.geometry import letterbox_geometry
from rcr.common.io import load_jsonl
from rcr.proposed.evidence import load, permitted_splits, requested_splits


def candidate_inventory(cfg, splits, *, retain_built=False):
    """Read Top-K indices only; retained splits match a patch cache rebuild."""
    folder = Path(cfg["evidence"]["bank_dir"])
    common = load(folder / "common.pt")
    banks = [load(folder / f"bank-{s}.pt") for s in cfg["rerank"]["coarse_seeds"]]
    if not banks:
        raise ValueError("APSI requires configured coarse bank seeds")
    if any(s not in b for s in splits for b in banks):
        raise ValueError("build the requested bank splits before patches or export")
    selected = permitted_splits(cfg) if retain_built else splits
    chosen = set()
    for bank in banks:
        for split in selected:
            if split in bank:
                chosen.update(bank[split]["cand"].long().flatten().tolist())
    if any(i < 0 or i >= len(common["image_ids"]) for i in chosen):
        raise ValueError("bank Top-K indices are outside the common gallery")
    return common, banks, chosen


def missing_ids(common, images, directory):
    directory = Path(directory)
    return sorted(
        common["image_ids"][i]
        for i in images
        if not (directory / f"{common['image_ids'][i]}.jpg").is_file()
    )


def write_missing(ids, directory):
    path = Path(directory) / "missing.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{image_id}\n" for image_id in ids), encoding="utf-8")
    return path


def list_missing(cfg, splits, directory):
    common, _, images = candidate_inventory(cfg, splits, retain_built=True)
    ids = missing_ids(common, images, directory)
    path = write_missing(ids, directory)
    for image_id in ids:
        print(image_id, flush=True)
    return {"missing_ids": ids, "missing_file": str(path)}


def letterbox_image(image, size):
    resized, offset = letterbox_geometry(image.size, (size, size))
    canvas = Image.new("RGB", (size, size))
    canvas.paste(image.resize(resized, Image.Resampling.BICUBIC), offset)
    return canvas


def validate_jpeg_quality(quality):
    if quality is not None and (type(quality) is not int or not 1 <= quality <= 100):
        raise ValueError("APSI jpeg_quality must be null or an integer in [1, 100]")


def jpeg_bytes(image, quality):
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality)
        return buffer.getvalue()


def read_candidate(cfg, data, common, index):
    p = cfg["evidence"]["apsi_cache"]
    image_id = common["image_ids"][index]
    directory = p.get("image_dir")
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


def export(cfg, *, split, out, missing_in=None):
    """Export selected banks; 'all' includes every built, permitted split."""
    splits = [] if split == "all" else requested_splits(cfg, split)
    common, _, images = candidate_inventory(cfg, splits, retain_built=split == "all")
    ids = (
        missing_ids(common, images, missing_in)
        if missing_in is not None
        else sorted(common["image_ids"][i] for i in images)
    )
    out = Path(out)
    manifest = write_missing(ids, out)  # Persist the upload inventory before any JPEG.
    p = cfg["evidence"]["apsi_cache"]
    quality = p["jpeg_quality"]
    validate_jpeg_quality(quality)
    if quality is None:
        raise ValueError("export-patch-images requires a non-null APSI jpeg_quality")
    threads = cfg["evidence"]["threads"]
    if type(threads) is not int or threads < 1:
        raise ValueError("evidence.threads must be a positive integer")
    if ids:
        rows = load_jsonl(Path(cfg["evidence"]["final_dir"]) / "images.jsonl")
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
            target = out / f"{image_id}.jpg"
            temporary = target.with_suffix(".jpg.tmp")
            temporary.write_bytes(jpeg_bytes(pixels, quality))
            temporary.replace(target)

        with ThreadPoolExecutor(max_workers=threads) as pool:
            for _ in pool.map(write, ids):
                pass
    print(
        f"Exported {len(ids)} APSI images to {out}; inventory: {manifest}", flush=True
    )
    return {"exported_ids": ids, "missing_file": str(manifest)}
