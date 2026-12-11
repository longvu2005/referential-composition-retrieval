"""Frozen D+A4 pipeline on canonical TRAIN with predicted grounding, from memory.

TRAIN reference ROIs and Subject-description tokens are not cached on this
server and the disk is nearly full, so both are computed in memory:
  * letterboxed reference images arrive losslessly as tar streams on FIFOs,
    pass the frozen SigLIP 2 vision tower, and the production ``scene_regions``
    builds the same scene/ROI evidence the scene cache would hold;
  * Subject-description tokens are encoded with the production text path.
The production ranking then runs with its own grounding (selector and
SubjectGrounding) on album-wise gallery parts. The compact result of every
checkpoint is written to stdout as one torch file; logs go to stderr.

Usage: capture_train_grounded.py --config ... --final-dir ... --detection-cache ...
       --crop-cache ... --scene-cache ... --native-text-cache ... --reuse-native ...
       --checkpoints seed-0/best.pt seed-21/best.pt --fifos f0 f1 ... [--groups 3]
"""

import argparse
import io
import queue
import sys
import tarfile
import threading
from collections import OrderedDict
from pathlib import Path

REAL_STDOUT = sys.stdout.buffer
sys.stdout = sys.stderr

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from rcr.common.config import load_config  # noqa: E402
from rcr.common.data import (  # noqa: E402
    load_rcr_data,
    split_image_ids,
    split_inputs,
    split_samples,
)
from rcr.common.runtime import configure_determinism  # noqa: E402
from rcr.proposed.cache.build import cache_paths  # noqa: E402
from rcr.proposed.cache.scene import scene_regions  # noqa: E402
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options  # noqa: E402
from rcr.proposed.conditions import query_prompts  # noqa: E402
from rcr.proposed.nn import encoders as E  # noqa: E402
from rcr.proposed.nn.model import RCRModel  # noqa: E402
from rcr.proposed.ranking import retrieve_rankings  # noqa: E402
from rcr.proposed.retrieve import load_checkpoint  # noqa: E402
from scripts.experiments.context_reasoner.baseline import native_prompts  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from capture_train import album_groups  # noqa: E402

KEEP = (
    "coarse_topm",
    "components",
    "base_scores",
    "coverage",
    "matched_identity",
    "complete_support",
    "confidence",
    "context_support",
    "context_readout",
    "h_bound",
    "h_unbound",
    "final_scores",
)


def receive(fifos, cache, device):
    """Scene/ROI evidence of every received reference image, keyed by image index."""
    from transformers import AutoImageProcessor, SiglipVisionModel

    cfg = cache.scene.encoder_metadata["image_encoder"]
    processor = AutoImageProcessor.from_pretrained(
        cfg["model"], revision=cfg["revision"], use_fast=False
    )
    encoder = (
        E.ImageEncoder(
            SiglipVisionModel.from_pretrained(cfg["model"], revision=cfg["revision"])
        )
        .to(device)
        .eval()
    )
    items = queue.Queue(maxsize=128)

    def reader(path):
        with open(path, "rb") as handle, tarfile.open(fileobj=handle, mode="r|") as tar:
            for member in tar:
                items.put(
                    (int(member.name.split(".")[0]), tar.extractfile(member).read())
                )
        items.put(None)

    for path in fifos:
        threading.Thread(target=reader, args=(path,), daemon=True).start()
    memory, pending, open_streams = {}, [], len(fifos)

    def flush():
        if not pending:
            return
        images = [Image.open(io.BytesIO(data)).convert("RGB") for _, data in pending]
        pixels = processor(images=images, do_resize=False, return_tensors="pt")[
            "pixel_values"
        ]
        patches, _, hw = encoder(pixels.to(device))
        for (index, _), patch in zip(pending, patches.float().cpu()):
            row = scene_regions(patch, cache.detections.load_geometry(index))
            for key in ("roi", "scene"):
                row[key] = row[key].to(cache.scene.dtype)
            memory[index] = row
        pending.clear()
        if len(memory) % 512 < 16:
            print("reference scenes", len(memory), flush=True)

    while open_streams:
        item = items.get()
        if item is None:
            open_streams -= 1
            continue
        pending.append(item)
        if len(pending) == 16:
            flush()
    flush()
    return memory


def memory_tokens(samples, device):
    """In-memory QueryTextCache holding the selection texts of ``samples``."""
    from transformers import AutoTokenizer, SiglipTextModel

    tokenizer = AutoTokenizer.from_pretrained(
        E.SIGLIP_MODEL, revision=E.SIGLIP_REVISION
    )
    encoder = E.TextEncoder(
        SiglipTextModel.from_pretrained(E.SIGLIP_MODEL, revision=E.SIGLIP_REVISION)
    ).to(device)
    cache = object.__new__(E.QueryTextCache)
    cache.root, cache.dim, cache.dtype = None, 768, torch.float16
    cache.signature = {
        "policy": E.TEXT_POLICY,
        "dim": 768,
        "dtype": "float16",
        "cache_id": "memory",
    }
    cache.keys, cache.limit, cache.bytes, cache.rows = set(), 1 << 60, 0, OrderedDict()
    texts = list(dict.fromkeys(t for s in samples for t in E.QueryTextCache._texts(s)))
    for start in range(0, len(texts), 64):
        batch = texts[start : start + 64]
        rows = E._encode_text_rows(tokenizer, encoder, batch, device)
        for text, (tokens, offsets) in zip(batch, rows):
            key = E._text_key(text)
            cache.rows[key] = {
                "key": key,
                "signature": cache.signature,
                "tokens": tokens.to(torch.float16),
                "offsets": offsets,
            }
            cache.keys.add(key)
    print("selection texts", len(texts), flush=True)
    return cache


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "final-dir",
        "detection-cache",
        "crop-cache",
        "scene-cache",
        "native-text-cache",
        "reuse-native",
        "config",
    ):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--fifos", nargs="+", required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--chunk", type=int, default=400)
    cli.add_argument("--groups", type=int, default=3)
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--available-only", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    device = torch.device(args.device)
    cfg = load_config(args.config)
    cfg["split"] = "train"
    cfg["runtime"] = {"device": str(device), "deterministic": True}
    for key in (
        "final_dir",
        "detection_cache",
        "crop_cache",
        "scene_cache",
        "native_text_cache",
    ):
        cfg["data"][key] = str(getattr(args, key))
    cache_paths(cfg)
    data = load_rcr_data(args.final_dir)
    public = split_inputs(data, "train")
    labels = {row["sample_id"]: row for row in split_samples(data, "train")}
    cache = GalleryCache(**gallery_cache_options(cfg))
    cache.validate_gallery(data.gallery_ids)
    memory = receive(args.fifos, cache, device)
    # Parity with the stored VAL reference shards that came along as a check.
    worst = 0.0
    for index, row in memory.items():
        path = Path(args.scene_cache) / "features" / f"{index}.pt"
        if path.is_file():
            stored = torch.load(str(path), map_location="cpu", weights_only=True)
            for key in ("roi", "scene"):
                worst = max(
                    worst, float((stored[key].float() - row[key].float()).abs().max())
                )
    print(
        f"parity with stored reference shards: max abs difference {worst:.5f}",
        flush=True,
    )
    stored_loader = cache.scene._load_item
    cache.scene._load_item = lambda index: (
        memory[index] if index in memory else stored_loader(index)
    )
    if args.available_only:  # smoke runs: keep the queries whose reference arrived
        public = [row for row in public if cache.by_id[row["query_image_id"]] in memory]
    if args.limit:
        public = public[: args.limit]
    needed = {cache.by_id[row["query_image_id"]] for row in public}
    if not needed <= memory.keys():
        raise ValueError(
            f"{len(needed - memory.keys())} TRAIN references were not received"
        )
    tokens = memory_tokens(public, device)
    texts = [text for row in public for text in query_prompts(row)]
    prompts = native_prompts(args, texts, device)
    gallery_ids = split_image_ids(data, "train")
    position = {image: k for k, image in enumerate(gallery_ids)}
    image_part, query_part, load = album_groups(
        [labels[row["sample_id"]] for row in public], gallery_ids, args.groups
    )
    print("gallery parts", load, flush=True)
    results = {}
    for path in args.checkpoints:
        checkpoint, digest = load_checkpoint(path)
        model = RCRModel.from_checkpoint(checkpoint, device)
        parts = {key: [] for key in KEEP}
        members, matched, minimum, eligible, routes, order = [], [], [], [], [], []
        subjects = max(len(row["subjects"]) for row in public)
        for group in range(args.groups):
            sub_gallery = [g for g, k in zip(gallery_ids, image_part) if k == group]
            to_global = torch.tensor([position[g] for g in sub_gallery])
            chosen = [k for k, g in enumerate(query_part) if g == group]
            for start in range(0, len(chosen), args.chunk):
                index = chosen[start : start + args.chunk]
                batch = [public[k] for k in index]
                rows = []
                out = retrieve_rankings(
                    batch,
                    cache,
                    model,
                    prompts,
                    tokens,
                    device,
                    gallery_ids=sub_gallery,
                    description=f"train part {group} {start}",
                    settings=cfg["retrieval"],
                    collect=rows,
                )
                out["coarse_topm"] = to_global[out["coarse_topm"].long()].int()
                for key in KEEP:
                    parts[key].append(out[key].cpu())
                member = out["membership"]
                member = torch.nn.functional.pad(
                    member, (0, 0, 0, subjects - member.shape[1])
                )
                owner = member.gt(0).any(1)
                width = max(1, int(owner.sum(1).max()))
                keep = owner.float().argsort(dim=1, descending=True, stable=True)[
                    :, :width
                ]
                mask = owner.gather(1, keep)
                members.append(
                    member.gather(2, keep[:, None].expand(-1, subjects, -1))
                    * mask[:, None]
                )
                link = out["matched_indices"].gather(
                    2, keep[:, None].expand(-1, out["matched_indices"].shape[1], -1)
                )
                matched.append(link.masked_fill(~mask[:, None], -1).to(torch.int16))
                minimum.append(torch.stack([row["minimum"] for row in rows]).cpu())
                eligible += [bool(row["eligible"]) for row in rows]
                routes += list(out["routes"])
                order.extend(index)
                print(
                    path.parent.name,
                    "part",
                    group,
                    "done",
                    start + len(batch),
                    "of",
                    len(chosen),
                    flush=True,
                )
        width = max(m.shape[-1] for m in members)
        result = {key: torch.cat(value) for key, value in parts.items()}
        result.update(
            sample_ids=[public[k]["sample_id"] for k in order],
            gallery_ids=list(gallery_ids),
            membership=torch.cat(
                [torch.nn.functional.pad(m, (0, width - m.shape[-1])) for m in members]
            ),
            matched_indices=torch.cat(
                [
                    torch.nn.functional.pad(m, (0, width - m.shape[-1]), value=-1)
                    for m in matched
                ]
            ),
            minimum_similarity=torch.cat(minimum),
            selector_eligible=torch.tensor(eligible),
            routes=routes,
            score_config={"recipe": model.recipe, "calibration": model.calibration},
            checkpoint_sha256=digest,
            ownership="predicted (production selector and SubjectGrounding)",
            gallery_parts=args.groups,
        )
        results[path.parent.name] = result
        print(
            {k: tuple(v.shape) for k, v in result.items() if hasattr(v, "shape")},
            flush=True,
        )
    buffer = io.BytesIO()
    torch.save(results, buffer)
    REAL_STDOUT.write(buffer.getvalue())
    REAL_STDOUT.flush()
    print("wrote", buffer.tell(), "bytes to stdout", flush=True)


if __name__ == "__main__":
    main()
