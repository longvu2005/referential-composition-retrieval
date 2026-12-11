"""Load frozen crops, Subject views and patches into packed coarse Top-K person
tables."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rcr.proposed.evidence import load_bank_split, validate_splits


def _load(path, **options):
    return torch.load(str(path), map_location="cpu", weights_only=False, **options)


class PatchCache:
    """APSI patch cache on a ``grid`` x ``grid`` token lattice.

    ``z`` holds, for every cached image, the rank-R coordinates z_t = P^T u_t of its
    patch tokens; ``slot`` maps a gallery image row to its cache row (-1: none). For
    every detection the relative-position bucket of each token is precomputed: inside
    the box, else one of 4 logarithmic rings x 8 directions around the box (33 buckets).
    """

    def __init__(
        self, path, geometry_path, det_image, grid, device, dtype=torch.float16
    ):
        stored = _load(path)
        z16, self.slot, self.basis = (
            stored["z"],
            stored["slot"].to(device),
            stored["basis"].float().to(device),
        )
        geometry = _load(geometry_path)["geometry"]
        if (len(det_image) and len(self.slot) <= int(det_image.max())) or len(
            geometry
        ) != len(det_image):
            raise ValueError("patch cache or geometry does not match the evidence bank")
        native = int(round(math.sqrt(z16.shape[1])))
        if native % grid:
            raise ValueError(
                f"grid {grid} does not divide the native {native}x{native} lattice"
            )
        f = native // grid
        n, _, r = z16.shape
        pooled = [
            chunk.view(-1, grid, f, grid, f, r)
            .float()
            .mean((2, 4))
            .reshape(-1, grid * grid, r)
            .to(dtype)
            for chunk in z16.split(2048)
        ]
        self.z = torch.cat(pooled).to(
            device
        )  # (images, P, R): mean of f x f patches (linear, so = P^T of pooled u)
        del z16, stored
        centre = (torch.arange(grid, dtype=torch.float32, device=device) + 0.5) * (
            native / grid
        )
        xy = torch.stack((centre.repeat(grid), centre.repeat_interleave(grid)), -1)
        geometry, det_image = geometry.to(device), det_image.to(device)
        self.bucket = torch.zeros(
            len(geometry), grid * grid, dtype=torch.uint8, device=device
        )
        for lo in range(0, len(geometry), 32768):
            box = geometry[lo : lo + 32768]
            centre_box = (box[:, :2] + box[:, 2:]) / 2
            half = ((box[:, 2:] - box[:, :2]) / 2).clamp_min(0.25)
            d = (xy[None] - centre_box[:, None]) / half[
                :, None
            ]  # offset in half-box units
            reach = d.abs().amax(-1)
            ring = torch.log2(reach.clamp_min(1.0)).floor().clamp(0, 3).long()
            sector = (
                ((torch.atan2(d[..., 1], d[..., 0]) + math.pi) * (4 / math.pi))
                .floor()
                .long()
                .clamp(0, 7)
            )
            self.bucket[lo : lo + 32768] = torch.where(
                reach <= 1, torch.zeros_like(ring), 1 + ring * 8 + sector
            ).to(torch.uint8)
        self.tokens = grid * grid


class Evidence:
    """Frozen inputs and packed Top-K evidence per coarse seed and split."""

    def __init__(self, cfg: dict, splits, device: str):
        splits = validate_splits(cfg, splits)
        ev = cfg["evidence"]
        self.device = device
        # GPU tables use fp16 autocast; CPU tables and matmuls use fp32.
        self.dtype = dtype = (
            torch.float16 if str(device).startswith("cuda") else torch.float32
        )
        bank = Path(ev["bank_dir"])
        common = _load(bank / "common.pt")
        crop = _load(ev["crops"])
        valid = common["head_valid"].bool()
        body = F.normalize(crop["body"].float(), dim=-1)
        raw_head = F.normalize(crop["head"].float(), dim=-1)
        head = torch.where(
            valid[:, None], raw_head, body
        )  # no visible head: the body stands in
        self.body, self.head = body.to(dtype).to(device), head.to(dtype).to(device)
        self.head_valid = valid.to(device)
        self.offsets = common["offsets"].long().to(device)
        self.image_ids = list(common["image_ids"])
        if len(set(self.image_ids)) != len(self.image_ids):
            raise ValueError("evidence gallery image_ids must be unique")
        det_image = torch.repeat_interleave(
            torch.arange(len(self.image_ids)), common["offsets"].long().diff()
        )

        self.views = self.load_views(ev).to(device)
        self.text_index = json.loads(Path(ev["views_index"]).read_text())
        self.load_context(cfg, det_image)

        self.runs = {split: [] for split in splits}
        for seed in cfg["rerank"]["coarse_seeds"]:
            weights = _load(str(cfg["rerank"]["coarse_checkpoint"]).format(seed=seed))[
                "identity"
            ]
            ident = [
                F.normalize(F.linear(vectors.float(), weights[name].float()), dim=-1)
                .to(dtype)
                .to(device)
                for name, vectors in (("body", body), ("head", raw_head))
            ]
            for split in splits:
                raw = load_bank_split(cfg, seed, split)
                self.runs[split].append(self._pack(raw, ident))
        # Every coarse seed ranks the same queries in the same order.
        for split in splits:
            ids = [r["sample_ids"] for r in self.runs[split]]
            if any(i != ids[0] for i in ids):
                raise ValueError(f"{split}: coarse seeds disagree on the query order")

    def load_views(self, ev):
        """Subject views and sentence; subclasses can replace the view table."""
        return F.normalize(_load(ev["views"])["vectors"].float(), dim=-1)

    def load_context(self, cfg, det_image):
        """Load APSI patches and geometry; alternative contexts replace this hook."""
        ev = cfg["evidence"]
        self.patches = PatchCache(
            ev["patches"],
            ev["geometry"],
            det_image,
            cfg["rerank"]["model"]["apsi"]["grid"],
            self.device,
            dtype=self.dtype,
        )
        if len(self.patches.slot) != len(self.image_ids):
            raise ValueError(
                "patch cache gallery length differs from the evidence bank"
            )

    @classmethod
    def context_files(cls, cfg):
        """Additional frozen inputs included in checkpoint provenance."""
        return {key: cfg["evidence"][key] for key in ("patches", "geometry")}

    def _pack(self, raw: dict, ident) -> dict:
        device = self.device
        run = {"ident": ident, "sample_ids": list(raw["sample_ids"])}
        if len(set(run["sample_ids"])) != len(run["sample_ids"]):
            raise ValueError("bank sample_ids must be unique")
        run["cases"] = np.array(raw["cases"])
        run["albums"] = np.array(raw["albums"])
        for key in ("gallery", "query", "tail_cand"):
            if key in raw:
                run[key] = raw[key]
        run["base"] = raw["base"].float().to(device)
        run["cand"] = raw["cand"].long().to(device)
        count = raw["count"].long()
        run["image"] = torch.cat(
            (raw["components"].float(), count.float().log1p()[..., None]), -1
        ).to(device)
        for key in ("full", "same", "total"):
            run[key] = raw[key].to(device)
        for key in ("tail_full", "tail_same"):
            if key in raw:
                run[key] = raw[key]
        run["text"] = torch.tensor(
            [self.text_index.get(s, -1) for s in run["sample_ids"]], device=device
        )
        refs = raw["refs_all"].long()  # every grounded reference person (no cap)
        run["refs"] = refs.to(device)
        run["subject"] = (
            raw["ref_subject_all"].long().to(device).masked_fill(run["refs"] < 0, -1)
        )
        run["two"] = (run["subject"] == 0).any(1) & (run["subject"] == 1).any(1)
        queries, m = count.shape
        flat = count.flatten()
        seg = torch.repeat_interleave(
            torch.arange(queries * m), flat
        )  # (q * m + c) of each candidate person
        start = torch.cumsum(flat, 0) - flat
        position = torch.arange(len(seg)) - start[seg]
        offsets = self.offsets.cpu()
        run["rows"] = (
            offsets[raw["cand"].long().flatten()][seg].add(position).int().to(device)
        )
        run["seg"] = seg.int().to(device)
        run["position"] = position.short().to(device)
        run["seg_count"] = flat.short().to(device)
        run["q_ptr"] = torch.cat(
            (torch.zeros(1, dtype=torch.long), torch.cumsum(count.sum(1), 0))
        ).to(device)
        return run
