"""Load frozen crops, Subject views and patches into packed coarse Top-K person
tables."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from rcr.common.io import sha256_file
from rcr.common.protocol import active_seeds
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
from rcr.whoweave.evidence import (
    load_candidate_bank_split,
    load_condition_index,
    load_crop_vectors,
    load_evidence_artifact,
    validate_splits,
)


def _load(path, **options):
    return torch.load(str(path), map_location="cpu", weights_only=False, **options)


class SceneTokenCache:
    """APSI patch cache on a pooled grid token lattice.

    ``coordinates`` holds, for every cached image, the rank-R coordinates z_t = P^T
    u_t of its
    patch tokens; ``image_to_row`` maps a gallery image row to its cache row (-1:
    none). For
    every detection the relative-position bucket of each token is precomputed:
    inside
    the box, else one of 4 logarithmic rings x 8 directions around the box (33
    buckets).

    """

    def __init__(
        self, path, geometry_path, det_image, grid, device, dtype=torch.float16
    ):
        stored = load_evidence_artifact(path)
        z16, self.image_to_row, self.basis = (
            stored["coordinates"],
            stored["image_to_row"].to(device),
            stored["basis"].float().to(device),
        )
        geometry = load_evidence_artifact(geometry_path)["detection_patch_boxes"]
        if (len(det_image) and len(self.image_to_row) <= int(det_image.max())) or len(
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
        self.coordinates = torch.cat(pooled).to(
            device
        )  # (images, P, R): mean of f x f patches (linear, so = P^T of pooled u)
        del z16, stored
        centre = (torch.arange(grid, dtype=torch.float32, device=device) + 0.5) * (
            native / grid
        )
        xy = torch.stack((centre.repeat(grid), centre.repeat_interleave(grid)), -1)
        geometry, det_image = geometry.to(device), det_image.to(device)
        self.position_buckets = torch.zeros(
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
            self.position_buckets[lo : lo + 32768] = torch.where(
                reach <= 1, torch.zeros_like(ring), 1 + ring * 8 + sector
            ).to(torch.uint8)
        self.token_count = grid * grid


class RerankerEvidence:
    """Frozen inputs and packed Top-K evidence per coarse seed and split."""

    def __init__(self, cfg: dict, splits, device: str):
        from rcr.whoweave.fitted import load_phase, verify_evidence_phases

        verify_evidence_phases(cfg)
        self.scene_logit_scale = load_phase(cfg, "pretrained")["values"][
            "scene_logit_scale"
        ]
        splits = validate_splits(cfg, splits)
        ev = cfg["evidence"]
        memberships = ReferenceMembershipPredictions.from_config(cfg)
        self.membership_sha256 = memberships.sha256
        self.device = device
        # GPU tables use fp16 autocast; CPU tables and matmuls use fp32.
        self.dtype = dtype = (
            torch.float16 if str(device).startswith("cuda") else torch.float32
        )
        bank = Path(ev["candidate_bank_dir"])
        common = load_evidence_artifact(bank / "gallery-geometry.pt")
        crop = load_crop_vectors(cfg)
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

        self.pipeline_seed = active_seeds(cfg)[0]
        self.condition_views = self.load_views(ev).to(device)
        self.condition_view_index = load_condition_index(
            ev["condition_view_index_path"]
        )
        memberships.check_evidence(self.condition_view_index, "Subject views index")
        self.condition_view_index = self.condition_view_index["sample_to_encoding_row"]
        self.load_context(cfg, det_image)

        self.banks = {split: [] for split in splits}
        for seed in active_seeds(cfg):
            checkpoint_path = str(cfg["evidence"]["coarse_checkpoint_template"]).format(
                seed=seed
            )
            checkpoint = _load(checkpoint_path)
            memberships.check_checkpoint(checkpoint)
            if checkpoint.get("seed") != seed:
                raise ValueError("reranker upstream coarse seed differs")
            weights = checkpoint["identity_projections"]
            checkpoint_sha = sha256_file(checkpoint_path)
            ident = [
                F.normalize(F.linear(vectors.float(), weights[name].float()), dim=-1)
                .to(dtype)
                .to(device)
                for name, vectors in (("body", body), ("head", raw_head))
            ]
            for split in splits:
                raw = load_candidate_bank_split(cfg, seed, split)
                memberships.check_evidence(raw, f"bank {seed}/{split}")
                if raw.get("coarse_checkpoint_sha256") != checkpoint_sha:
                    raise ValueError(
                        f"bank {seed}/{split}: coarse checkpoint SHA differs; "
                        "use fresh evidence paths and run bash scripts/whoweave.bash "
                        "train"
                    )
                self.banks[split].append(self._pack(raw, ident))

    def load_views(self, ev: dict) -> Tensor:
        """Subject views and sentence; subclasses can replace the view table."""
        return F.normalize(
            load_evidence_artifact(ev["condition_views_path"])["vectors"].float(),
            dim=-1,
        )

    def load_context(self, cfg: dict, det_image: Tensor) -> None:
        """Load APSI patches and geometry; alternative contexts replace this hook."""
        ev = cfg["evidence"]
        if (
            load_evidence_artifact(ev["scene_tokens_path"]).get("seed")
            != self.pipeline_seed
        ):
            raise ValueError("reranker scene basis seed differs")
        self.scene_tokens = SceneTokenCache(
            ev["scene_tokens_path"],
            ev["detection_patch_boxes_path"],
            det_image,
            cfg["rerank"]["model"]["apsi"]["grid_size"],
            self.device,
            dtype=self.dtype,
        )
        if len(self.scene_tokens.image_to_row) != len(self.image_ids):
            raise ValueError(
                "patch cache gallery length differs from the evidence bank"
            )

    @classmethod
    def context_files(cls, cfg: dict) -> dict[str, str]:
        """Additional frozen inputs included in checkpoint provenance."""
        return {
            key: cfg["evidence"][key + "_path"]
            for key in ("scene_tokens", "detection_patch_boxes")
        }

    def _pack(self, raw: dict, ident) -> dict:
        device = self.device
        run = {"identity_vectors": ident, "sample_ids": list(raw["sample_ids"])}
        if len(set(run["sample_ids"])) != len(run["sample_ids"]):
            raise ValueError("bank sample_ids must be unique")
        run["case_types"] = np.array(raw["case_types"])
        run["album_components"] = np.array(raw["album_components"])
        for key in (
            "gallery_image_indices",
            "reference_image_indices",
            "tail_image_indices",
        ):
            if key in raw:
                run[key] = raw[key]
        run["correspondence_base_scores"] = (
            raw["correspondence_base_scores"].float().to(device)
        )
        run["candidate_image_indices"] = (
            raw["candidate_image_indices"].long().to(device)
        )
        count = raw["candidate_detection_counts"].long()
        run["image_features"] = torch.cat(
            (
                raw["correspondence_components"].float(),
                count.float().log1p()[..., None],
            ),
            -1,
        ).to(device)
        for key in ("full_positive_mask", "id_positive_mask", "num_full_positives"):
            run[key] = raw[key].to(device)
        for key in ("tail_full_positive_mask", "tail_id_positive_mask"):
            if key in raw:
                run[key] = raw[key]
        run["condition_view_rows"] = torch.tensor(
            [self.condition_view_index.get(s, -1) for s in run["sample_ids"]],
            device=device,
        )
        refs = raw[
            "reference_detection_rows"
        ].long()  # every grounded reference person (no cap)
        run["reference_detection_rows"] = refs.to(device)
        run["reference_subject_indices"] = (
            raw["reference_subject_indices"]
            .long()
            .to(device)
            .masked_fill(run["reference_detection_rows"] < 0, -1)
        )
        run["has_two_subjects"] = (run["reference_subject_indices"] == 0).any(1) & (
            run["reference_subject_indices"] == 1
        ).any(1)
        queries, m = count.shape
        flat = count.flatten()
        seg = torch.repeat_interleave(
            torch.arange(queries * m), flat
        )  # (q * m + c) of each candidate person
        start = torch.cumsum(flat, 0) - flat
        position = torch.arange(len(seg)) - start[seg]
        offsets = self.offsets.cpu()
        run["candidate_detection_rows"] = (
            offsets[raw["candidate_image_indices"].long().flatten()][seg]
            .add(position)
            .int()
            .to(device)
        )
        run["candidate_segments"] = seg.int().to(device)
        run["within_candidate_position"] = position.short().to(device)
        run["flat_detection_counts"] = flat.short().to(device)
        run["query_detection_offsets"] = torch.cat(
            (torch.zeros(1, dtype=torch.long), torch.cumsum(count.sum(1), 0))
        ).to(device)
        return run
