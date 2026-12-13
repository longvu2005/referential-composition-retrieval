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


def validate_condition_view_rows(views: Tensor, rows: Tensor) -> None:
    """Reject malformed caches/indices without allocating query view copies."""
    if views.ndim != 3 or views.shape[1:] != (3, 768):
        raise ValueError("corrupt condition view cache: expected [Q, 3, 768]")
    if rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("corrupt condition view index: expected integer rows")
    if ((rows < -1) | (rows >= len(views))).any():
        raise ValueError("corrupt condition view index: row outside cache")


def gather_condition_views(views: Tensor, rows: Tensor) -> Tensor:
    """Read query-local views; only -1 denotes an absent public text encoding."""
    validate_condition_view_rows(views, rows)
    valid = rows >= 0
    if valid.all():
        return views[rows]
    selected = views.new_zeros((*rows.shape, *views.shape[1:]))
    selected[valid] = views[rows[valid]]
    return selected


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

        splits = validate_splits(cfg, splits)
        verify_evidence_phases(cfg)
        self.scene_logit_scale = load_phase(cfg, "pretrained")["values"][
            "scene_logit_scale"
        ]
        splits = validate_splits(cfg, splits)
        if splits == ["test"]:
            from rcr.whoweave.features.test_inputs import (
                test_input_config,
                verify_test_features,
            )

            cfg = test_input_config(cfg)
            verify_test_features(cfg)
        ev = cfg["evidence"]
        memberships = ReferenceMembershipPredictions.from_config(cfg)
        self.membership_sha256 = memberships.sha256
        self.cfg = cfg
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
        if any(type(row) is not int for row in self.condition_view_index.values()):
            raise ValueError("corrupt condition view index: expected integer rows")
        validate_condition_view_rows(
            self.condition_views,
            torch.tensor(
                list(self.condition_view_index.values()),
                dtype=torch.long,
                device=device,
            ),
        )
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
        views = load_evidence_artifact(ev["condition_views_path"])["vectors"].float()
        validate_condition_view_rows(views, torch.empty(0, dtype=torch.long))
        if not torch.isfinite(views).all():
            raise ValueError("corrupt condition view cache: non-finite vectors")
        return F.normalize(views, dim=-1)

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
        run = {
            "identity_vectors": ident,
            "sample_ids": list(raw["sample_ids"]),
            "split": raw.get("split", "train"),
        }
        if len(set(run["sample_ids"])) != len(run["sample_ids"]):
            raise ValueError("bank sample_ids must be unique")
        for key in ("case_types", "album_components"):
            if key in raw:
                run[key] = np.array(raw[key])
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
            if key in raw:
                run[key] = raw[key].to(device)
        for key in ("tail_full_positive_mask", "tail_id_positive_mask"):
            if key in raw:
                run[key] = raw[key]
        run["condition_view_rows"] = torch.tensor(
            [self.condition_view_index.get(s, -1) for s in run["sample_ids"]],
            device=device,
            dtype=torch.long,
        )
        validate_condition_view_rows(self.condition_views, run["condition_view_rows"])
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
        # New banks record public S, including empty predicted roles. The fallback
        # is solely for legacy synthetic regression fixtures.
        inferred = 1 + (run["reference_subject_indices"] == 1).any(1).long()
        run["public_subject_counts"] = (
            raw.get("public_subject_counts", inferred).long().to(device)
        )
        run["has_two_subjects"] = run["public_subject_counts"] == 2
        run["candidate_keys"] = [
            (sid, self.image_ids[i])
            for sid, images in zip(
                run["sample_ids"], run["candidate_image_indices"].tolist(), strict=True
            )
            for i in images
        ]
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


SCORING_FIELDS = frozenset(
    {
        "identity_vectors",
        "sample_ids",
        "gallery_image_indices",
        "reference_image_indices",
        "tail_image_indices",
        "correspondence_base_scores",
        "candidate_image_indices",
        "image_features",
        "condition_view_rows",
        "reference_detection_rows",
        "reference_subject_indices",
        "has_two_subjects",
        "public_subject_counts",
        "candidate_keys",
        "candidate_detection_rows",
        "candidate_segments",
        "within_candidate_position",
        "flat_detection_counts",
        "query_detection_offsets",
    }
)


def scoring_run(run):
    """The model interface: only public IDs, predicted membership and tensors."""
    return {k: v for k, v in run.items() if k in SCORING_FIELDS}


def evaluator_run(cfg, ev, run, split):
    """Join labels to predictions by sample_id and canonical gallery image ID.

    TEST banks contain no labels. Only the evaluator calls this, after scoring;
    fitting and normalization consume TRAIN/VAL and never invoke this for TEST.
    """
    if split != "test":
        return run
    from rcr.common.albums import album_components
    from rcr.common.data import load_rcr_data, split_image_ids, split_samples
    from rcr.whoweave.evidence.candidate_bank import candidate_labels

    data = load_rcr_data(
        cfg["data"]["final_dir"], cfg["data"]["image_root"], splits=(split,), cfg=cfg
    )
    samples = {s["sample_id"]: s for s in split_samples(data, split)}
    rows = [samples[sid] for sid in run["sample_ids"]]
    gallery = split_image_ids(data, split)
    positions = {image: i for i, image in enumerate(gallery)}

    def local(indices):
        return torch.tensor(
            [
                [positions[ev.image_ids[i]] for i in row]
                for row in indices.cpu().tolist()
            ],
            dtype=torch.long,
        )

    top = local(run["candidate_image_indices"])
    ranking = torch.cat((top, local(run["tail_image_indices"])), 1)
    labels = candidate_labels(data, rows, gallery, top, ranking)
    return {
        **scoring_run(run),
        **{k: v.to(ev.device) for k, v in labels.items()},
        "case_types": np.array([s["case_type"] for s in rows]),
        "album_components": album_components(rows),
    }


def public_evidence(ev):
    """Give prediction only frozen public tensors, never the label-bank container."""
    from types import SimpleNamespace

    fields = (
        "body",
        "head",
        "head_valid",
        "condition_views",
        "scene_tokens",
        "image_vectors",
        "scene_logit_scale",
        "device",
        "dtype",
        "image_ids",
    )
    return SimpleNamespace(
        **{key: getattr(ev, key) for key in fields if hasattr(ev, key)}
    )
