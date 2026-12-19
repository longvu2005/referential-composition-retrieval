"""Load frozen crops, shared sentences and patches into packed coarse Top-K person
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
from rcr.whoweave import PUBLIC_TEXT_POLICY
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
from rcr.whoweave.evidence import (
    load_candidate_bank_split,
    load_crop_vectors,
    load_evidence_artifact,
    validate_bank_features,
    validate_splits,
)


def _load(path, **options):
    return torch.load(str(path), map_location="cpu", weights_only=False, **options)


def validate_condition_sentence_rows(views: Tensor, rows: Tensor) -> None:
    """Reject malformed caches/indices without allocating query view copies."""
    if views.ndim != 2 or views.shape[1] != 768:
        raise ValueError("corrupt condition sentence cache: expected [Q, 768]")
    if rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("corrupt condition sentence index: expected integer rows")
    if ((rows < -1) | (rows >= len(views))).any():
        raise ValueError("corrupt condition sentence index: row outside cache")


def gather_condition_sentences(views: Tensor, rows: Tensor) -> Tensor:
    """Read query-local sentences; only -1 denotes an absent public text encoding."""
    validate_condition_sentence_rows(views, rows)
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
        if stored.get("text_policy") != PUBLIC_TEXT_POLICY:
            raise ValueError(
                "scene tokens: incompatible text policy; reproject with new U"
            )
        self.seed = stored.get("seed")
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

    def __init__(
        self, cfg: dict, splits, device: str, *, load_reader=True, load_position=True
    ):
        from rcr.whoweave.evidence.fitted import verify_evidence_phases

        device = str(device)
        splits = validate_splits(cfg, splits)
        phases = verify_evidence_phases(cfg)
        self.scene_logit_scale = phases["pretrained"]["values"]["scene_logit_scale"]
        self.fitted_basis = phases["scene-basis"]["values"]["basis"]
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
        box = common["boxes"].float().to(device)
        self.people = torch.cat(
            ((box[:, :2] + box[:, 2:]) / 2, (box[:, 2:] - box[:, :2]).clamp_min(1)), 1
        )
        self.head_valid = valid.to(device)
        self.offsets = common["offsets"].long().to(device)
        self.image_ids = list(common["image_ids"])
        if len(set(self.image_ids)) != len(self.image_ids):
            raise ValueError("evidence gallery image_ids must be unique")
        det_image = torch.repeat_interleave(
            torch.arange(len(self.image_ids)), common["offsets"].long().diff()
        )

        self.pipeline_seed = active_seeds(cfg)[0]
        from rcr.whoweave.evidence.condition_sentences import load_sentences

        vectors, index = load_sentences(cfg)
        memberships.check_evidence(index, "condition sentence index")
        self.condition_sentences = F.normalize(vectors.float(), dim=-1).to(device)
        self.condition_sentence_index = index["sample_to_encoding_row"]
        self.load_context(cfg, det_image)
        self.banks: dict[str, list[dict]] = {split: [] for split in splits}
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
        if load_reader:
            from rcr.whoweave.reader.views import attach_views

            attach_views(cfg, self)
            if load_position:
                from rcr.whoweave.rerank.position import attach_position

                attach_position(cfg, self)

    def load_context(self, cfg: dict, det_image: Tensor) -> None:
        """Load APSI patches and geometry; alternative contexts replace this hook."""
        ev = cfg["evidence"]
        self.scene_tokens = SceneTokenCache(
            ev["scene_tokens_path"],
            ev["detection_patch_boxes_path"],
            det_image,
            cfg["rerank"]["model"]["apsi"]["grid_size"],
            self.device,
            dtype=self.dtype,
        )
        if self.scene_tokens.seed != self.pipeline_seed:
            raise ValueError("reranker scene basis seed differs")
        if not torch.equal(self.scene_tokens.basis.cpu(), self.fitted_basis):
            raise ValueError("scene projection differs from fitted TRAIN basis")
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
        validate_bank_features(raw)
        ids = raw["candidate_image_indices"].long()
        run["candidate_image_indices"] = ids.to(device)
        count = raw["candidate_detection_counts"].long()
        offsets = self.offsets.cpu()
        if (
            (ids < 0).any()
            or (ids >= len(offsets) - 1).any()
            or not torch.equal(count, offsets.diff()[ids])
        ):
            raise ValueError("candidate counts must match valid gallery detections")
        run["image_features"] = raw["image_features"].to(device)
        if "initial_z_id" in raw:
            identity = raw["initial_z_id"]
            if (
                identity.shape != ids.shape
                or identity.dtype != torch.float32
                or not torch.isfinite(identity).all()
            ):
                raise ValueError("invalid gallery-normalized initial_z_id")
            run["initial_z_id"] = identity.to(device)
        for key in ("full_positive_mask", "id_positive_mask", "num_full_positives"):
            if key in raw:
                run[key] = raw[key].to(device)
        for key in ("tail_full_positive_mask", "tail_id_positive_mask"):
            if key in raw:
                run[key] = raw[key]
        run["condition_sentence_rows"] = torch.tensor(
            [self.condition_sentence_index.get(s, -1) for s in run["sample_ids"]],
            device=device,
            dtype=torch.long,
        )
        validate_condition_sentence_rows(
            self.condition_sentences, run["condition_sentence_rows"]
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
        counts = raw.get("public_subject_counts")
        if (
            not isinstance(counts, torch.Tensor)
            or counts.shape != (len(ids),)
            or not ((counts == 1) | (counts == 2)).all()
        ):
            raise ValueError("expected one or two public Subjects per query")
        run["public_subject_counts"] = counts.long().to(device)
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
        run["candidate_detection_rows"] = (
            offsets[ids.flatten()][seg].add(position).int().to(device)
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
        "candidate_image_indices",
        "image_features",
        "initial_z_id",
        "condition_sentence_rows",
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
        "condition_sentences",
        "scene_tokens",
        "image_vectors",
        "scene_logit_scale",
        "device",
        "dtype",
        "image_ids",
        "condition_views",
        "position_state",
        "people",
    )
    return SimpleNamespace(
        **{key: getattr(ev, key) for key in fields if hasattr(ev, key)}
    )
