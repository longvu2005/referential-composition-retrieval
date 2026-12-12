"""ReferenceSetGrounder M: one validated prediction reader and SHA binding for all
stages.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from rcr.whoweave.features.store import GalleryCache


@dataclass
class ReferenceMembership:
    """Decoded binary membership [S, K] and evidence for pair confidence."""

    membership: torch.Tensor
    status: str
    confidence_eligible: bool
    membership_posterior: float | None = None


@dataclass
class ReferenceMembershipPredictions:
    """Frozen train-grounding output: album-OOF TRAIN, full-TRAIN VAL/TEST."""

    rows: dict
    sha256: str
    seed: int | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> ReferenceMembershipPredictions:
        """Load and validate the single configured ReferenceSetGrounder artifact."""
        path = Path(cfg["grounding"]["predictions_path"])
        if not path.is_file():
            raise FileNotFoundError(
                f"{path}: membership file missing; run train-grounding before train"
            )
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            sidecar = path.with_name(path.name + ".provenance.json")
            if sidecar.exists():
                import json

                if json.loads(sidecar.read_text()).get("artifact_sha256") != digest:
                    raise ValueError("membership bytes differ from recorded provenance")
            handle.seek(0)
            record = torch.load(handle, map_location="cpu", weights_only=True)
            if (
                not isinstance(record, dict)
                or record.get("format") != "whoweave-reference-memberships-2"
            ):
                raise ValueError(
                    f"{path}: unsupported membership format; "
                    "rebuild with the current code"
                )
            rows = record["predictions"]
        if not isinstance(rows, dict):
            raise ValueError(f"{path}: invalid membership file; run train-grounding")
        from rcr.common.protocol import pipeline_seed

        seed = pipeline_seed(cfg)
        if record.get("seed") != seed:
            raise ValueError("membership uses a different pipeline seed")
        predictions = cls(rows, digest, seed)
        if cfg["evidence"]["allow_test"] or cfg["rerank"]["evaluate"]["allow_test"]:
            predictions.test_extension(cfg)
        for sid in rows:
            predictions.member_sets(sid)
        return predictions

    def test_extension(self, cfg):
        from rcr.common.io import sha256_file
        from rcr.common.protocol import test_gate_record

        test_gate_record()
        root = Path(cfg["grounding"]["predictions_path"]).parent
        path = root / "reference-memberships-test.pt"
        if not path.exists():
            return
        record = torch.load(path, weights_only=True, map_location="cpu")
        if (
            record.get("format") != "whoweave-reference-memberships-2"
            or record.get("seed") != self.seed
            or record.get("parent_sha256") != self.sha256
            or record.get("checkpoint_sha256")
            != sha256_file(root / "reference-grounder.pt")
        ):
            raise ValueError("TEST membership extension provenance differs")
        if self.rows.keys() & record["predictions"].keys():
            raise ValueError("TEST membership cannot replace TRAIN/VAL rows")
        self.rows.update(record["predictions"])

    def member_sets(
        self, sid: str, *, subjects: int | None = None, detections: int | None = None
    ) -> tuple[list, list]:
        """Validate exclusive slots and posteriors; optionally bind S and K."""
        if sid not in self.rows:
            raise ValueError(
                f"{sid}: membership sample_id missing; run train-grounding "
                "with the required grounding.predict_splits"
            )
        row = self.rows[sid]
        if not isinstance(row, dict):
            raise ValueError(f"{sid}: invalid membership row; run train-grounding")
        chosen = row.get("member_detection_indices")
        if not isinstance(chosen, (list, tuple)) or (
            subjects is not None and len(chosen) != subjects
        ):
            raise ValueError(f"{sid}: Subject count differs; run train-grounding")
        seen = set()
        for slots in chosen:
            if (
                not isinstance(slots, (list, tuple))
                or any(
                    type(k) is not int
                    or k < 0
                    or (detections is not None and k >= detections)
                    or k in seen
                    for k in slots
                )
                or len(set(slots)) != len(slots)
            ):
                raise ValueError(
                    f"{sid}: invalid or overlapping member slots; run train-grounding"
                )
            seen.update(slots)
        probabilities = row.get("member_probabilities")
        if (
            not isinstance(probabilities, (list, tuple))
            or len(probabilities) != len(chosen)
            or any(
                not isinstance(p, (list, tuple))
                or len(p) != len(slots)
                or any(
                    type(v) not in (int, float)
                    or not math.isfinite(v)
                    or not 0 <= v <= 1
                    for v in p
                )
                for p, slots in zip(probabilities, chosen, strict=True)
            )
        ):
            raise ValueError(
                f"{sid}: invalid membership probabilities; run train-grounding"
            )
        return chosen, probabilities

    def check_checkpoint(self, checkpoint: dict) -> None:
        """Bind the prediction SHA to coarse training and provenance records."""
        from rcr.whoweave.coarse.contracts import (
            COARSE_ARCHITECTURE_ID,
            COARSE_CHECKPOINT_FORMAT,
        )

        if (
            checkpoint.get("checkpoint_format") != COARSE_CHECKPOINT_FORMAT
            or checkpoint.get("architecture_version") != COARSE_ARCHITECTURE_ID
        ):
            raise ValueError(
                "unsupported coarse checkpoint format; rebuild with the current code"
            )
        if self.seed is not None and checkpoint.get("seed") != self.seed:
            raise ValueError("coarse checkpoint uses a different pipeline seed")
        for key in ("training", "provenance"):
            if checkpoint[key].get("membership_sha256") != self.sha256:
                raise ValueError(
                    "coarse checkpoint membership sha256 differs from "
                    "grounding.predictions_path; retrain coarse after train-grounding"
                )

    def check_evidence(self, record: dict, label: str) -> None:
        """Refuse banks/views built from a different or unrecorded membership."""
        if record.get("format") != "whoweave-frozen-evidence-2":
            raise ValueError(
                f"{label}: unsupported evidence format; rebuild with the current code"
            )
        if self.seed is not None and record.get("seed") != self.seed:
            raise ValueError(f"{label}: evidence uses a different pipeline seed")
        if record.get("membership_sha256") != self.sha256:
            raise ValueError(
                f"{label}: evidence membership SHA differs from "
                "grounding.predictions_path; "
                "use fresh evidence paths and run bash scripts/whoweave.bash train"
            )


def load_reference_membership(
    samples: list[dict],
    cache: GalleryCache,
    predictions: ReferenceMembershipPredictions,
) -> list[ReferenceMembership]:
    """Materialize binary M [S, K] from validated frozen member sets."""
    result = []
    for sample in samples:
        S = len(sample["subjects"])
        K = int(cache.counts[cache.by_id[sample["query_image_id"]]])
        chosen, probabilities = predictions.member_sets(
            sample["sample_id"], subjects=S, detections=K
        )
        matrix = torch.zeros(S, K, dtype=torch.float32)
        for subject, slots in enumerate(chosen):
            matrix[subject, slots] = 1.0
        confidence_eligible = (
            S == 2 and K > 0 and all(len(slots) == 1 for slots in chosen)
        )
        confidence = (
            math.prod(p[0] for p in probabilities) if confidence_eligible else None
        )
        result.append(
            ReferenceMembership(
                matrix,
                "reference_membership" if K else "no-detections",
                confidence_eligible,
                confidence,
            )
        )
    return result
