"""Test whole-image sentence similarity in place of person-anchored APSI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module

from rcr.whoweave.ablation.without_apsi import CropRerankerEvidence, WithoutApsi
from rcr.whoweave.rerank.evidence import _load, gather_condition_sentences
from rcr.whoweave.rerank.model import ResidualFusion

if TYPE_CHECKING:
    from rcr.whoweave.rerank.evidence import RerankerEvidence


class ImageVectorEvidence(CropRerankerEvidence):
    def load_context(self, cfg: dict, det_image: Tensor) -> None:
        """Load the frozen context required by this model replacement."""
        stored = _load(cfg["evidence"]["image_vectors_path"])
        if list(stored["image_ids"]) != self.image_ids:
            raise ValueError("scene vectors are not in the evidence bank's image order")
        self.image_vectors = (
            F.normalize(stored["global_features"].float(), dim=-1)
            .to(self.dtype)
            .to(self.device)
        )

    @classmethod
    def context_files(cls, cfg: dict) -> dict[str, str]:
        """Frozen context files included in this ablation checkpoint fingerprint."""
        return {"image_vectors": cfg["evidence"]["image_vectors_path"]}


class ImageSentenceFusion(ResidualFusion):
    extra_inputs = 1

    def inputs(
        self, z: Tensor, ev: RerankerEvidence, run: dict, pick: Tensor, stats: dict
    ) -> list[Tensor]:
        """Pooled person and image channels consumed by rho."""
        text = run["condition_sentence_rows"][pick]
        sentence = gather_condition_sentences(ev.condition_sentences, text).float()
        raw = torch.einsum(
            "bd,bmd->bm",
            sentence,
            ev.image_vectors[run["candidate_image_indices"][pick]].float(),
        )
        std = raw.std(1, keepdim=True) if raw.shape[1] > 1 else torch.zeros_like(raw)
        sc = (raw - raw.mean(1, keepdim=True)) / std.clamp_min(1e-4)
        sc = sc * (text >= 0)[:, None]
        return [*super().inputs(z, ev, run, pick, stats), sc[..., None]]


class ImageSentenceContext(WithoutApsi):
    reranker_evidence_class = ImageVectorEvidence

    def make_fusion(self, cfg: dict) -> Module:
        """Construct the direct fusion network rho."""
        return ImageSentenceFusion(cfg)
