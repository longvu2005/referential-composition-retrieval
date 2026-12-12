"""Test appearance-conditioned person/patch affinity in APSI selection."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import Module

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.evidence import RerankerEvidence
from rcr.whoweave.rerank.model import AdaptivePersonSceneInteraction


class AppearanceAffinityEvidence(RerankerEvidence):
    def load_context(self, cfg: dict, det_image: Tensor) -> None:
        """Load the frozen context required by this model replacement."""
        super().load_context(cfg, det_image)
        cache = self.scene_tokens
        cache.affinity = torch.zeros(
            len(self.body), cache.token_count, dtype=self.dtype, device=self.device
        )
        det_image = det_image.to(self.device)
        for lo in range(0, len(self.body), 32768):
            own = cache.image_to_row[det_image[lo : lo + 32768]].clamp_min(0)
            fb = (self.body[lo : lo + 32768].float() @ cache.basis).to(self.dtype)
            cache.affinity[lo : lo + 32768] = torch.einsum(
                "nr,npr->np", fb, cache.coordinates[own]
            )


class AppearanceSceneInteraction(AdaptivePersonSceneInteraction):
    def _init_selection(self, cfg):
        R, rank = cfg["basis_rank"], cfg["appearance_rank"]
        self.appearance_text_projection = nn.Parameter(torch.zeros(768, rank))
        self.appearance_patch_projection = nn.Parameter(torch.randn(R, rank) / R**0.5)
        self.appearance_affinity_scale = nn.Parameter(torch.zeros(()))

    def reader_parameters(self) -> tuple[Tensor, ...]:
        """Parameters trained at the condition-reader learning rate."""
        return (self.appearance_text_projection, self.appearance_patch_projection)

    def selection(
        self,
        ev: RerankerEvidence,
        views: Tensor,
        Zi: Tensor,
        owner: Tensor,
        rows: Tensor,
    ) -> Callable[..., Tensor]:
        """Construct the APSI token-position logit adjustment."""
        B, m = Zi.shape[:2]
        K = (Zi @ self.appearance_patch_projection.to(Zi.dtype)).reshape(
            B * m, Zi.shape[2], -1
        )
        position = super().selection(ev, views, Zi, owner, rows)
        query = self.person_query(ev, views, owner, rows, B)
        T = ev.scene_logit_scale

        def add_person(logit, local, frow, own, part):
            logit = position(logit, local, frow, own, part)
            pers = (
                T
                * torch.einsum(
                    "nkq,npq->nkp", query[part].to(K.dtype), K[local]
                ).float()
            )
            return (
                logit
                + pers
                + T
                * self.appearance_affinity_scale
                * ev.scene_tokens.affinity[frow].float()[:, None]
            )

        return add_person

    def person_query(
        self, ev: RerankerEvidence, views: Tensor, owner: Tensor, rows: Tensor, B: int
    ) -> Tensor:
        """Appearance-conditioned text query [N, 2, rank] for with-appearance-affinity
        APSI.
        """
        counts = torch.bincount(owner, minlength=B).tolist()

        def person_query(W1):
            out, lo = [], 0
            for b, n in enumerate(counts):
                if n:
                    f = ev.body[rows[lo : lo + n]]
                    v = views[b]
                    M = (v[:, :, None] * W1[None]).permute(1, 0, 2).reshape(768, -1)
                    num = (f @ M.to(f.dtype)).float().view(n, 2, -1)
                    den = ((f.float() ** 2) @ (v**2).T).clamp_min(1e-12).sqrt()
                    out.append(num / den[..., None])
                lo += n
            return torch.cat(out)

        if torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                person_query, self.appearance_text_projection, use_reentrant=False
            )
        return person_query(self.appearance_text_projection)


class WithAppearanceAffinity(SharedInitializationAblation):
    reranker_evidence_class = AppearanceAffinityEvidence

    def make_scene_interaction(self, cfg: dict) -> Module:
        """Construct the APSI context component."""
        return AppearanceSceneInteraction(cfg["apsi"])
