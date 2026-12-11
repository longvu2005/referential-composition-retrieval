"""Test appearance-conditioned person/patch affinity in APSI selection."""

import torch
from torch import nn

from rcr.proposed.ablation.initialization import FairAblation
from rcr.proposed.rerank.evidence import Evidence
from rcr.proposed.rerank.model import SceneContext


class PersonEvidence(Evidence):
    def load_context(self, cfg, det_image):
        super().load_context(cfg, det_image)
        cache = self.patches
        cache.affinity = torch.zeros(
            len(self.body), cache.tokens, dtype=self.dtype, device=self.device
        )
        det_image = det_image.to(self.device)
        for lo in range(0, len(self.body), 32768):
            own = cache.slot[det_image[lo : lo + 32768]].clamp_min(0)
            fb = (self.body[lo : lo + 32768].float() @ cache.basis).to(self.dtype)
            cache.affinity[lo : lo + 32768] = torch.einsum(
                "nr,npr->np", fb, cache.z[own]
            )


class PersonScene(SceneContext):
    def _init_selection(self, cfg):
        R, rank = cfg["basis_rank"], cfg["person_rank"]
        self.a_W1 = nn.Parameter(torch.zeros(768, rank))
        self.a_W2 = nn.Parameter(torch.randn(R, rank) / R**0.5)
        self.a_eta = nn.Parameter(torch.zeros(()))

    def reader_parameters(self):
        return (self.a_W1, self.a_W2)

    def selection(self, ev, views, Zi, owner, rows):
        B, m = Zi.shape[:2]
        K = (Zi @ self.a_W2.to(Zi.dtype)).reshape(B * m, Zi.shape[2], -1)
        position = super().selection(ev, views, Zi, owner, rows)
        query = self.person_query(ev, views, owner, rows, B)
        T = self.cfg["temperature"]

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
                + T * self.a_eta * ev.patches.affinity[frow].float()[:, None]
            )

        return add_person

    def person_query(self, ev, views, owner, rows, B):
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
                person_query, self.a_W1, use_reentrant=False
            )
        return person_query(self.a_W1)


class PersonTerm(FairAblation):
    evidence_class = PersonEvidence

    def make_scene(self, cfg):
        return PersonScene(cfg["apsi"])
