"""Test whole-image sentence similarity in place of person-anchored APSI."""

import torch
import torch.nn.functional as F

from rcr.proposed.ablation.no_apsi import CropEvidence, NoAPSI
from rcr.proposed.rerank.evidence import _load
from rcr.proposed.rerank.model import Fusion


class ImageEvidence(CropEvidence):
    def load_context(self, cfg, det_image):
        stored = _load(cfg["evidence"]["scene"])
        if list(stored["image_ids"]) != self.image_ids:
            raise ValueError("scene vectors are not in the evidence bank's image order")
        self.scene = (
            F.normalize(stored["global_features"].float(), dim=-1)
            .to(self.dtype)
            .to(self.device)
        )

    @classmethod
    def context_files(cls, cfg):
        return {"scene": cfg["evidence"]["scene"]}


class ImageFusion(Fusion):
    extra_inputs = 1

    def inputs(self, z, ev, run, pick, stats):
        text = run["text"][pick]
        sentence = ev.views[text.clamp_min(0), 2].float()
        raw = torch.einsum("bd,bmd->bm", sentence, ev.scene[run["cand"][pick]].float())
        sc = (raw - raw.mean(1, keepdim=True)) / raw.std(1, keepdim=True).clamp_min(
            1e-4
        )
        sc = sc * (text >= 0)[:, None]
        return [*super().inputs(z, ev, run, pick, stats), sc[..., None]]


class ImageContext(NoAPSI):
    evidence_class = ImageEvidence

    def make_fusion(self, cfg):
        return ImageFusion(cfg)
