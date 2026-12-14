"""Independent marginal encoders. No identity/condition mixing before rho."""

import torch
from torch import nn

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation


class IndependentPooling(SharedInitializationAblation):
    def make_person_encoder(self, cfg):
        h, w = cfg["person_hidden_dim"], cfg["person_evidence_dim"]
        if w % 2:
            raise ValueError("independent pooling requires an even evidence width")
        return nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(d, h), nn.GELU(), nn.Linear(h, w // 2), nn.GELU()
                )
                for name, d in (("identity", 1), ("condition", 2))
            }
        )

    def pool_person_features(self, x, local, member, owner, B, m, run, pick):
        return torch.cat(
            [
                self.person_pooling(
                    self.person_encoder[name](part) * member[owner][..., None],
                    local,
                    member,
                    B,
                    m,
                )
                for name, part in zip(
                    ("identity", "condition"), x.split((1, 2), -1), strict=True
                )
            ],
            -1,
        )
