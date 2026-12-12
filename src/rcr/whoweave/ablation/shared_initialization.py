"""APSI ablations: preserve shared initialization and the locked RNG stream."""

from __future__ import annotations

import hashlib

import torch

from rcr.whoweave.rerank.model import IdentityBoundReranker


class SharedInitializationAblation(IdentityBoundReranker):
    def __init__(self, cfg):
        # The main constructor alone advances the shared RNG stream.
        state = torch.get_rng_state()
        reference = IdentityBoundReranker(cfg)
        seed = int.from_bytes(
            hashlib.sha256(state.numpy().tobytes()).digest()[:8], "big"
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            super().__init__(cfg)
        shared = dict(reference.named_parameters())
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                original = shared.get(name)
                if original is None:
                    continue
                if parameter.shape == original.shape:
                    parameter.copy_(original)
                elif (
                    parameter.ndim == 2
                    and parameter.shape[0] == original.shape[0]
                    and parameter.shape[1] == original.shape[1] + 1
                ):
                    # Expanded phi/rho keep all existing input columns unchanged.
                    parameter[:, : original.shape[1]].copy_(original)
