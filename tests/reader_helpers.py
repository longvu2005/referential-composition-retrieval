"""Deterministic random text tower for CPU Subject-reader tests."""

import re
from types import SimpleNamespace

import torch


class Tokenizer:
    eos_token_id = 2

    def __call__(self, text, **kwargs):
        def encode(line):
            words = list(re.finditer(r"\w+|[^\w\s]", line))
            return {
                "input_ids": [3 + sum(m[0].encode()) % 58 for m in words],
                "offset_mapping": [m.span() for m in words],
            }

        if isinstance(text, str):
            return encode(text)
        rows = [encode(line) for line in text]
        return {key: [r[key] for r in rows] for key in ("input_ids", "offset_mapping")}


def tiny_loader(cfg, device):
    from transformers import SiglipTextConfig, SiglipTextModel

    from rcr.whoweave.evidence.condition_sentences import SentenceEncoder

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        settings = SiglipTextConfig(
            vocab_size=64,
            hidden_size=768,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            max_position_embeddings=64,
            projection_size=768,
        )
        model = SiglipTextModel(settings).text_model.eval().requires_grad_(False)
    return Tokenizer(), SentenceEncoder(model).to(device)


def resources(cfg):
    tok, encoder = tiny_loader(cfg, "cpu")
    return SimpleNamespace(tokenizer=tok, tower=encoder.text)
