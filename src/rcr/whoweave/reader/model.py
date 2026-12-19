"""Shared role reader; frozen SigLIP attention with learned key bias."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from rcr.whoweave.evidence.condition_sentences import SentenceEncoder, tokenize
from rcr.whoweave.features.public_text import (
    CONDITION_WRAPPER,
    condition_spans,
)

POLICY = {
    "rank": 32,
    "buckets": "0,+/-1,2,4,8,16,32+;nearest-mention;earlier-tie",
    "attention": "shared key log(2*sigmoid(+/-delta));eager;all-layers",
    "pool": "last-position;final-ln;pretrained-head;l2;main-fp16-cache-policy",
    "views": "train-own-held-out-fold;non-train-arithmetic-fold-mean;reencode-same",
}


def reader_tokens(samples, tokenizer, length, eos):
    """Track replacement character spans in exactly condition_prompt's text."""
    prompts, spans = [], []
    for sample in samples:
        body, mentions = condition_spans(sample)
        offset = len(CONDITION_WRAPPER) + 1
        prompt = (CONDITION_WRAPPER + " " + body) if body else ""
        prompts.append(prompt)
        spans.append([(a + offset, z + offset, slot) for a, z, slot in mentions])
    ids, _ = tokenize(prompts, tokenizer, length, eos)
    masks = torch.zeros(len(samples), 2, length, dtype=torch.bool)
    content = torch.zeros(len(samples), length, dtype=torch.bool)
    for q, prompt in enumerate(prompts):
        encoded = tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
            return_offsets_mapping=True,
        )
        for position, (lo, hi) in enumerate(encoded["offset_mapping"][: length - 1]):
            content[q, position] = hi > len(CONDITION_WRAPPER) + 1 and lo < len(prompt)
            for a, z, slot in spans[q]:
                masks[q, slot, position] |= lo < z and hi > a
    return ids, masks, content


def distance_buckets(masks):
    length = masks.shape[-1]
    positions = torch.arange(length, device=masks.device)
    delta = positions[None, :, None] - positions[None, None, :]
    distances = delta.expand(len(masks), -1, -1).masked_fill(~masks[:, None], 10000)
    nearest = distances.abs().argmin(-1)
    signed = positions[None] - nearest
    magnitude = (signed.abs().clamp_min(1).float().log2().floor().long() + 1).clamp_max(
        6
    )
    return 6 + signed.sign() * magnitude


def load_condition_text_encoder(cfg, device):
    """The pinned SentenceEncoder resources, using the existing HF cache read-only."""
    from transformers import AutoTokenizer, SiglipTextModel

    settings = cfg["text_encoder"]
    options = {"revision": settings["revision"], "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(
        settings["model"], use_fast=True, **options
    )
    text = SiglipTextModel.from_pretrained(settings["model"], **options).text_model
    return tokenizer, SentenceEncoder(text).to(device).eval()


class RoleReader(nn.Module):
    def __init__(self, cfg, device, resources=None):
        super().__init__()
        if resources is None:
            tokenizer, encoder = load_condition_text_encoder(cfg, device)
            resources = SimpleNamespace(tokenizer=tokenizer, tower=encoder.text)
        self.resources = resources  # Frozen tower deliberately outside state_dict.
        self.resources.tower.eval().requires_grad_(False)
        self.resources.tower.config._attn_implementation = "eager"
        self.length = cfg["architecture"]["token_length"]
        self.rank = cfg["role_reader"]["rank"]
        self.P = nn.Linear(768, self.rank, bias=False, device=device)
        self.R = nn.Linear(768, self.rank, bias=False, device=device)
        nn.init.zeros_(self.R.weight)
        self.buckets = nn.Parameter(torch.zeros(13, device=device))
        self.last_delta = torch.zeros(1, device=device)

    def forward(self, samples, cached, *, masks_override=None):
        ids, masks, content = reader_tokens(
            samples,
            self.resources.tokenizer,
            self.length,
            self.resources.tokenizer.eos_token_id,
        )
        ids, masks, content = (v.to(cached.device) for v in (ids, masks, content))
        if masks_override is not None:
            masks = masks_override.to(cached.device)
        valid = masks.any(-1).all(-1) & torch.tensor(
            [len(s["subjects"]) == 2 for s in samples], device=cached.device
        )
        result = cached[:, None].expand(-1, 2, -1).clone()
        if not valid.any():
            return result
        ids, masks, content = ids[valid], masks[valid], content[valid]
        # Canonical mention order fixes GEMM row order under Subject permutation.
        # Both roles still use exactly the same P/R/b and attention formula.
        reverse = masks.long().argmax(-1)[:, 0] > masks.long().argmax(-1)[:, 1]
        order = torch.stack((reverse.long(), 1 - reverse.long()), -1)
        masks = masks.gather(1, order[..., None].expand_as(masks))
        tower = self.resources.tower.eval().requires_grad_(False)
        with (
            torch.no_grad(),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=cached.device.type == "cuda"
            ),
        ):
            hidden = tower.embeddings(input_ids=ids)
            states = tower.final_layer_norm(
                tower.encoder(
                    inputs_embeds=hidden, attention_mask=None
                ).last_hidden_state
            ).float()
        mentions = (
            torch.einsum("bsl,bld->bsd", masks.float(), states)
            / masks.sum(-1)[..., None]
        )
        distances = distance_buckets(masks.flatten(0, 1)).view(*masks.shape)
        a = (
            torch.einsum("blr,bsr->bsl", self.P(states), self.R(mentions))
            / math.sqrt(self.rank)
            + self.buckets[distances]
        )
        delta = a[:, 0] - a[:, 1]
        self.last_delta = delta.detach()[content]
        logits = torch.stack((delta, -delta), 1)
        logw = (math.log(2) + F.logsigmoid(logits)) * content[:, None]
        bias = logw.flatten(0, 1)[:, None, None].expand(-1, 1, self.length, -1)
        value = tower.embeddings(input_ids=ids.repeat_interleave(2, 0))
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=cached.device.type == "cuda"
        ):
            for layer in tower.encoder.layers:
                if torch.is_grad_enabled():
                    value = checkpoint(layer, value, bias, use_reentrant=False)
                else:
                    value = layer(value, bias)
            value = tower.final_layer_norm(value)
            vectors = F.normalize(tower.head(value[:, -1]).float(), dim=-1)
        # Match the main SentenceEncoder artifact's FP16 storage then FP32 L2.
        vectors = F.normalize(vectors.half().float(), dim=-1).view(-1, 2, 768)
        vectors = vectors.gather(1, order[..., None].expand_as(vectors))
        return result.index_copy(0, torch.nonzero(valid).flatten(), vectors)


def role_margin(views, targets):
    return ((views[:, 0] - views[:, 1]) * (targets[:, 0] - targets[:, 1])).sum(-1)


def role_loss(views, targets, scale):
    return F.softplus(-role_margin(views, targets) * scale).mean()


class SubjectConditionReader(nn.Module):
    def __init__(self, reader):
        super().__init__()
        self.reader = reader.eval().requires_grad_(False)

    @property
    def resources(self):
        return self.reader.resources

    def forward(self, samples, cached, *, masks_override=None):
        roles = self.reader(samples, cached, masks_override=masks_override)
        delta = (roles[:, 0] - roles[:, 1]) / 2
        views = torch.stack((cached + delta, cached - delta), 1)
        # Preserve even signed zeros for the wrapped reader's exact fallback.
        same = (roles[:, 0] == roles[:, 1]).all(-1)
        return torch.where(same[:, None, None], cached[:, None], views)
