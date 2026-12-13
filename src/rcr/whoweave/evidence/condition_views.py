"""Frozen Subject condition views: encode change text with learned token ownership."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rcr.common.data import split_inputs
from rcr.common.protocol import pipeline_seed
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
from rcr.whoweave.evidence import (
    EVIDENCE_FORMAT,
    load_condition_index,
    load_evidence_artifact,
    save_evidence_artifact,
    validate_splits,
)
from rcr.whoweave.public_text import condition_plan

if TYPE_CHECKING:
    from rcr.common.data import RCRData


def condition_encoding_plan(sample: dict, members=None) -> dict | None:
    """Public text only. The legacy members argument is ignored, never read."""
    return condition_plan(sample)


def load_condition_text_encoder(cfg: dict, device: str | torch.device) -> tuple:
    """Load the pinned frozen encoder load_condition_text_encoder for this evidence
    component.
    """
    from transformers import AutoTokenizer, SiglipTextModel

    settings = cfg["text_encoder"]
    tokenizer = AutoTokenizer.from_pretrained(
        settings["model"], revision=settings["revision"], use_fast=True
    )
    text = SiglipTextModel.from_pretrained(
        settings["model"], revision=settings["revision"]
    ).text_model
    return tokenizer, TokenOwnershipTextEncoder(text).to(device).eval()


class TokenOwnershipTextEncoder(nn.Module):
    """token ownership: log visibility on attention keys at every frozen text layer."""

    def __init__(self, text):
        super().__init__()
        self.text = text.eval().requires_grad_(False)

    def forward(self, ids: Tensor, visibility: Tensor | None = None) -> Tensor:
        """Compute this component from its packed input tensors."""
        hidden = self.text.embeddings(input_ids=ids)
        mask = (
            None
            if visibility is None
            else visibility.clamp_min(1e-9).log()[:, None, None, :].to(hidden.dtype)
        )
        hidden = self.text.encoder(inputs_embeds=hidden, attention_mask=mask)
        states = self.text.final_layer_norm(hidden.last_hidden_state)
        return F.normalize(self.text.head(states[:, -1]), dim=-1)


def tokenize(items, tokenizer, length, eos, *, return_diagnostics=False):
    """Tokenize once; only complete mention spans establish role eligibility.

    Track partial/dropped mentions and lost content. Repeated complete mentions
    may still establish a role after another occurrence was truncated.
    """
    encoded = tokenizer(
        [x["text"] for x in items],
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    ids = torch.zeros(len(items), length, dtype=torch.long)
    mention = torch.zeros(len(items), 2, length, dtype=torch.bool)
    content = torch.zeros_like(ids, dtype=torch.bool)
    diagnostics = []
    for t, (item, full, offsets) in enumerate(
        zip(items, encoded["input_ids"], encoded["offset_mapping"], strict=True)
    ):
        line = full[: length - 1]
        ids[t, : len(line)] = torch.tensor(line, dtype=torch.long)
        ids[t, len(line)] = eos
        content[t, : len(line)] = True
        partial = dropped = 0
        for start, end, subject in item["spans"]:
            tokens = [j for j, (a, b) in enumerate(offsets) if a < end and b > start]
            kept = [j for j in tokens if j < len(line)]
            if tokens and len(tokens) == len(kept):
                mention[t, subject, kept] = True
            elif kept:
                partial += 1
            else:
                dropped += 1
        paired = bool(mention[t].any(-1).all())
        diagnostics.append(
            {
                "partial_mentions": partial,
                "dropped_mentions": dropped,
                "lost_content_tokens": len(full) - len(line),
                "paired_eligible": paired,
                "reason": "role-views"
                if paired
                else "sentence-fallback"
                if line
                else "no-content",
            }
        )
    result = (ids, mention, content)
    return (*result, diagnostics) if return_diagnostics else result


def ownership_visibility(mention, content, weights, *, features=None):
    """One visibility implementation for fitting and frozen view construction."""
    features = (
        token_ownership_features(mention.cpu()).to(weights.device)
        if features is None
        else features
    )
    own, valid = mention.to(weights.device), content.to(weights.device)
    vis = torch.sigmoid(features @ weights)
    vis = torch.where(own, 1.0, vis)
    vis = torch.where(own.flip(1), 0.0, vis)
    return torch.where(valid[:, None], vis, 1.0)


def fixed_ownership_visibility(mention, content):
    """Nearest complete mention by token distance; ties are shared (visibility 1)."""
    at = torch.arange(mention.shape[-1], device=mention.device)
    distance = (at[:, None] - at[None, :]).abs()
    d = (
        distance[None, None]
        .masked_fill(~mention[:, :, None, :], mention.shape[-1] + 1)
        .amin(-1)
    )
    vis = (d <= d.flip(1)).float()
    vis = torch.where(mention, 1.0, vis)
    vis = torch.where(mention.flip(1), 0.0, vis)
    return torch.where(content[:, None], vis, 1.0)


def ownership_mode(cfg):
    from rcr.whoweave.ablation import ABLATION_REGISTRY

    cls = ABLATION_REGISTRY.get(cfg["ablation"])
    return getattr(cls, "ownership_mode", "learned")


def initial_ownership_weights(cfg, device="cpu"):
    weights = torch.zeros(9, device=device)
    weights[-1] = cfg["evidence"]["ownership_fit"]["initial_visibility_bias"]
    return weights


def encode_condition_vectors(
    tower, ids, mention, content, weights, *, features=None, mode="learned"
):
    """Identical eval tower, dtype, visibility and fallback in fit and inference."""
    if isinstance(tower, nn.Module):
        tower.eval()
    vis = (
        fixed_ownership_visibility(
            mention.to(weights.device), content.to(weights.device)
        )
        if mode == "fixed"
        else ownership_visibility(mention, content, weights, features=features)
    )
    tokens = ids.to(weights.device)
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=weights.device.type == "cuda"
    ):
        subject = tower(tokens.repeat_interleave(2, 0), vis.flatten(0, 1))
        full = tower(tokens)
    vectors = torch.cat(
        (subject.float().reshape(len(ids), 2, -1), full.float()[:, None]), 1
    )
    paired = mention.any(-1).all(-1).to(weights.device)
    return torch.cat(
        (
            torch.where(paired[:, None, None], vectors[:, :2], vectors[:, 2:]),
            vectors[:, 2:],
        ),
        1,
    )


def token_ownership_features(mention: Tensor) -> Tensor:
    """Nine position features; same inclusive nearest mentions and 2.718 decay."""
    n, _, length = mention.shape
    owner = torch.full((n, length), -1)
    owner[mention[:, 0]], owner[mention[:, 1]] = 0, 1
    at = torch.arange(length).expand(n, -1)
    before = torch.where(owner >= 0, at, -1).cummax(-1).values
    after = torch.where(owner >= 0, at, length).flip(-1).cummin(-1).values.flip(-1)
    last = owner.gather(1, before.clamp_min(0)).masked_fill(before < 0, -1)
    nxt = owner.gather(1, after.clamp_max(length - 1)).masked_fill(after == length, -1)
    decay = (2.718 ** (-(at - before.clamp_min(0)).double() / 8)).float()
    out = torch.zeros(n, 2, length, 9)
    for k in (0, 1):
        out[:, k] = torch.stack(
            (
                last == k,
                last == 1 - k,
                nxt == k,
                nxt == 1 - k,
                last < 0,
                nxt < 0,
                decay * (last == k),
                decay * (last == 1 - k),
                torch.ones_like(decay),
            ),
            -1,
        )
    return out


@torch.inference_mode()
def build_condition_views(
    cfg: dict,
    data: RCRData,
    splits: tuple[str, ...] | list[str],
    device: str | torch.device,
) -> None:
    """Build frozen evidence for the requested public query splits."""
    splits = validate_splits(cfg, splits)
    ev, params = cfg["evidence"], cfg["evidence"]["condition_views"]
    from rcr.whoweave.fitted import load_phase

    mode = ownership_mode(cfg)
    fitted = load_phase(cfg, "ownership") if mode == "learned" else None
    pretrained = load_phase(cfg, "pretrained")["values"]
    weights = torch.as_tensor(
        fitted["values"]["weights"]
        if fitted is not None
        else initial_ownership_weights(cfg),
        dtype=torch.float32,
        device=device,
    )
    if weights.shape != (9,) or not torch.isfinite(weights).all():
        raise ValueError(
            "token ownership position ownership requires nine finite learned weights"
        )
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    items, lookup = [], {}
    query_split = {}
    public_type = {}
    no_view = {}
    index, selected = {}, set()
    for split in splits:
        for sample in split_inputs(data, split):
            sid = sample["sample_id"]
            selected.add(sid)
            query_split[sid] = split
            public_type[sid] = (
                "two-subject"
                if len(sample["subjects"]) == 2
                else "plural"
                if "the members of" in sample["final_change"].casefold()
                else "single"
            )
            item = condition_encoding_plan(sample)
            if item is None:
                no_view[sid] = {
                    "reason": "empty-public-condition",
                    "split": split,
                    "public_type": public_type[sid],
                }
                continue
            key = (item["text"], tuple(tuple(s) for s in item["spans"]))
            if key not in lookup:
                lookup[key] = len(items)
                items.append(item)
            index[sid] = lookup[key]
    if Path(ev["condition_view_index_path"]).exists():
        previous_index = load_condition_index(ev["condition_view_index_path"])
        memberships.check_evidence(previous_index, "retained Subject views")
        if selected <= previous_index["sample_to_encoding_row"].keys():
            previous = load_evidence_artifact(ev["condition_views_path"])
            if previous.get("ownership_mode", "learned") != mode:
                raise ValueError(
                    "condition ownership mode differs; use separate variant paths"
                )
            return
    if items:
        tokenizer, tower = load_condition_text_encoder(cfg, device)
        if tokenizer.eos_token_id != pretrained["eos_token_id"]:
            raise ValueError("tokenizer EOS differs from pinned model")
        ids, mention, content, diagnostics = tokenize(
            items,
            tokenizer,
            params["token_length"],
            pretrained["eos_token_id"],
            return_diagnostics=True,
        )
    else:
        ids = torch.empty(0, params["token_length"], dtype=torch.long)
        mention = torch.empty(0, 2, params["token_length"], dtype=torch.bool)
        content = torch.empty_like(ids, dtype=torch.bool)
        diagnostics = []
    out = torch.empty(len(items), 3, 768, dtype=torch.float16)
    for start in range(0, len(items), params["batch_size"]):
        sl = slice(start, start + params["batch_size"])
        vectors = encode_condition_vectors(
            tower, ids[sl], mention[sl], content[sl], weights, mode=mode
        ).cpu()
        out[sl] = vectors.half()
    query_diagnostics = {
        sid: {
            **diagnostics[row],
            "split": query_split[sid],
            "public_type": public_type[sid],
        }
        for sid, row in index.items()
    }
    query_diagnostics.update(no_view)
    index = {sid: row for sid, row in index.items() if content[row].any()}
    # Preserve previously built splits (a later --split val must not erase TRAIN).
    if (
        Path(ev["condition_views_path"]).exists()
        and Path(ev["condition_view_index_path"]).exists()
    ):
        old_index = load_condition_index(ev["condition_view_index_path"])
        previous = load_evidence_artifact(ev["condition_views_path"])
        old = previous["vectors"]
        keep = {
            sid: i
            for sid, i in old_index["sample_to_encoding_row"].items()
            if sid not in selected
        }
        if keep:
            memberships.check_evidence(old_index, "retained Subject views")
            if previous.get("ownership_mode", "learned") != mode or not torch.equal(
                previous["token_ownership_weights"], weights.cpu()
            ):
                raise ValueError("retained view splits use different ownership weights")
            query_diagnostics.update(
                {
                    sid: old_index.get("query_diagnostics", {}).get(sid, {})
                    for sid in keep
                }
            )
            index.update({sid: len(out) + j for j, sid in enumerate(keep)})
            out = torch.cat((out, old[list(keep.values())]))
    save_evidence_artifact(
        {
            "vectors": out,
            "token_ownership_weights": weights.cpu(),
            "ownership_mode": mode,
        },
        ev["condition_views_path"],
    )
    path = Path(ev["condition_view_index_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "format": EVIDENCE_FORMAT,
                "sample_to_encoding_row": index,
                "membership_sha256": memberships.sha256,
                "seed": pipeline_seed(cfg),
                "query_diagnostics": query_diagnostics,
            }
        ),
        encoding="utf-8",
    )
