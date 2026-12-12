"""Frozen Subject condition views: encode change text with learned token ownership."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rcr.common.data import split_inputs
from rcr.common.protocol import pipeline_seed
from rcr.dataset.text import CHANGE_PREFIX
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
from rcr.whoweave.evidence import (
    EVIDENCE_FORMAT,
    load_condition_index,
    load_evidence_artifact,
    save_evidence_artifact,
    validate_splits,
)

if TYPE_CHECKING:
    from rcr.common.data import RCRData

MENTION = re.compile(r"\b(?:the members of\s+)?subject\s+(\d+)\b", re.IGNORECASE)


def condition_encoding_plan(sample: dict, members: list) -> dict | None:
    """Anonymize Subject mentions and return the sentence with role mention spans."""
    subjects = sample["subjects"]
    body = " ".join(sample["final_change"].split()).casefold()
    body = body.removeprefix(CHANGE_PREFIX).rstrip(" .;!?")
    if len(subjects) == 1:
        noun = "a group of people" if len(members[0]) > 1 else "a person"
        text, count = MENTION.subn(noun, body)
        return {"text": "a photo where " + text, "spans": []} if count else None
    if len(subjects) != 2:
        return None
    ids = {str(s["subject_id"]): i for i, s in enumerate(subjects)}
    text, spans, pos = "a photo where ", [], 0
    for match in MENTION.finditer(body):
        if match[1] not in ids:
            return None
        text += body[pos : match.start()]
        start = len(text)
        text += "a person"
        spans.append([start, len(text), ids[match[1]]])
        pos = match.end()
    text += body[pos:]
    return {"text": text, "spans": spans} if spans else None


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


def tokenize(
    items: list[dict], tokenizer: Callable, length: int, eos: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Token IDs [B,L], role mentions [B,2,L] and content mask [B,L]."""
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
    for t, (item, line, offsets) in enumerate(
        zip(items, encoded["input_ids"], encoded["offset_mapping"], strict=True)
    ):
        line, offsets = line[: length - 1], offsets[: length - 1]
        ids[t, : len(line)] = torch.tensor(line, dtype=torch.long)
        ids[t, len(line)] = eos
        content[t, : len(line)] = True
        for j, (a, b) in enumerate(offsets):
            for start, end, subject in item["spans"]:
                if a < end and b > start:
                    mention[t, subject, j] = True
    return ids, mention, content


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

    fitted = load_phase(cfg, "ownership")
    pretrained = load_phase(cfg, "pretrained")["values"]
    weights = torch.as_tensor(
        fitted["values"]["weights"],
        dtype=torch.float32,
        device=device,
    )
    if weights.shape != (9,) or not torch.isfinite(weights).all():
        raise ValueError(
            "token ownership position ownership requires nine finite learned weights"
        )
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    items, lookup = [], {}
    index, selected = {}, set()
    for split in splits:
        for sample in split_inputs(data, split):
            sid = sample["sample_id"]
            selected.add(sid)
            members, _ = memberships.member_sets(sid, subjects=len(sample["subjects"]))
            item = condition_encoding_plan(sample, members)
            if item is None:
                continue  # Queries without Subject mentions have no view.
            key = (item["text"], tuple(tuple(s) for s in item["spans"]))
            if key not in lookup:
                lookup[key] = len(items)
                items.append(item)
            index[sid] = lookup[key]
    if not items:
        raise ValueError("no planned Subject views")
    if Path(ev["condition_view_index_path"]).exists():
        previous_index = load_condition_index(ev["condition_view_index_path"])
        memberships.check_evidence(previous_index, "retained Subject views")
        if selected <= previous_index["sample_to_encoding_row"].keys():
            return
    tokenizer, tower = load_condition_text_encoder(cfg, device)
    if tokenizer.eos_token_id != pretrained["eos_token_id"]:
        raise ValueError("tokenizer EOS differs from pinned model")
    ids, mention, content = tokenize(
        items, tokenizer, params["token_length"], pretrained["eos_token_id"]
    )
    out = torch.empty(len(items), 3, 768, dtype=torch.float16)
    for start in range(0, len(items), params["batch_size"]):
        sl = slice(start, start + params["batch_size"])
        tokens = ids[sl].to(device)
        own = mention[sl].to(device)
        vis = torch.sigmoid(token_ownership_features(mention[sl]).to(device) @ weights)
        vis = torch.where(own, 1.0, vis)
        vis = torch.where(own.flip(1), 0.0, vis)
        vis = torch.where(content[sl, None].to(device), vis, 1.0)
        n = len(tokens)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            subject = tower(
                tokens.repeat_interleave(2, 0),
                vis.reshape(n * 2, params["token_length"]),
            )
            full = tower(tokens)
        vectors = torch.cat(
            (subject.float().reshape(n, 2, -1), full.float()[:, None]), 1
        ).cpu()
        paired = mention[sl].any(-1).all(-1)
        vectors[~paired, :2] = vectors[~paired, 2:]
        out[sl] = vectors.half()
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
            if not torch.equal(previous["token_ownership_weights"], weights.cpu()):
                raise ValueError("retained view splits use different ownership weights")
            index.update({sid: len(out) + j for j, sid in enumerate(keep)})
            out = torch.cat((out, old[list(keep.values())]))
    save_evidence_artifact(
        {"vectors": out, "token_ownership_weights": weights.cpu()},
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
            }
        ),
        encoding="utf-8",
    )
