"""Encode public change sentences into frozen Subject views using learned token
ownership."""

import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from rcr.common.data import split_inputs
from rcr.dataset.text import CHANGE_PREFIX
from rcr.proposed.evidence import load, save

MENTION = re.compile(r"\b(?:the members of\s+)?subject\s+(\d+)\b", re.IGNORECASE)


def plan(sample, members):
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


def modules(cfg, device):
    from transformers import AutoTokenizer, SiglipTextModel

    settings = cfg["text_encoder"]
    tokenizer = AutoTokenizer.from_pretrained(
        settings["model"], revision=settings["revision"], use_fast=True
    )
    text = SiglipTextModel.from_pretrained(
        settings["model"], revision=settings["revision"]
    ).text_model
    return tokenizer, Tower(text).to(device).eval()


class Tower(nn.Module):
    """SGTS: log visibility on attention keys at every frozen text layer."""

    def __init__(self, text):
        super().__init__()
        self.text = text.eval().requires_grad_(False)

    def forward(self, ids, visibility=None):
        hidden = self.text.embeddings(input_ids=ids)
        mask = (
            None
            if visibility is None
            else visibility.clamp_min(1e-9).log()[:, None, None, :].to(hidden.dtype)
        )
        hidden = self.text.encoder(inputs_embeds=hidden, attention_mask=mask)
        states = self.text.final_layer_norm(hidden.last_hidden_state)
        return F.normalize(self.text.head(states[:, -1]), dim=-1)


def tokenize(items, tokenizer, length, eos):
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


def relative_features(mention):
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
def build(cfg, data, splits, device):
    ev, params = cfg["evidence"], cfg["evidence"]["subject_views"]
    weights = torch.as_tensor(
        params["ownership_weights"],
        dtype=torch.float32,
        device=device,
    )
    if weights.shape != (9,) or not torch.isfinite(weights).all():
        raise ValueError("SGTS position ownership requires nine finite learned weights")
    members = load(ev.get("membership") or cfg["grounding"]["output"])
    items, lookup = [], {}
    index, selected = {}, set()
    for split in splits:
        for sample in split_inputs(data, split):
            sid = sample["sample_id"]
            selected.add(sid)
            item = plan(sample, members[sid]["members"])
            if item is None:
                continue  # Queries without Subject mentions have no view.
            key = (item["text"], tuple(tuple(s) for s in item["spans"]))
            if key not in lookup:
                lookup[key] = len(items)
                items.append(item)
            index[sid] = lookup[key]
    if not items:
        raise ValueError("no planned Subject views")
    if any(i >= len(items) for i in index.values()):
        raise ValueError("Subject plan index is outside the text plan")
    tokenizer, tower = modules(cfg, device)
    ids, mention, content = tokenize(
        items, tokenizer, params["length"], params["eos_id"]
    )
    out = torch.empty(len(items), 3, 768, dtype=torch.float16)
    for start in range(0, len(items), params["batch_size"]):
        sl = slice(start, start + params["batch_size"])
        tokens = ids[sl].to(device)
        own = mention[sl].to(device)
        vis = torch.sigmoid(relative_features(mention[sl]).to(device) @ weights)
        vis = torch.where(own, 1.0, vis)
        vis = torch.where(own.flip(1), 0.0, vis)
        vis = torch.where(content[sl, None].to(device), vis, 1.0)
        n = len(tokens)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            subject = tower(
                tokens.repeat_interleave(2, 0), vis.reshape(n * 2, params["length"])
            )
            full = tower(tokens)
        vectors = torch.cat(
            (subject.float().reshape(n, 2, -1), full.float()[:, None]), 1
        ).cpu()
        paired = mention[sl].any(-1).all(-1)
        vectors[~paired, :2] = vectors[~paired, 2:]
        out[sl] = vectors.half()
    # Preserve previously built splits (a later --split val must not erase TRAIN).
    if Path(ev["views"]).exists() and Path(ev["views_index"]).exists():
        old_index = json.loads(Path(ev["views_index"]).read_text())
        previous = load(ev["views"])
        old = previous["vectors"]
        keep = {sid: i for sid, i in old_index.items() if sid not in selected}
        if keep:
            if not torch.equal(previous["ownership"], weights.cpu()):
                raise ValueError("retained view splits use different ownership weights")
            index.update({sid: len(out) + j for j, sid in enumerate(keep)})
            out = torch.cat((out, old[list(keep.values())]))
    save({"vectors": out, "ownership": weights.cpu()}, ev["views"])
    path = Path(ev["views_index"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index), encoding="utf-8")
