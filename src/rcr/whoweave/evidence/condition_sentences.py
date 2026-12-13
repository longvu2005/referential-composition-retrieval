"""Frozen full-sentence conditions, independent of the retrieval caption cache."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from rcr.common.data import split_inputs
from rcr.common.io import write_json
from rcr.common.protocol import pipeline_seed
from rcr.whoweave import sentence_schema
from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
from rcr.whoweave.evidence import (
    EVIDENCE_FORMAT,
    load_condition_index,
    load_evidence_artifact,
    save_evidence_artifact,
    validate_splits,
)
from rcr.whoweave.fitted import load_phase
from rcr.whoweave.public_text import condition_plan


class SentenceEncoder(nn.Module):
    """Use the last padded position of the unmasked frozen SigLIP text tower."""

    def __init__(self, text):
        super().__init__()
        self.text = text.eval().requires_grad_(False)

    def forward(self, ids):
        hidden = self.text.embeddings(input_ids=ids)
        encoded = self.text.encoder(inputs_embeds=hidden, attention_mask=None)
        states = self.text.final_layer_norm(encoded.last_hidden_state)
        return F.normalize(self.text.head(states[:, -1]), dim=-1)


def load_condition_text_encoder(cfg, device):
    from transformers import AutoTokenizer, SiglipTextModel

    settings = cfg["text_encoder"]
    model, revision = settings["model"], settings["revision"]
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, use_fast=True)
    text = SiglipTextModel.from_pretrained(model, revision=revision).text_model
    return tokenizer, SentenceEncoder(text).to(device).eval()


def tokenize(texts, tokenizer, length, eos):
    """Right truncate, reserve EOS, and zero pad to the frozen tower length."""
    encoded = tokenizer(
        texts, add_special_tokens=False, truncation=False, verbose=False
    )
    ids = torch.zeros(len(texts), length, dtype=torch.long)
    usable = []
    for i, tokens in enumerate(encoded["input_ids"]):
        line = tokens[: length - 1]
        ids[i, : len(line)] = torch.tensor(line, dtype=torch.long)
        ids[i, len(line)] = eos
        usable.append(bool(line))
    return ids, usable


@torch.inference_mode()
def encode_sentences(cfg, texts, eos, device):
    params = cfg["evidence"]["condition_sentences"]
    if not texts:
        return torch.empty(0, 768, dtype=torch.float16), []
    tokenizer, tower = load_condition_text_encoder(cfg, device)
    if tokenizer.eos_token_id != eos:
        raise ValueError("tokenizer EOS differs from pinned model")
    ids, usable = tokenize(texts, tokenizer, params["token_length"], eos)
    batches = []
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"
    ):
        for batch in ids.split(params["batch_size"]):
            batches.append(tower(batch.to(device)).float().cpu().half())
    return torch.cat(batches), usable


def load_sentences(cfg):
    ev = cfg["evidence"]
    record = load_evidence_artifact(ev["condition_sentences_path"])
    x = record.get("vectors")
    if (
        record.get("sentence_schema") != sentence_schema(cfg)
        or not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or x.shape[1] != 768
        or x.dtype != torch.float16
        or not torch.isfinite(x).all()
    ):
        raise ValueError(
            "expected finite shared sentence cache [Q,768] FP16; rebuild"
            " condition-sentences"
        )
    index = load_condition_index(ev["condition_sentence_index_path"])
    if (
        index.get("sentence_schema") != sentence_schema(cfg)
        or index.get("seed") != pipeline_seed(cfg)
        or any(
            type(i) is not int or not 0 <= i < len(x)
            for i in index["sample_to_encoding_row"].values()
        )
    ):
        raise ValueError("condition sentence index schema, seed or row outside cache")
    return x, index


def training_sentence_digest(cfg):
    """Bind the exact TRAIN rows consumed by U, allowing later VAL extension."""
    from rcr.common.torch_io import tensor_digest
    from rcr.whoweave.evidence import load_candidate_bank_split

    train = load_candidate_bank_split(cfg, pipeline_seed(cfg), "train")
    vectors, lookup = load_sentences(cfg)
    index = lookup["sample_to_encoding_row"]
    return tensor_digest(
        {
            "schema": sentence_schema(cfg),
            "membership": lookup["membership_sha256"],
            "rows": {
                sid: vectors[index[sid]] if sid in index else None
                for sid in train["sample_ids"]
            },
        }
    )


def build_condition_sentences(cfg, data, splits, device):
    """Append new public queries without recomputing rows used for TRAIN."""
    splits = validate_splits(cfg, splits)
    ev = cfg["evidence"]
    pretrained = load_phase(cfg, "pretrained")["values"]
    memberships = ReferenceMembershipPredictions.from_config(cfg)
    path = Path(ev["condition_sentences_path"])
    idx = Path(ev["condition_sentence_index_path"])
    old = torch.empty(0, 768, dtype=torch.float16)
    index = {}
    if path.exists() or idx.exists():
        old, previous = load_sentences(cfg)
        memberships.check_evidence(previous, "retained sentence index")
        index = previous["sample_to_encoding_row"]
    rows, queries = {}, {}
    for split in splits:
        for sample in split_inputs(data, split):
            sid = sample["sample_id"]
            if sid in index:
                continue
            plan = condition_plan(sample)
            if plan:
                # Keep public row order and encoder batch boundaries.
                key = (plan["text"], tuple(map(tuple, plan["spans"])))
                queries[sid] = rows.setdefault(key, len(rows))
    if not rows and path.exists():
        return
    vectors, usable = encode_sentences(
        cfg, [text for text, _ in rows], pretrained["eos_token_id"], device
    )
    index.update({sid: len(old) + i for sid, i in queries.items() if usable[i]})
    schema = sentence_schema(cfg)
    save_evidence_artifact(
        {"vectors": torch.cat((old, vectors)), "sentence_schema": schema}, path
    )
    write_json(
        idx,
        dict(
            format=EVIDENCE_FORMAT,
            sentence_schema=schema,
            sample_to_encoding_row=index,
            membership_sha256=memberships.sha256,
            seed=pipeline_seed(cfg),
        ),
    )
