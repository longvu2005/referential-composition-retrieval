"""Frozen SigLIP towers for cache preparation and the shared FAFA identity head."""

import json
import re
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from tqdm import tqdm

from rcr.common.data import sample_selection_texts
from rcr.common.io import atomic_write_text
from rcr.common.runtime import numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.evaluation.provenance import digest_json
from rcr.proposed.nn.pointers import condition_pointers

SIGLIP_MODEL = "google/siglip2-base-patch16-256"
SIGLIP_REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
SIGLIP_CONTEXT_LENGTH = 64
SIGLIP_EOS_ID = 1
TEXT_POLICY = {
    "version": "siglip2-condition-spans-v1",
    "model": SIGLIP_MODEL,
    "revision": SIGLIP_REVISION,
    "context_length": SIGLIP_CONTEXT_LENGTH,
    "normalization": "casefold-and-anonymous-subject-markers",
    "attention": "all-native-positions",
    "long_text": "ordered-63-token-blocks",
}
POINTER_TEXT_POLICY = {
    **TEXT_POLICY,
    "version": "siglip2-condition-pointers-v1",
    "normalization": "casefold-and-anonymous-person-spans",
}


def check_encoder_config(cfg: dict) -> None:
    image = cfg["image_encoder"]
    if (
        image["model"] != SIGLIP_MODEL
        or cfg["model"]["text_model"] != SIGLIP_MODEL
        or image.get("revision") != SIGLIP_REVISION
        or image.get("scene_size") != [256, 256]
    ):
        raise ValueError("use the pinned SigLIP 2 Base/16-256 image and text towers")


def _condition_text(sample):
    """Remove numeric labels before SigLIP and record the explicit slot binding."""
    ids = [int(subject["subject_id"]) for subject in sample["subjects"]]
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("query must have unique Subject IDs")
    text = sample["final_change"].casefold()
    spans = {sid: [] for sid in ids}
    parts = []
    previous = size = 0
    for match in re.finditer(r"\bsubject\s+(\d+)\b", text):
        sid = int(match[1])
        if sid not in spans:
            raise ValueError(
                f"{sample['sample_id']}: unknown Subject {sid} in condition"
            )
        prefix = text[previous : match.start()]
        size += len(prefix)
        parts.extend((prefix, "subject"))
        spans[sid].append((size, size + len("subject")))
        size += len("subject")
        previous = match.end()
    if any(not span for span in spans.values()):
        raise ValueError(f"{sample['sample_id']}: condition must mention every Subject")
    return "".join(parts) + text[previous:], list(spans.values())


def _text_key(text):
    return digest_json(text)


class QueryTextCache:
    """Load frozen token features. Subject binding is computed from cached offsets."""

    def __init__(self, root, *, lru_mib=256, pointer_binding=False):
        self.root = Path(root)
        if (self.root / ".building").exists() or not (self.root / "index.pt").is_file():
            raise ValueError(
                "missing or incomplete SigLIP text cache; run --cache-stage text"
            )
        index = torch.load(
            self.root / "index.pt", map_location="cpu", weights_only=True
        )
        if (
            index.get("policy") != (POINTER_TEXT_POLICY if pointer_binding else TEXT_POLICY)
            or index.get("dim") != 768
            or index.get("dtype") not in ("float16", "float32")
            or not isinstance(index.get("cache_id"), str)
        ):
            raise ValueError("SigLIP text cache layout differs; use a new directory")
        self.dim = index["dim"]
        self.pointer_binding = pointer_binding
        self.dtype = getattr(torch, index["dtype"])
        self.signature = {
            key: index[key] for key in ("policy", "dim", "dtype", "cache_id")
        }
        self.keys = set(index["keys"])
        if type(lru_mib) is not int or lru_mib < 0:
            raise ValueError("cache.text_lru_mib must be a nonnegative integer")
        self.limit = lru_mib * 1024**2
        self.bytes = 0
        self.rows = OrderedDict()

    def _read(self, text):
        key = _text_key(text)
        if key not in self.keys:
            raise ValueError(
                "SigLIP text feature is missing or stale; run --cache-stage text"
            )
        if key in self.rows:
            self.rows.move_to_end(key)
            return self.rows[key]
        row = torch.load(
            self.root / "features" / f"{key}.pt", map_location="cpu", weights_only=True
        )
        if (
            row.get("key") != key
            or row.get("signature") != self.signature
            or row["tokens"].shape[1:] != (self.dim,)
            or row["tokens"].dtype != self.dtype
            or row["offsets"].shape != (len(row["tokens"]), 2)
            or row["offsets"].dtype != torch.long
        ):
            raise ValueError(f"invalid SigLIP text shard {key}")
        size = row["tokens"].nbytes + row["offsets"].nbytes
        if size <= self.limit:
            while self.rows and self.bytes + size > self.limit:
                _, old = self.rows.popitem(last=False)
                self.bytes -= old["tokens"].nbytes + old["offsets"].nbytes
            self.rows[key] = row
            self.bytes += size
        return row

    def validate_samples(self, samples, *, selections=True, conditions=True):
        missing = {
            _text_key(text)
            for sample in samples
            for text in self._texts(
                sample, selections, conditions, pointer_binding=self.pointer_binding
            )
        } - self.keys
        if missing:
            raise ValueError(
                f"{len(missing)} SigLIP text rows missing; run --cache-stage text"
            )

    @staticmethod
    def _texts(sample, selections, conditions, *, pointer_binding=False):
        if selections:
            yield from (text.casefold() for text in sample_selection_texts(sample))
        if conditions:
            condition = condition_pointers if pointer_binding else _condition_text
            yield condition(sample)[0]

    def batch(self, samples, *, selections=True, conditions=True):
        subjects = max(len(row["subjects"]) for row in samples)
        active = (
            torch.arange(subjects)[None]
            < torch.tensor([len(row["subjects"]) for row in samples])[:, None]
        )
        result = {"subject_mask": active}
        if selections:
            rows = [
                [
                    self._read(text)["tokens"]
                    for text in self._texts(sample, True, False)
                ]
                for sample in samples
            ]
            length = max(len(tokens) for row in rows for tokens in row)
            features = torch.zeros(
                len(rows), subjects, length, self.dim, dtype=self.dtype
            )
            mask = torch.zeros(len(rows), subjects, length, dtype=torch.bool)
            for i, row in enumerate(rows):
                for j, tokens in enumerate(row):
                    features[i, j, : len(tokens)] = tokens
                    mask[i, j, : len(tokens)] = True
            result.update(selections=features, selection_mask=mask)
        if conditions:
            parse = condition_pointers if self.pointer_binding else _condition_text
            texts, spans = zip(*map(parse, samples), strict=True)
            rows = [self._read(text) for text in texts]
            length = max(len(row["tokens"]) for row in rows)
            features = torch.zeros(len(rows), length, self.dim, dtype=self.dtype)
            mask = torch.zeros(len(rows), length, dtype=torch.bool)
            mentions = torch.zeros(len(rows), subjects, length, dtype=torch.bool)
            if self.pointer_binding:
                width = max(map(len, spans))
                pointer_slots = torch.full((len(rows), width), -1, dtype=torch.long)
                pointer_tokens = torch.zeros(len(rows), width, length, dtype=torch.bool)
            for i, (row, slots) in enumerate(zip(rows, spans, strict=True)):
                tokens, offsets = row["tokens"], row["offsets"]
                features[i, : len(tokens)] = tokens
                mask[i, : len(tokens)] = True
                left, right = offsets.unbind(-1)
                ordered = (
                    slots if self.pointer_binding else
                    [(slot, start, stop) for slot, group in enumerate(slots)
                     for start, stop in group]
                )
                claimed = torch.zeros_like(left, dtype=torch.bool)
                for j, (slot, start, stop) in enumerate(ordered):
                    found = (right > left) & (left < stop) & (right > start)
                    if not found.any() or (claimed & found).any():
                        raise ValueError("SigLIP token offsets do not resolve a unique Subject mention")
                    if self.pointer_binding:
                        if (left[found].min() > start
                            or right[found].max() < stop):
                            raise ValueError("SigLIP token offsets truncate a Subject mention")
                        pointer_slots[i, j] = slot
                        pointer_tokens[i, j, : len(tokens)] = found
                    claimed |= found
                    mentions[i, slot, : len(tokens)] |= found
            result.update(
                change=features, change_mask=mask, subject_token_mask=mentions
            )
            if self.pointer_binding:
                result.update(pointer_slots=pointer_slots, pointer_token_mask=pointer_tokens)
        return result


class TextEncoder(nn.Module):
    """Native frozen SigLIP hidden states, including the final layer norm."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()

    @torch.inference_mode()
    def forward(self, blocks):
        return self.backbone(input_ids=blocks).last_hidden_state


class ImageEncoder(nn.Module):
    """Keep native patch tokens and the tower's global vector."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.patch_size = backbone.config.patch_size

    @torch.inference_mode()
    def forward(self, images):
        output = self.backbone(pixel_values=images)
        hw = tuple(size // self.patch_size for size in images.shape[-2:])
        return output.last_hidden_state, output.pooler_output, hw


def _encode_text_rows(tokenizer, encoder, texts, device):
    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    blocks, owners, lengths = [], [], []
    size = SIGLIP_CONTEXT_LENGTH - 1
    for i, ids in enumerate(encoded["input_ids"]):
        for start in range(0, max(1, len(ids)), size):
            chunk = ids[start : start + size]
            lengths.append(len(chunk))
            owners.append(i)
            blocks.append(chunk + [SIGLIP_EOS_ID] + [0] * (size - len(chunk)))
    tokens = (
        encoder(torch.tensor(blocks, dtype=torch.long, device=device)).float().cpu()
    )
    rows = [[] for _ in texts]
    for i, (owner, length) in enumerate(zip(owners, lengths, strict=True)):
        final = i + 1 == len(owners) or owners[i + 1] != owner
        rows[owner].append(tokens[i, : length + int(final)])
    return [
        (torch.cat(parts), torch.tensor([*offsets, (0, 0)], dtype=torch.long))
        for parts, offsets in zip(rows, encoded["offset_mapping"], strict=True)
    ]


def prepare_text_cache(
    cfg, samples, negatives, root, device, *, pointer_binding=False, selections=True
):
    storage = cfg.get("cache", {}).get("storage_dtype", "float16")
    if storage not in ("float16", "float32"):
        raise ValueError("cache.storage_dtype must be float16 or float32")
    policy = POINTER_TEXT_POLICY if pointer_binding else TEXT_POLICY
    signature = {"policy": policy, "dim": 768, "dtype": storage}
    root = Path(root)
    features = root / "features"
    features.mkdir(parents=True, exist_ok=True)
    index_path = root / "index.pt"
    keys = set()
    marker = root / ".building"
    runtime = numerical_runtime(device)
    if index_path.is_file():
        old = torch.load(index_path, map_location="cpu", weights_only=True)
        if not isinstance(old.get("cache_id"), str) or any(
            old.get(key) != value for key, value in signature.items()
        ):
            raise ValueError(
                "existing SigLIP text cache settings differ; use a new directory"
            )
        keys.update(old["keys"])
        cache_id = old["cache_id"]
    elif marker.is_file():
        cache_id = json.loads(marker.read_text())["cache_id"]
    else:
        cache_id = uuid4().hex
    signature["cache_id"] = cache_id
    texts = dict.fromkeys(
        text for sample in samples
        for text in QueryTextCache._texts(sample, selections, True, pointer_binding=pointer_binding)
    )
    parse = condition_pointers if pointer_binding else _condition_text
    texts.update(dict.fromkeys(parse(sample)[0] for sample in negatives))
    pending = []
    for text in texts:
        key = _text_key(text)
        if key in keys and (features / f"{key}.pt").is_file():
            continue
        path = features / f"{key}.pt"
        if path.is_file():
            row = torch.load(path, map_location="cpu", weights_only=True)
            if row.get("key") == key and row.get("signature") == signature:
                keys.add(key)
                continue
        pending.append((key, text))
    if (
        not pending
        and index_path.is_file()
        and not (root / ".building").exists()
        and keys == set(old["keys"])
    ):
        print(f"Using existing SigLIP text cache: {root}", flush=True)
        return
    if marker.is_file() and json.loads(marker.read_text()) != {
        "cache_id": cache_id,
        "runtime": runtime,
    }:
        raise ValueError("unfinished SigLIP text cache runtime differs")
    if pending and index_path.is_file() and old.get("runtime") != runtime:
        raise ValueError("use the original numerical runtime to extend this text cache")
    atomic_write_text(marker, json.dumps({"cache_id": cache_id, "runtime": runtime}))
    if pending:
        from transformers import AutoTokenizer, SiglipTextModel

        tokenizer = AutoTokenizer.from_pretrained(
            SIGLIP_MODEL, revision=SIGLIP_REVISION
        )
        backbone = SiglipTextModel.from_pretrained(
            SIGLIP_MODEL, revision=SIGLIP_REVISION
        )
        if (
            not tokenizer.is_fast
            or tokenizer.padding_side != "right"
            or tokenizer.pad_token_id != 0
            or tokenizer.eos_token_id != SIGLIP_EOS_ID
            or backbone.config.max_position_embeddings != SIGLIP_CONTEXT_LENGTH
        ):
            raise ValueError("unexpected native SigLIP 2 text policy")
        encoder = TextEncoder(backbone).to(device)
        for start in tqdm(range(0, len(pending), 64), desc="SigLIP text"):
            batch = pending[start : start + 64]
            rows = _encode_text_rows(
                tokenizer, encoder, [text for _, text in batch], device
            )
            for (key, _), (tokens, offsets) in zip(batch, rows, strict=True):
                save_torch(
                    {
                        "key": key,
                        "signature": signature,
                        "tokens": tokens.to(getattr(torch, storage)),
                        "offsets": offsets,
                    },
                    features / f"{key}.pt",
                )
                keys.add(key)
    save_torch({**signature, "runtime": runtime, "keys": sorted(keys)}, index_path)
    marker.unlink()


class IdentityHead(nn.Module):
    """Project reference-free person features to normalized identity embeddings."""

    def __init__(self, dim: int, identity_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, identity_dim)

    def forward(self, person: Tensor) -> Tensor:
        return F.normalize(self.proj(person).float(), dim=-1)
