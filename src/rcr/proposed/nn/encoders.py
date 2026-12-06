"""Frozen SigLIP 2 towers, token text cache and native pooled text vectors."""

import json
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from rcr.common.data import sample_selection_texts
from rcr.common.io import atomic_write_text
from rcr.common.runtime import numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.evaluation.provenance import digest_json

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
NATIVE_TEXT_POLICY = {
    "version": "siglip2-native-pooled-v1",
    "model": SIGLIP_MODEL,
    "revision": SIGLIP_REVISION,
    "tokenizer": "fast, add_special_tokens=False, truncation=False",
    "blocks": "63 content tokens + EOS(1), right-padded with 0 to 64",
    "pooling": "pooler_output per block, sum weighted by length incl. EOS, L2",
    "dtype": "float32",
    "empty_text": "zero vector",
}


def check_encoder_config(cfg: dict) -> None:
    image = cfg["image_encoder"]
    text = cfg.get("text_encoder", {})
    if (
        image["model"] != SIGLIP_MODEL
        or image.get("revision") != SIGLIP_REVISION
        or image.get("scene_size") != [256, 256]
        or text.get("model") != SIGLIP_MODEL
        or text.get("revision") != SIGLIP_REVISION
    ):
        raise ValueError("use the pinned SigLIP 2 Base/16-256 image and text towers")


def _text_key(text):
    return digest_json(text)


class QueryTextCache:
    """Frozen token features of Subject selection descriptions."""

    def __init__(self, root, *, lru_mib=256):
        self.root = Path(root)
        if (self.root / ".building").exists() or not (self.root / "index.pt").is_file():
            raise ValueError(
                "missing or incomplete SigLIP text cache; run --cache-stage text"
            )
        index = torch.load(
            self.root / "index.pt", map_location="cpu", weights_only=True
        )
        if (
            index.get("policy") != TEXT_POLICY
            or index.get("dim") != 768
            or index.get("dtype") not in ("float16", "float32")
            or not isinstance(index.get("cache_id"), str)
        ):
            raise ValueError("SigLIP text cache layout differs; use a new directory")
        self.dim = index["dim"]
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

    def validate_samples(self, samples):
        missing = {
            _text_key(text) for sample in samples for text in self._texts(sample)
        } - self.keys
        if missing:
            raise ValueError(
                f"{len(missing)} SigLIP text rows missing; run --cache-stage text"
            )

    @staticmethod
    def _texts(sample):
        yield from (text.casefold() for text in sample_selection_texts(sample))

    def batch(self, samples):
        subjects = max(len(row["subjects"]) for row in samples)
        active = (
            torch.arange(subjects)[None]
            < torch.tensor([len(row["subjects"]) for row in samples])[:, None]
        )
        rows = [
            [self._read(text)["tokens"] for text in self._texts(sample)]
            for sample in samples
        ]
        length = max(len(tokens) for row in rows for tokens in row)
        features = torch.zeros(len(rows), subjects, length, self.dim, dtype=self.dtype)
        mask = torch.zeros(len(rows), subjects, length, dtype=torch.bool)
        for i, row in enumerate(rows):
            for j, tokens in enumerate(row):
                features[i, j, : len(tokens)] = tokens
                mask[i, j, : len(tokens)] = True
        return {"subject_mask": active, "selections": features, "selection_mask": mask}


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


def prepare_text_cache(cfg, samples, root, device):
    """Token features of selection descriptions for the fallback grounding."""
    storage = cfg.get("cache", {}).get("storage_dtype", "float16")
    if storage not in ("float16", "float32"):
        raise ValueError("cache.storage_dtype must be float16 or float32")
    signature = {"policy": TEXT_POLICY, "dim": 768, "dtype": storage}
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
        text for sample in samples for text in QueryTextCache._texts(sample)
    )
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


def _native_tokenizer_model(device):
    from transformers import AutoTokenizer, SiglipTextModel

    tokenizer = AutoTokenizer.from_pretrained(
        SIGLIP_MODEL, revision=SIGLIP_REVISION, use_fast=True
    )
    model = SiglipTextModel.from_pretrained(SIGLIP_MODEL, revision=SIGLIP_REVISION)
    if (
        not tokenizer.is_fast
        or tokenizer.pad_token_id != 0
        or tokenizer.eos_token_id != SIGLIP_EOS_ID
        or model.config.max_position_embeddings != SIGLIP_CONTEXT_LENGTH
    ):
        raise ValueError("unexpected native SigLIP 2 text policy")
    return tokenizer, model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode_native_text(texts, device, *, batch_size=48, modules=None):
    """Pool the frozen text tower in ordered 63-token blocks; empty text is zero."""
    texts = list(texts)
    result = torch.zeros(len(texts), 768)
    present = [i for i, text in enumerate(texts) if text]
    if not present:
        return result
    tokenizer, model = modules or _native_tokenizer_model(device)
    encoded = tokenizer(
        [texts[i] for i in present],
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )["input_ids"]
    ids, weights, owners = [], [], []
    size = SIGLIP_CONTEXT_LENGTH - 1
    for i, line in enumerate(encoded):
        for start in range(0, max(1, len(line)), size):
            content = line[start : start + size]
            ids.append(content + [SIGLIP_EOS_ID] + [0] * (size - len(content)))
            weights.append(len(content) + 1)
            owners.append(i)
    pooled = torch.cat(
        [
            model(input_ids=batch.to(device)).pooler_output.float().cpu()
            for batch in torch.tensor(ids).split(batch_size)
        ]
    )
    out = torch.zeros(len(present), pooled.shape[-1])
    out.index_add_(0, torch.tensor(owners), pooled * torch.tensor(weights)[:, None])
    result[present] = F.normalize(out)
    return result


class NativeTextCache:
    """Native pooled, L2-normalized 768-dimensional text vectors keyed by text."""

    def __init__(self, root):
        self.root = Path(root)
        path = self.root / "index.pt"
        if (self.root / ".building").exists() or not path.is_file():
            raise ValueError(
                "missing or incomplete native text cache; run --cache-stage text"
            )
        index = torch.load(path, map_location="cpu", weights_only=True)
        if index.get("policy") != NATIVE_TEXT_POLICY or index["vectors"].shape != (
            len(index["texts"]),
            768,
        ):
            raise ValueError("native text cache layout differs; use a new directory")
        self.cache_id = index["cache_id"]
        self.runtime = index.get("runtime")
        self.texts = index["texts"]
        self.vectors = index["vectors"].float()
        self.rows = {text: i for i, text in enumerate(self.texts)}
        self.signature = {"policy": NATIVE_TEXT_POLICY, "cache_id": self.cache_id}

    @classmethod
    def from_vectors(cls, texts, vectors, *, cache_id, runtime=None):
        """In-memory cache with the same lookup contract (no files written)."""
        cache = cls.__new__(cls)
        cache.root = None
        cache.cache_id = cache_id
        cache.runtime = runtime
        cache.texts = list(texts)
        cache.vectors = vectors.float()
        cache.rows = {text: i for i, text in enumerate(cache.texts)}
        cache.signature = {"policy": NATIVE_TEXT_POLICY, "cache_id": cache_id}
        return cache

    def __contains__(self, text):
        return not text or text in self.rows

    def missing(self, texts):
        return sorted({text for text in texts if text not in self})

    def get(self, texts):
        missing = self.missing(texts)
        if missing:
            raise ValueError(
                f"{len(missing)} native prompts missing; run --cache-stage text"
            )
        result = torch.zeros(len(texts), 768)
        for i, text in enumerate(texts):
            if text:
                result[i] = self.vectors[self.rows[text]]
        return result


def prepare_native_text_cache(texts, root, device, *, batch_size=48):
    """Encode missing prompts and publish one index with every cached vector."""
    root = Path(root)
    texts = list(dict.fromkeys(text for text in texts if text))
    old_texts, old_vectors, cache_id, runtime = [], torch.zeros(0, 768), None, None
    if (root / "index.pt").is_file():
        cache = NativeTextCache(root)
        old_texts, old_vectors = list(cache.texts), cache.vectors
        cache_id, runtime = cache.cache_id, cache.runtime
    pending = [text for text in texts if text not in set(old_texts)]
    if not pending and old_texts:
        print(f"Using existing native text cache: {root}", flush=True)
        return NativeTextCache(root)
    current = numerical_runtime(device)
    if runtime is not None and pending and runtime != current:
        raise ValueError("use the original numerical runtime to extend this cache")
    root.mkdir(parents=True, exist_ok=True)
    vectors = encode_native_text(pending, device, batch_size=batch_size)
    save_torch(
        {
            "policy": NATIVE_TEXT_POLICY,
            "cache_id": cache_id or uuid4().hex,
            "runtime": current,
            "texts": [*old_texts, *pending],
            "vectors": torch.cat((old_vectors, vectors)),
        },
        root / "index.pt",
    )
    return NativeTextCache(root)
