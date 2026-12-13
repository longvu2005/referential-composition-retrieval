"""Encode frozen SigLIP 2 images and text into pooled vectors."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rcr.common.runtime import numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.whoweave import PUBLIC_TEXT_POLICY
from rcr.whoweave.features.public_text import CAPTION_WRAPPER

SIGLIP_MODEL = "google/siglip2-base-patch16-256"
SIGLIP_REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
SIGLIP_CONTEXT_LENGTH = 64
SIGLIP_EOS_ID = 1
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

CAPTION_TEXT_POLICY = {
    **NATIVE_TEXT_POLICY,
    "text_policy": PUBLIC_TEXT_POLICY,
    "wrapper": CAPTION_WRAPPER,
}


def check_encoder_config(cfg: dict) -> None:
    """Validate the pinned SigLIP image/text model and revision contract."""
    image = cfg["image_encoder"]
    text = cfg["text_encoder"]
    if (
        image["model"] != SIGLIP_MODEL
        or image.get("revision") != SIGLIP_REVISION
        or image.get("input_size") != [256, 256]
        or text.get("model") != SIGLIP_MODEL
        or text.get("revision") != SIGLIP_REVISION
    ):
        raise ValueError("use the pinned SigLIP 2 Base/16-256 image and text towers")


class FrozenImageEncoder(nn.Module):
    """Keep native patch tokens and the tower's global vector."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.patch_size = backbone.config.patch_size

    @torch.inference_mode()
    def forward(self, images: Tensor) -> Tensor:
        """Compute this component from its packed input tensors."""
        output = self.backbone(pixel_values=images)
        hw = tuple(size // self.patch_size for size in images.shape[-2:])
        return output.last_hidden_state, output.pooler_output, hw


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
def encode_native_text(
    texts: list[str], device: str | torch.device, *, batch_size: int = 48
) -> Tensor:
    """Pool the frozen text tower in ordered 63-token blocks; empty text is zero."""
    texts = list(texts)
    result = torch.zeros(len(texts), 768)
    present = [i for i, text in enumerate(texts) if text]
    if not present:
        return result
    tokenizer, model = _native_tokenizer_model(device)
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


class PooledTextCache:
    """Native pooled, L2-normalized 768-dimensional text vectors keyed by text."""

    def __init__(self, root):
        self.root = Path(root)
        path = self.root / "index.pt"
        if (self.root / ".building").exists() or not path.is_file():
            raise ValueError("missing or incomplete native text cache; run --part text")
        index = torch.load(path, map_location="cpu", weights_only=True)
        if index.get("policy") != CAPTION_TEXT_POLICY or index["vectors"].shape != (
            len(index["texts"]),
            768,
        ):
            raise ValueError(
                "caption text policy or cache layout differs; use a new directory"
            )
        self.cache_id = index["cache_id"]
        self.runtime = index.get("runtime")
        self.texts = index["texts"]
        self.vectors = index["vectors"].float()
        self.rows = {text: i for i, text in enumerate(self.texts)}
        from rcr.common.torch_io import tensor_digest

        self.signature = {
            "policy": CAPTION_TEXT_POLICY,
            "cache_id": self.cache_id,
            "content_sha256": tensor_digest(
                {"texts": self.texts, "vectors": self.vectors}
            ),
        }

    @classmethod
    def from_vectors(
        cls, texts: list[str], vectors: Tensor, *, cache_id: str
    ) -> PooledTextCache:
        """In-memory cache with the same lookup contract (no files written)."""
        cache = cls.__new__(cls)
        cache.root = None
        cache.cache_id = cache_id
        cache.runtime = None
        cache.texts = list(texts)
        cache.vectors = vectors.float()
        cache.rows = {text: i for i, text in enumerate(cache.texts)}
        cache.signature = {"policy": CAPTION_TEXT_POLICY, "cache_id": cache_id}
        return cache

    def __contains__(self, text):
        return not text or text in self.rows

    def missing(self, texts: list[str]) -> list[str]:
        """Return uncached public text strings in stable order."""
        return sorted({text for text in texts if text not in self})

    def get(self, texts: list[str]) -> Tensor:
        """Read pooled native text vectors [texts, 768]."""
        missing = self.missing(texts)
        if missing:
            raise ValueError(f"{len(missing)} native prompts missing; run --part text")
        result = torch.zeros(len(texts), 768)
        for i, text in enumerate(texts):
            if text:
                result[i] = self.vectors[self.rows[text]]
        return result


def build_pooled_text_cache(
    texts: list[str],
    root: str | Path,
    device: str | torch.device,
    *,
    batch_size: int = 48,
) -> None:
    """Encode missing prompts and publish one index with every cached vector."""
    root = Path(root)
    texts = list(dict.fromkeys(text for text in texts if text))
    old_texts, old_vectors, cache_id, runtime = [], torch.zeros(0, 768), None, None
    if (root / "index.pt").is_file():
        cache = PooledTextCache(root)
        old_texts, old_vectors = list(cache.texts), cache.vectors
        cache_id, runtime = cache.cache_id, cache.runtime
    pending = [text for text in texts if text not in set(old_texts)]
    if not pending and old_texts:
        print(f"Using existing native text cache: {root}", flush=True)
        return PooledTextCache(root)
    current = numerical_runtime(device)
    if runtime is not None and pending and runtime != current:
        raise ValueError("use the original numerical runtime to extend this cache")
    root.mkdir(parents=True, exist_ok=True)
    vectors = encode_native_text(pending, device, batch_size=batch_size)
    save_torch(
        {
            "policy": CAPTION_TEXT_POLICY,
            "cache_id": cache_id or uuid4().hex,
            "runtime": current,
            "texts": [*old_texts, *pending],
            "vectors": torch.cat((old_vectors, vectors)),
        },
        root / "index.pt",
    )
    return PooledTextCache(root)


def image_encoder_record(cfg: dict) -> dict:
    """Encode current settings in the pinned frozen-cache record layout."""
    image = cfg["image_encoder"]
    return {
        "model": image["model"],
        "revision": image["revision"],
        "scene_size": image["input_size"],
    }
