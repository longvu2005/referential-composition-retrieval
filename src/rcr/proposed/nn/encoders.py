"""Shared encoders, query text preparation, and identity projection."""

import math
import re
from collections import OrderedDict
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rcr.common.data import sample_selection_texts

SUBJECT_MARKERS = {1: "Subject 1", 2: "Subject 2"}
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CLIP_CONTEXT_LENGTH = 77
TEXT_POLICY = {"context_length": CLIP_CONTEXT_LENGTH, "subjects": "native_spans"}
SIGLIP_MODEL = "google/siglip2-base-patch16-256"
SIGLIP_REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
SIGLIP_CONTEXT_LENGTH = 64
SIGLIP_EOS_ID = 1
SIGLIP_TEXT_POLICY = {
    "backbone": SIGLIP_MODEL,
    "context_length": SIGLIP_CONTEXT_LENGTH,
    "subjects": "native_spans",
    "normalization": "lowercase",
    "attention": "all_positions",
    "pooling": "last_position",
    "long_text": "ordered_blocks_content_weighted_pooling",
}


def text_lora_settings(settings: dict | None = None) -> dict:
    """Resolve the late-block text adapters, including frozen legacy configs."""
    defaults = {"enabled": False, "last_layers": 2, "rank": 8, "alpha": 16}
    if settings is None:
        return defaults
    if not isinstance(settings, dict) or settings.keys() - defaults.keys():
        raise ValueError("model.text_lora accepts enabled, last_layers, rank and alpha")
    result = {**defaults, **settings}
    if type(result["enabled"]) is not bool:
        raise ValueError("model.text_lora.enabled must be true or false")
    for key in ("last_layers", "rank"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"model.text_lora.{key} must be a positive integer")
    alpha = result["alpha"]
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("model.text_lora.alpha must be finite and positive")
    return result


def check_clip_config(cfg: dict) -> None:
    """Validate the pinned encoder pair for archived CLIP runs."""
    image = cfg["image_encoder"]
    if (
        image["model"] != CLIP_MODEL
        or cfg["model"]["text_model"] != CLIP_MODEL
        or image.get("revision") != CLIP_REVISION
    ):
        raise ValueError(
            "image and text must use the same pinned CLIP ViT-B/32 checkpoint"
        )
    if image.get("scene_size") != [224, 224]:
        raise ValueError("CLIP ViT-B/32 scene_size must be [224, 224]")


def check_encoder_config(cfg: dict) -> None:
    image = cfg["image_encoder"]
    if image["model"] == CLIP_MODEL:
        check_clip_config(cfg)
        return
    if (
        image["model"] != SIGLIP_MODEL
        or cfg["model"]["text_model"] != SIGLIP_MODEL
        or image.get("revision") != SIGLIP_REVISION
        or image.get("scene_size") != [256, 256]
    ):
        raise ValueError(
            "use the same pinned SigLIP 2 Base/16-256 checkpoint for image and text"
        )


def load_text_modules(
    model_name: str,
    dim: int,
    device: torch.device | str,
    *,
    tokenizer_source=None,
    revision: str | None = None,
    cache_mib: int = 0,
    lora: dict | None = None,
    train_amp: bool = False,
):
    """Load the text tower paired with the configured scene encoder."""
    siglip = model_name == SIGLIP_MODEL
    if not siglip and model_name != CLIP_MODEL:
        raise ValueError(f"unsupported text encoder: {model_name}")
    expected = SIGLIP_REVISION if siglip else CLIP_REVISION
    revision = revision or expected
    if revision != expected:
        raise ValueError("text revision differs from the pinned image/text pair")
    if siglip:
        from transformers import AutoTokenizer, SiglipTextModel

        tokenizer_class, model_class = AutoTokenizer, SiglipTextModel
    else:
        from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

        tokenizer_class, model_class = CLIPTokenizerFast, CLIPTextModelWithProjection
    tokenizer = tokenizer_class.from_pretrained(
        tokenizer_source or model_name,
        **({} if tokenizer_source is not None else {"revision": revision}),
    )
    if tokenizer.padding_side != "right":
        raise ValueError("the text tower requires right padding")
    if siglip:
        if (
            not tokenizer.is_fast
            or tokenizer.pad_token_id != 0
            or tokenizer.eos_token_id != SIGLIP_EOS_ID
        ):
            raise ValueError(
                "SigLIP 2 requires its pinned fast tokenizer and special IDs"
            )
        tokenizer.model_max_length = SIGLIP_CONTEXT_LENGTH
    # Loading the frozen CPU backbone must not advance initialization of RCR
    # projections or adapters, even when the loader initializes temporary weights.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        backbone = model_class.from_pretrained(model_name, revision=revision)
    length = SIGLIP_CONTEXT_LENGTH if siglip else CLIP_CONTEXT_LENGTH
    if backbone.config.max_position_embeddings != length:
        raise ValueError(f"text checkpoint must support exactly {length} positions")
    encoder = TextEncoder(
        backbone, dim, cache_mib=cache_mib, lora=lora, train_amp=train_amp
    )
    return tokenizer, encoder.to(device)


def text_encoder_state(text_encoder: "TextEncoder", tokenizer) -> dict:
    """Store the learned text weights and their encoding policy."""
    del tokenizer
    state = {
        "projection": text_encoder.proj.state_dict(),
        "text_policy": dict(text_encoder.text_policy),
    }
    if text_encoder.lora["enabled"]:
        state["lora"] = {
            "settings": dict(text_encoder.lora),
            "weights": {
                name: param.detach()
                for name, param in text_encoder.named_lora_parameters()
            },
        }
    return state


def validate_text_encoder_state(
    state: dict, lora: dict, text_policy: dict = TEXT_POLICY
) -> None:
    """Check the text checkpoint contract before loading the backbone."""
    if not isinstance(state, dict) or state.get("text_policy") != text_policy:
        raise ValueError("text checkpoint uses a different tokenizer or pooling policy")
    expected = {"projection", "text_policy"}
    if lora["enabled"]:
        expected.add("lora")
        saved = state.get("lora")
        if not isinstance(saved, dict) or saved.get("settings") != lora:
            raise ValueError("text LoRA settings differ from the checkpoint")
        if saved.keys() != {"settings", "weights"} or not isinstance(
            saved["weights"], dict
        ):
            raise ValueError("text LoRA checkpoint must contain adapter weights")
    elif "lora" in state:
        raise ValueError("text LoRA is disabled but the checkpoint has adapters")
    if state.keys() != expected or not isinstance(state["projection"], dict):
        raise ValueError("text checkpoint has invalid projection or state keys")


def load_text_encoder_state(
    text_encoder: "TextEncoder", tokenizer, state: dict
) -> None:
    del tokenizer
    validate_text_encoder_state(state, text_encoder.lora, text_encoder.text_policy)
    parameters = dict(text_encoder.named_lora_parameters())
    weights = state["lora"]["weights"] if text_encoder.lora["enabled"] else {}
    if weights.keys() != parameters.keys():
        raise ValueError("text LoRA checkpoint has incompatible parameter keys")
    for name, param in parameters.items():
        value = weights[name]
        if not isinstance(value, Tensor) or value.shape != param.shape:
            raise ValueError(f"text LoRA checkpoint has invalid shape for {name}")
    text_encoder.proj.load_state_dict(state["projection"])
    with torch.no_grad():
        for name, param in parameters.items():
            param.copy_(weights[name])


class QueryTextCache:
    """CPU token IDs only. Text adapters and projection run on each forward."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.context_length = getattr(
            tokenizer, "model_max_length", CLIP_CONTEXT_LENGTH
        )
        if self.context_length != SIGLIP_CONTEXT_LENGTH:
            self.context_length = CLIP_CONTEXT_LENGTH
        self.rows: dict[tuple, dict] = {}
        self.stats = dict.fromkeys(
            (
                "selection_texts",
                "selection_truncated",
                "change_texts",
                "change_truncated",
            ),
            0,
        )
        if self.context_length == SIGLIP_CONTEXT_LENGTH:
            self.stats.update(selection_chunked=0, change_chunked=0)

    @staticmethod
    def _key(sample: dict) -> tuple:
        return (
            sample["final_desc"],
            sample["final_change"],
            tuple(int(x["subject_id"]) for x in sample["subjects"]),
        )

    def prepare(self, samples: list[dict]) -> None:
        missing = {
            self._key(sample): sample
            for sample in samples
            if self._key(sample) not in self.rows
        }
        for key, sample in missing.items():
            row_stats = dict.fromkeys(self.stats, 0)
            texts = [*sample_selection_texts(sample), sample["final_change"]]
            if self.context_length == SIGLIP_CONTEXT_LENGTH:
                texts = [text.lower() for text in texts]
            encoded = self.tokenizer(
                texts,
                padding=False,
                truncation=False,
                return_offsets_mapping=True,
                return_attention_mask=False,
                verbose=False,
            )
            ids_rows, offset_rows = [], []
            for j, (ids, offsets) in enumerate(
                zip(encoded["input_ids"], encoded["offset_mapping"], strict=True)
            ):
                kind = "change" if j == len(texts) - 1 else "selection"
                row_stats[f"{kind}_texts"] += 1
                if len(ids) > self.context_length:
                    if self.context_length == SIGLIP_CONTEXT_LENGTH:
                        row_stats[f"{kind}_chunked"] += 1
                    else:
                        row_stats[f"{kind}_truncated"] += 1
                        stop = self.context_length - 1
                        ids = [*ids[:stop], self.tokenizer.eos_token_id]
                        offsets = [*offsets[:stop], (0, 0)]
                ids_rows.append(torch.tensor(ids, dtype=torch.long))
                offset_rows.append(offsets)
            subject_ids = [int(x["subject_id"]) for x in sample["subjects"]]
            positions = []
            for sid in subject_ids:
                spans = [
                    m.span()
                    for m in re.finditer(
                        rf"\bSubject\s+{sid}\b", texts[-1], re.IGNORECASE
                    )
                ]
                # A clipped "Subject" prefix alone must not count as a full role.
                spans = [
                    (a, b)
                    for a, b in spans
                    if any(left <= a < right for left, right in offset_rows[-1])
                    and any(left < b <= right for left, right in offset_rows[-1])
                ]
                found = [
                    i
                    for i, (left, right) in enumerate(offset_rows[-1])
                    if right > left and any(left < b and right > a for a, b in spans)
                ]
                if not found:
                    raise ValueError(
                        f"{sample['sample_id']}: Subject {sid} is absent or truncated "
                        + (
                            f"from CLIP's {self.context_length}-token change; "
                            "shorten the public change text"
                            if self.context_length == CLIP_CONTEXT_LENGTH
                            else "from the SigLIP change text"
                        )
                    )
                positions.append(torch.tensor(found, dtype=torch.long))
            self.rows[key] = {
                "selections": ids_rows[:-1],
                "change": ids_rows[-1],
                "positions": positions,
                "subject_ids": subject_ids,
                "text_stats": row_stats,
            }
            for name, count in row_stats.items():
                self.stats[name] += count

    def statistics(self, samples: list[dict]) -> dict:
        """Report this query set, independently of earlier visits to the cache."""
        self.prepare(samples)
        return {
            name: sum(self.rows[self._key(s)]["text_stats"][name] for s in samples)
            for name in self.stats
        }

    def batch(self, samples: list[dict]) -> dict[str, Tensor]:
        self.prepare(samples)
        rows = [self.rows[self._key(sample)] for sample in samples]
        b, subjects = len(rows), len(rows[0]["subject_ids"])
        if any(len(row["subject_ids"]) != subjects for row in rows):
            raise ValueError("text batches require equal Subject counts")
        left = getattr(self.tokenizer, "padding_side", "right") == "left"
        pad = getattr(self.tokenizer, "pad_token_id", 0)

        def padded(sequences):
            length = max(map(len, sequences))
            ids = torch.full((len(sequences), length), pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            offsets = []
            for i, sequence in enumerate(sequences):
                offset = length - len(sequence) if left else 0
                ids[i, offset : offset + len(sequence)] = sequence
                mask[i, offset : offset + len(sequence)] = 1
                offsets.append(offset)
            return ids, mask, offsets

        selection_ids, selection_mask, _ = padded(
            [tokens for row in rows for tokens in row["selections"]]
        )
        change_ids, change_mask, offsets = padded([row["change"] for row in rows])
        subject_pos = torch.empty(b, subjects, dtype=torch.long)
        mentions = torch.zeros(b, subjects, change_ids.shape[1], dtype=torch.bool)
        for n, row in enumerate(rows):
            for j, positions in enumerate(row["positions"]):
                positions = positions + offsets[n]
                subject_pos[n, j] = positions[0]
                mentions[n, j, positions] = True
        return {
            "selection_ids": selection_ids,
            "selection_mask": selection_mask,
            "change_ids": change_ids,
            "change_mask": change_mask,
            "subject_pos": subject_pos,
            "subject_token_mask": mentions,
            "subject_ids": torch.tensor([row["subject_ids"] for row in rows]),
        }


def encode_tokenized_text(
    tokens: dict[str, Tensor], text_encoder: nn.Module, device: torch.device | str
) -> dict[str, Tensor]:
    """Return condition tokens and the native global text embedding."""
    b, subjects = tokens["subject_ids"].shape
    selections, selection_mask, _ = text_encoder(
        tokens["selection_ids"], tokens["selection_mask"]
    )
    change, change_mask, change_global = text_encoder(
        tokens["change_ids"], tokens["change_mask"]
    )
    return {
        "selections": selections.reshape(b, subjects, *selections.shape[1:]),
        "selection_mask": selection_mask.reshape(b, subjects, -1),
        "change": change,
        "change_global": change_global,
        "change_mask": change_mask,
        **{
            key: tokens[key].to(device, non_blocking=True)
            for key in ("subject_pos", "subject_token_mask", "subject_ids")
        },
    }


def encode_query_text(
    samples: list[dict],
    tokenizer,
    text_encoder: nn.Module,
    device: torch.device | str,
    *,
    text_cache: QueryTextCache | None = None,
) -> dict[str, Tensor]:
    cache = text_cache if text_cache is not None else QueryTextCache(tokenizer)
    return encode_tokenized_text(cache.batch(samples), text_encoder, device)


class ImageEncoder(nn.Module):
    """Keep native patch tokens and the tower's global vector."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.patch_size = backbone.config.patch_size
        self.siglip = (
            getattr(backbone.config, "model_type", None) == "siglip_vision_model"
        )

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, tuple[int, int]]:
        output = self.backbone(pixel_values=images)
        patch_hw = (
            images.shape[-2] // self.patch_size,
            images.shape[-1] // self.patch_size,
        )
        if self.siglip:
            patches, global_embedding = output.last_hidden_state, output.pooler_output
        else:
            patches, global_embedding = (
                output.last_hidden_state[:, 1:],
                output.image_embeds,
            )
        if patches.shape[1] != patch_hw[0] * patch_hw[1]:
            raise ValueError("patch grid differs from the preprocessed image")
        return patches, global_embedding, patch_hw


class _LoRALinear(nn.Module):
    """Add a low-rank update to a frozen attention projection."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        # Initialize on CPU so adding adapters never changes the main model's RNG.
        initial = torch.empty(rank, base.in_features, device="cpu", dtype=torch.float32)
        nn.init.kaiming_uniform_(initial, a=math.sqrt(5))
        self.lora_a = nn.Parameter(initial.to(base.weight))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))

    def forward(self, value: Tensor) -> Tensor:
        update = F.linear(F.linear(value, self.lora_a), self.lora_b)
        return torch.add(self.base(value), update, alpha=self.scaling)


class TextEncoder(nn.Module):
    """Cache the frozen text prefix and recompute the learned text path."""

    def __init__(
        self,
        backbone: nn.Module,
        dim: int,
        *,
        cache_mib: int = 0,
        lora: dict | None = None,
        train_amp: bool = False,
    ) -> None:
        super().__init__()
        if type(cache_mib) is not int or cache_mib < 0:
            raise ValueError("cache.text_lru_mib must be a nonnegative integer")
        self.backbone = backbone.requires_grad_(False).eval()
        self.siglip = (
            getattr(backbone.config, "model_type", None) == "siglip_text_model"
        )
        self.text_policy = SIGLIP_TEXT_POLICY if self.siglip else TEXT_POLICY
        self.context_length = self.text_policy["context_length"]
        token_dim = (
            backbone.config.hidden_size
            if self.siglip
            else backbone.config.projection_dim
        )
        self.global_dim = (
            backbone.text_model.head.out_features if self.siglip else token_dim
        )
        self.proj = nn.Linear(token_dim, dim)
        self.lora = text_lora_settings(lora)
        self.train_amp = train_amp
        self._lora_start = None
        if self.lora["enabled"]:
            layers = backbone.text_model.encoder.layers
            self._lora_start = len(layers) - self.lora["last_layers"]
            if self._lora_start < 0:
                raise ValueError(
                    "model.text_lora.last_layers exceeds text encoder depth"
                )
            if self.lora["rank"] > backbone.config.hidden_size:
                raise ValueError("model.text_lora.rank exceeds text encoder width")
            with torch.random.fork_rng(devices=[]):
                for index in range(self._lora_start, len(layers)):
                    attention = layers[index].self_attn
                    for name in ("q_proj", "v_proj"):
                        setattr(
                            attention,
                            name,
                            _LoRALinear(
                                getattr(attention, name),
                                self.lora["rank"],
                                self.lora["alpha"],
                            ),
                        )

        # The LRU stores only states from layers with frozen weights.
        self._hidden: OrderedDict[tuple, Tensor] = OrderedDict()
        self._hidden_limit = cache_mib * 1024**2
        self._hidden_bytes = 0

    def named_lora_parameters(self):
        """Enumerate all adapter weights for serialization and optimization."""
        return (
            (name, param)
            for name, param in self.backbone.named_parameters()
            if name.rsplit(".", 1)[-1] in {"lora_a", "lora_b"}
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        self._hidden.clear()
        self._hidden_bytes = 0
        super()._load_from_state_dict(*args, **kwargs)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return context tokens, valid mask and the encoder's native pooled vector."""
        width = input_ids.shape[1]
        if width > self.context_length:
            if self.siglip:
                return self._encode_long_siglip(input_ids, attention_mask)
            raise ValueError(f"text exceeds its {self.context_length}-token limit")
        device = self.proj.weight.device
        valid = attention_mask.to(device, dtype=torch.bool, non_blocking=True)
        if self.siglip:
            # SigLIP attends to the whole padded sequence and pools position 63.
            # RCR still uses a content mask when choosing the context tokens.
            pad = (0, self.context_length - width)
            input_ids, attention_mask = (
                F.pad(input_ids, pad),
                F.pad(attention_mask, pad),
            )
        tokens = self._encode_frozen(input_ids, attention_mask)
        if self.siglip or self._lora_start is not None:
            amp = self.train_amp and self.training and device.type == "cuda"
            with torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext():
                text_model = self.backbone.text_model
                if self._lora_start is not None:
                    tokens = self._run_layers(
                        tokens,
                        attention_mask.to(device),
                        range(self._lora_start, len(text_model.encoder.layers)),
                    )
                    tokens = text_model.final_layer_norm(tokens)
                    if not self.siglip:
                        tokens = self.backbone.text_projection(tokens)
                if self.siglip:
                    pooled = text_model.head(tokens[:, -1])
            tokens = tokens.to(self.proj.weight.dtype)
        if self.siglip:
            return self.proj(tokens[:, :width]), valid, pooled.float()
        # CLIP's eos_token_id=2 convention pools the highest token ID in each row.
        if self.backbone.config.eos_token_id == 2:
            eot = input_ids.int().argmax(-1)
        else:
            eot = (input_ids == self.backbone.config.eos_token_id).int().argmax(-1)
        pooled = tokens[
            torch.arange(len(tokens), device=tokens.device),
            eot.to(device, non_blocking=True),
        ]
        return (
            self.proj(tokens),
            valid,
            pooled.float(),
        )

    def _encode_long_siglip(self, input_ids, attention_mask):
        """Keep all content tokens while using the pretrained position table."""
        width = input_ids.shape[1]
        rows, globals_ = [], []
        for ids, length in zip(input_ids, attention_mask.sum(1).tolist(), strict=True):
            if length <= self.context_length:
                short = max(length, 1)
                tokens, _, pooled = self(
                    ids[None, :short], attention_mask.new_ones((1, short))
                )
                row = tokens[0]
            else:
                chunks = ids[: length - 1].split(self.context_length - 1)
                blocks = ids.new_zeros((len(chunks), self.context_length))
                mask = attention_mask.new_zeros(blocks.shape)
                lengths = [len(chunk) for chunk in chunks]
                for n, (chunk, size) in enumerate(zip(chunks, lengths, strict=True)):
                    blocks[n, :size] = chunk
                    blocks[n, size] = SIGLIP_EOS_ID
                    mask[n, : size + 1] = 1
                tokens, _, embeddings = self(blocks, mask)
                row = torch.cat(
                    [tokens[n, :size] for n, size in enumerate(lengths)]
                    + [tokens[-1, lengths[-1] : lengths[-1] + 1]]
                )
                weights = embeddings.new_tensor(lengths)
                pooled = (embeddings * weights[:, None]).sum(0, keepdim=True) / sum(
                    lengths
                )
            rows.append(F.pad(row, (0, 0, 0, width - len(row))))
            globals_.append(pooled)
        return (
            torch.stack(rows),
            attention_mask.to(device=rows[0].device, dtype=torch.bool),
            torch.cat(globals_),
        )

    def _encode_frozen(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        device = self.proj.weight.device
        # Both training and retrieval run the frozen prefix in the same mode.
        with (
            torch.inference_mode(False),
            torch.no_grad(),
            torch.autocast(device.type, enabled=False),
        ):
            return self._cached_backbone(input_ids, attention_mask)

    def _run_layers(
        self, hidden: Tensor, attention_mask: Tensor, indices: range
    ) -> Tensor:
        from transformers.modeling_attn_mask_utils import (
            _create_4d_causal_attention_mask,
            _prepare_4d_attention_mask,
        )

        layers = self.backbone.text_model.encoder.layers
        if self.siglip:
            for index in indices:
                output = layers[index](hidden, attention_mask=None)
                hidden = output[0] if isinstance(output, tuple) else output
            return hidden
        # CLIP eager/SDPA add the same masks in every block. Combine them once.
        mask = _prepare_4d_attention_mask(attention_mask, hidden.dtype)
        causal = _create_4d_causal_attention_mask(
            hidden.shape[:2], hidden.dtype, device=hidden.device
        )
        if causal is not None:
            mask = mask + causal
        for index in indices:
            hidden = layers[index](
                hidden, attention_mask=mask, causal_attention_mask=None
            )[0]
        return hidden

    def _frozen_tokens(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        if self._lora_start is None:
            return self._backbone_tokens(input_ids, attention_mask)
        hidden = self.backbone.text_model.embeddings(input_ids=input_ids)
        return self._run_layers(hidden, attention_mask, range(self._lora_start))

    def _backbone_tokens(self, input_ids, attention_mask):
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=None if self.siglip else attention_mask
        ).last_hidden_state
        return hidden if self.siglip else self.backbone.text_projection(hidden)

    @torch.no_grad()
    def _cached_backbone(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        device = self.proj.weight.device
        backbone_dtype = next(self.backbone.parameters()).dtype
        width = input_ids.shape[1]
        keys = []
        for ids, mask in zip(input_ids.tolist(), attention_mask.tolist(), strict=True):
            length = sum(bool(value) for value in mask)
            # Preserve positions and masked interior IDs for left/irregular masks.
            if (
                not self.siglip
                and length
                and all(mask[:length])
                and not any(mask[length:])
            ):
                ids, mask = ids[:length], mask[:length]
            keys.append((device, backbone_dtype, tuple(ids), tuple(mask)))

        hits, missing = {}, {}
        for key in keys:
            if key in self._hidden:
                self._hidden.move_to_end(key)
                hits[key] = self._hidden[key]
            else:
                missing[key] = None

        values = {}
        if missing:
            # Batch the transfers, but give every frozen forward identical geometry.
            def padded(rows):
                return torch.tensor(
                    [row + (0,) * (self.context_length - len(row)) for row in rows],
                    dtype=torch.long,
                ).to(device, non_blocking=True)

            ids = padded(key[-2] for key in missing)
            masks = padded(key[-1] for key in missing)
            rows = []
            for i, key in enumerate(missing):
                length = len(key[-1])
                states = self._frozen_tokens(ids[i : i + 1], masks[i : i + 1])
                row = states[0, :length]
                rows.append(F.pad(row, (0, 0, 0, width - length)))
            fresh = torch.stack(rows)
            if self._hidden_limit:
                for key, row in zip(missing, fresh.cpu(), strict=True):
                    row = row[: len(key[-1])]
                    size = row.numel() * row.element_size()
                    if size <= self._hidden_limit:
                        while self._hidden_bytes + size > self._hidden_limit:
                            _, removed = self._hidden.popitem(last=False)
                            self._hidden_bytes -= (
                                removed.numel() * removed.element_size()
                            )
                        self._hidden[key] = row.clone()
                        self._hidden_bytes += size
            if len(missing) == len(keys):
                return fresh
            values.update(zip(missing, fresh, strict=True))

        if hits:
            rows = [
                row if len(row) == width else F.pad(row, (0, 0, 0, width - len(row)))
                for row in hits.values()
            ]
            uploaded = torch.stack(rows).to(device, non_blocking=True)
            if len(hits) == len(keys):
                return uploaded
            values.update(zip(hits, uploaded, strict=True))
        return torch.stack([values[key] for key in keys])


class IdentityHead(nn.Module):
    """Project reference-free person features to normalized identity embeddings."""

    def __init__(self, dim: int, identity_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, identity_dim)

    def forward(self, person: Tensor) -> Tensor:
        return F.normalize(self.proj(person).float(), dim=-1)
