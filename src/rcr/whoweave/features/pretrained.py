"""Read SigLIP trained constants from exact pinned model bytes, never from YAML."""

import json
from pathlib import Path

import torch


def _tokenizer_eos(tokenizer_config_path, tokenizer_path):
    """Resolve EOS from the pinned Gemma vocabulary, never SiglipTextConfig."""
    from rcr.whoweave.features.encoders import SIGLIP_EOS_ID

    settings = json.loads(tokenizer_config_path.read_text())
    tokenizer = json.loads(tokenizer_path.read_text())
    token = settings["eos_token"]
    eos = tokenizer["model"]["vocab"].get(token)
    added = [t for t in tokenizer["added_tokens"] if t["content"] == token]
    if (
        type(eos) is not int
        or eos != SIGLIP_EOS_ID
        or len(added) != 1
        or added[0]["id"] != eos
        or not added[0]["special"]
    ):
        raise ValueError("pinned tokenizer EOS differs from native text contract")
    return eos


def read_pretrained_constants(cfg):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    settings = cfg["image_encoder"]
    kwargs = {"repo_id": settings["model"], "revision": settings["revision"]}
    config_path = Path(hf_hub_download(filename="config.json", **kwargs))
    model_path = Path(hf_hub_download(filename="model.safetensors", **kwargs))
    tokenizer_config_path = Path(
        hf_hub_download(filename="tokenizer_config.json", **kwargs)
    )
    tokenizer_path = Path(hf_hub_download(filename="tokenizer.json", **kwargs))
    model_config = json.loads(config_path.read_text())
    vision, text = model_config["vision_config"], model_config["text_config"]
    with safe_open(model_path, framework="pt", device="cpu") as model:
        # Snapshot configs omit defaults. Read tensor metadata without loading
        # the large encoder weights or trusting Transformers class defaults.
        patch = model.get_slice(
            "vision_model.embeddings.patch_embedding.weight"
        ).get_shape()
        positions = model.get_slice(
            "vision_model.embeddings.position_embedding.weight"
        ).get_shape()
        expected_patch = cfg["evidence"]["scene_tokens"]["patch_size"]
        image_size = vision["image_size"]
        if (
            patch != [768, 3, expected_patch, expected_patch]
            or cfg["image_encoder"]["input_size"] != [image_size, image_size]
            or image_size % expected_patch
            or positions != [(image_size // expected_patch) ** 2, 768]
            or vision.get("hidden_size", patch[0]) != patch[0]
            or vision.get("patch_size", patch[2]) != patch[2]
            or text.get("hidden_size", patch[0]) != patch[0]
        ):
            raise ValueError(
                "pinned pretrained model geometry differs from encoder contract"
            )
        logit_scale = model.get_tensor("logit_scale").float()
        logit_bias = model.get_tensor("logit_bias").float()
    if not torch.isfinite(logit_scale) or not torch.isfinite(logit_bias):
        raise ValueError("non-finite pinned SigLIP constants")
    eos = _tokenizer_eos(tokenizer_config_path, tokenizer_path)
    if text.get("eos_token_id", eos) != eos:
        raise ValueError("explicit model EOS differs from pinned tokenizer")
    return {
        "model": settings["model"],
        "revision": settings["revision"],
        "scene_logit_scale": float(logit_scale.exp()),
        "logit_scale": logit_scale,
        "logit_bias": logit_bias,
        "eos_token_id": eos,
        "patch_size": patch[2],
        "hidden_size": patch[0],
    }, [config_path, model_path, tokenizer_config_path, tokenizer_path]


def record_pretrained_constants(cfg):
    from rcr.whoweave.evidence.fitted import load_phase, phase_path, publish_phase

    if phase_path(cfg, "pretrained").exists():
        return load_phase(cfg, "pretrained")
    values, files = read_pretrained_constants(cfg)
    return publish_phase(
        cfg,
        "pretrained",
        values,
        files,
        details={"origin": "pinned pretrained tensors, no dataset fitting"},
    )
