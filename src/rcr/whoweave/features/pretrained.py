"""Read SigLIP trained constants from exact pinned model bytes, never from YAML."""

import json
from pathlib import Path

import torch


def read_pretrained_constants(cfg):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    settings = cfg["image_encoder"]
    kwargs = {"repo_id": settings["model"], "revision": settings["revision"]}
    config_path = Path(hf_hub_download(filename="config.json", **kwargs))
    model_path = Path(hf_hub_download(filename="model.safetensors", **kwargs))
    model_config = json.loads(config_path.read_text())
    vision, text = model_config["vision_config"], model_config["text_config"]
    if (
        vision["hidden_size"] != 768
        or vision["patch_size"] != cfg["evidence"]["scene_tokens"]["patch_size"]
        or vision["image_size"] != cfg["image_encoder"]["input_size"][0]
    ):
        raise ValueError(
            "pinned pretrained model geometry differs from encoder contract"
        )
    with safe_open(model_path, framework="pt", device="cpu") as model:
        logit_scale = model.get_tensor("logit_scale").float()
        logit_bias = model.get_tensor("logit_bias").float()
    if not torch.isfinite(logit_scale) or not torch.isfinite(logit_bias):
        raise ValueError("non-finite pinned SigLIP constants")
    return {
        "model": settings["model"],
        "revision": settings["revision"],
        "scene_logit_scale": float(logit_scale.exp()),
        "logit_scale": logit_scale,
        "logit_bias": logit_bias,
        "eos_token_id": text["eos_token_id"],
        "patch_size": vision["patch_size"],
        "hidden_size": vision["hidden_size"],
    }, [config_path, model_path]


def record_pretrained_constants(cfg):
    from rcr.whoweave.fitted import load_phase, phase_path, publish_phase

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
