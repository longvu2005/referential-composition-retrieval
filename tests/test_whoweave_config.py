"""Config refusal and recovered ownership objective on synthetic CPU inputs."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from rcr.common.config import load_config, override_config, save_config, validate_config
from rcr.common.provenance import config_digest


@pytest.mark.parametrize(
    "change,match",
    [
        ({"pipeline.seeds": [0, 0]}, "distinct"),
        ({"pipeline.seeds": [True]}, "int|distinct"),
        ({"grounding.validation_epochs": [5, 16]}, "validation_epochs"),
        ({"grounding.lr": "bad"}, "number"),
        ({"grounding.batch_size": 0}, "positive"),
        ({"grounding.selection": ["unknown"]}, "selection"),
        ({"evidence.candidate_bank.top_k": 499}, "shortlist_size"),
        ({"ablation": "unregistered"}, "registered"),
        ({"evidence.allow_test": True}, "TEST"),
        ({"evidence.allow_test": "true"}, "bool"),
        ({"evidence.scene_tokens.basis_rank": 4}, "dimensions|one source"),
        ({"rerank.model.apsi.grid_size": 7}, "geometry"),
    ],
)
def test_strict_refusals(change, match, monkeypatch):
    monkeypatch.delenv("ALLOW_TEST", raising=False)
    monkeypatch.delenv("WHOWEAVE_TEST_GATE", raising=False)
    cfg = override_config(load_config("configs/whoweave.yaml"), change)
    with pytest.raises((ValueError, PermissionError), match=match):
        validate_config(cfg, execution=True)


def test_unknown_missing_and_duplicate_yaml(tmp_path):
    raw = yaml.safe_load(Path("configs/whoweave.yaml").read_text())
    path = tmp_path / "invalid.yaml"
    for bad in (
        {**raw, "unknown": 2},
        {k: v for k, v in raw.items() if k != "grounding"},
    ):
        path.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError, match="unknown|missing"):
            load_config(path)
    path.write_text(Path("configs/whoweave.yaml").read_text() + "method: whoweave\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_config(path)


@pytest.mark.parametrize(
    "section,key,value,match",
    [
        ("evidence", "final_dir", "unused", "unknown keys.*final_dir"),
        ("candidate_bank", "top_k", 3, "shortlist_size"),
        ("scene_tokens", "basis_rank", 8, "dimensions|one source"),
    ],
)
def test_resolved_snapshot_rejects_fixture_config_errors(
    tmp_path, section, key, value, match
):
    cfg = load_config("configs/whoweave.yaml")
    target = cfg["evidence"]
    if section != "evidence":
        target = target[section]
    target[key] = value
    path = tmp_path / "invalid.yaml"
    save_config(path, cfg)
    with pytest.raises(ValueError, match=match):
        load_config(path)


def test_fixture_sources_resolve_capacity_rank_and_paths(tmp_path):
    from rcr.common.protocol import seed_config

    cfg = override_config(
        load_config("configs/whoweave.yaml"),
        {
            "coarse.scoring.shortlist_size": 3,
            "architecture.scene_basis_rank": 8,
            "pipeline.output_root": str(tmp_path),
        },
    )
    cfg = seed_config(cfg, 0)
    validate_config(cfg)
    assert cfg["evidence"]["candidate_bank"]["top_k"] == 3
    assert cfg["evidence"]["scene_tokens"]["basis_rank"] == 8
    assert cfg["rerank"]["model"]["apsi"]["basis_rank"] == 8
    assert cfg["coarse"]["checkpoint"] == cfg["evidence"]["coarse_checkpoint_template"]
    assert Path(cfg["evidence"]["candidate_bank_dir"]).is_relative_to(tmp_path)


def test_runtime_precedence_and_scientific_digest(tmp_path):
    cfg = load_config("configs/whoweave.yaml")
    runtime = tmp_path / "host.yaml"
    runtime.write_text(
        "data:\n  image_root: /another/host/images\nwandb:\n  mode: offline\n"
    )
    moved = load_config("configs/whoweave.yaml", runtime)
    assert moved["data"]["image_root"] == "/another/host/images"
    assert moved["wandb"]["mode"] == "offline"
    assert config_digest(moved) == config_digest(cfg)
    assert config_digest(
        override_config(moved, {"grounding.lr": 0.002})
    ) != config_digest(cfg)
    runtime.write_text("grounding:\n  lr: .002\n")
    with pytest.raises(ValueError, match="unknown"):
        load_config("configs/whoweave.yaml", runtime)


def test_recovered_listwise_and_ownership_determinism():
    from rcr.whoweave.evidence.ownership import fit_ownership_tensors, grouped_listwise

    logits = torch.tensor([1.0, 2.0, 3.0, 0.0])
    group = torch.tensor([0, 0, 1, 1])
    y = torch.tensor([1.0, 1.0, 1.0, 0.0])
    expected = (
        -(torch.log_softmax(logits[:2], 0).mean() + torch.log_softmax(logits[2:], 0)[0])
        / 2
    )
    assert float(grouped_listwise(logits, group, y, 2)) == pytest.approx(
        float(expected), abs=1e-7
    )
    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["seed"] = 7
    cfg["evidence"]["ownership_fit"].update(
        steps=4, groups_per_step=1, binding_weight=0.3
    )

    class Tower(torch.nn.Module):
        def forward(self, ids, visibility=None):
            v = torch.ones_like(ids).float() if visibility is None else visibility
            return torch.nn.functional.normalize(
                torch.sin((ids * v) @ torch.arange(1.0, 9.0).reshape(4, 2)), dim=-1
            )

    ids = torch.tensor([[2, 4, 5, 1], [3, 6, 5, 1]])
    mention = torch.tensor([[[1, 0, 0, 0], [0, 0, 1, 0]]] * 2).bool()
    content = torch.tensor([[1, 1, 1, 0]] * 2).bool()
    g = torch.Generator().manual_seed(22)

    def vectors(*shape):
        return torch.nn.functional.normalize(
            torch.randn(*shape, 2, generator=g), dim=-1
        )

    rows = {
        "group": group,
        "text": group,
        "label": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "offset": torch.zeros(4),
        "people": vectors(4, 2, 3),
        "pairs": vectors(4, 3),
        "scene": vectors(4),
    }
    a = fit_ownership_tensors(cfg, Tower(), ids, mention, content, rows, device="cpu")
    b = fit_ownership_tensors(cfg, Tower(), ids, mention, content, rows, device="cpu")
    assert torch.equal(a["weights"], b["weights"])
    assert a["loss"] == b["loss"]
    assert not torch.equal(a["weights"], torch.tensor([0.0] * 8 + [3.0]))


def test_lock_is_populated_and_sourced():
    lock = json.loads(Path("requirements/whoweave-environment.json").read_text())
    assert lock["python"] == "3.12.16" and lock["torch"] == "2.14.1+cu130"
    assert len(lock["packages"]) > 100 and all(lock["packages"].values())
    assert len(lock["source"]["files"]) == 2


@pytest.fixture
def pinned_pretrained(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from safetensors.torch import save_file

    # Exact config layout of the pinned snapshot: no hidden/patch/EOS defaults.
    config = {
        "initializer_factor": 1.0,
        "model_type": "siglip",
        "text_config": {"model_type": "siglip_text_model", "vocab_size": 256000},
        "transformers_version": "4.49.0.dev0",
        "vision_config": {"image_size": 256, "model_type": "siglip_vision_model"},
    }
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"<pad>": 0, "<eos>": 1}},
        "added_tokens": [{"id": 1, "content": "<eos>", "special": True}],
    }
    for name, data in (
        ("config.json", config),
        ("tokenizer.json", tokenizer),
        (
            "tokenizer_config.json",
            {"eos_token": "<eos>", "tokenizer_class": "GemmaTokenizer"},
        ),
    ):
        (tmp_path / name).write_text(json.dumps(data))
    tensors = {
        "vision_model.embeddings.patch_embedding.weight": torch.zeros(768, 3, 16, 16),
        "vision_model.embeddings.position_embedding.weight": torch.zeros(256, 768),
        "logit_scale": torch.tensor([1.3]),
        "logit_bias": torch.tensor([-2.0]),
    }
    save_file(tensors, tmp_path / "model.safetensors")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return tmp_path / kwargs["filename"]

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download)
    )
    return tmp_path, config, tokenizer, tensors, calls


def test_pretrained_constants_read_exact_pinned_tensors(pinned_pretrained):
    from rcr.whoweave.features.encoders import SIGLIP_EOS_ID
    from rcr.whoweave.features.pretrained import read_pretrained_constants

    root, _, _, _, calls = pinned_pretrained
    cfg = load_config("configs/whoweave.yaml")
    values, files = read_pretrained_constants(cfg)
    assert values["scene_logit_scale"] == float(torch.tensor(1.3).exp())
    assert values["logit_bias"].item() == -2.0
    assert values["hidden_size"] == 768 and values["patch_size"] == 16
    assert values["eos_token_id"] == SIGLIP_EOS_ID == 1
    assert files == [
        root / name
        for name in (
            "config.json",
            "model.safetensors",
            "tokenizer_config.json",
            "tokenizer.json",
        )
    ]
    assert all(call["revision"] == cfg["image_encoder"]["revision"] for call in calls)
    assert all(call["repo_id"] == cfg["image_encoder"]["model"] for call in calls)


@pytest.mark.parametrize(
    "mismatch", ["hidden", "patch", "positions", "image", "explicit"]
)
def test_pretrained_geometry_mismatch_rejected(pinned_pretrained, mismatch):
    from safetensors.torch import save_file

    from rcr.whoweave.features.pretrained import read_pretrained_constants

    root, config, _, tensors, _ = pinned_pretrained
    if mismatch in ("hidden", "patch"):
        shape = (512, 3, 16, 16) if mismatch == "hidden" else (768, 3, 32, 32)
        tensors["vision_model.embeddings.patch_embedding.weight"] = torch.zeros(shape)
    elif mismatch == "positions":
        tensors["vision_model.embeddings.position_embedding.weight"] = torch.zeros(
            64, 768
        )
    elif mismatch == "image":
        config["vision_config"]["image_size"] = 224
    else:
        config["vision_config"]["hidden_size"] = 512
    save_file(tensors, root / "model.safetensors")
    (root / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="geometry differs"):
        read_pretrained_constants(load_config("configs/whoweave.yaml"))


@pytest.mark.parametrize(
    "mismatch", ["clip-default", "added-token", "vocab", "explicit"]
)
def test_pretrained_eos_mismatch_rejected(pinned_pretrained, mismatch):
    from rcr.whoweave.features.pretrained import read_pretrained_constants

    root, config, tokenizer, _, _ = pinned_pretrained
    if mismatch == "clip-default":
        tokenizer["model"]["vocab"]["<eos>"] = 49407
        tokenizer["added_tokens"][0]["id"] = 49407
    elif mismatch == "added-token":
        tokenizer["added_tokens"][0]["id"] = 2
    elif mismatch == "vocab":
        tokenizer["model"]["vocab"].pop("<eos>")
    else:
        config["text_config"]["eos_token_id"] = 49407
    (root / "config.json").write_text(json.dumps(config))
    (root / "tokenizer.json").write_text(json.dumps(tokenizer))
    with pytest.raises(ValueError, match="EOS"):
        read_pretrained_constants(load_config("configs/whoweave.yaml"))
