"""Config refusal and recovered ownership objective on synthetic CPU inputs."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from rcr.common.config import load_config, override_config, validate_config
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


def test_pretrained_constants_read_exact_pinned_tensors(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from rcr.whoweave.features.pretrained import read_pretrained_constants

    cfg = load_config("configs/whoweave.yaml")
    configuration = tmp_path / "config.json"
    configuration.write_text(
        json.dumps(
            {
                "vision_config": {
                    "hidden_size": 768,
                    "patch_size": 16,
                    "image_size": 256,
                },
                "text_config": {"eos_token_id": 1},
            }
        )
    )
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"synthetic pinned tensors")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return configuration if kwargs["filename"] == "config.json" else model

    class Weights:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get_tensor(self, name):
            return {"logit_scale": torch.tensor(1.3), "logit_bias": torch.tensor(-2.0)}[
                name
            ]

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download)
    )
    monkeypatch.setitem(
        sys.modules,
        "safetensors",
        SimpleNamespace(safe_open=lambda *a, **kw: Weights()),
    )
    values, files = read_pretrained_constants(cfg)
    assert values["scene_logit_scale"] == float(torch.tensor(1.3).exp())
    assert values["logit_bias"].item() == -2.0
    assert files == [configuration, model]
    assert all(call["revision"] == cfg["image_encoder"]["revision"] for call in calls)
