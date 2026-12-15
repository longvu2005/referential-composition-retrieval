"""Independent pre-rename constructors and explicit state-path bijections.

Only this test and the golden-fixture adapter know historical parameter paths.
The reference constructors freeze the original initialization operations; they
never import production component constructors or load scientific artifacts.
"""

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

from rcr.common.config import load_config
from rcr.whoweave.ablation import (
    ABLATION_LABELS,
    ABLATION_REGISTRY,
    build_reranker,
)
from rcr.whoweave.grounding.model import BINS, GEOMETRY, ReferenceSetGrounder

GOLDEN_ABLATIONS = (
    "without-apsi",
    "image-sentence-context",
    "without-bilinear-reader",
    "without-max-pooling",
    "without-image-features",
    "reassigned-conditions",
    "next-candidate-scene",
    "separate-scene-channel",
    "without-position-logits",
    "with-appearance-affinity",
)

# Legacy state-key map, test only. Sequential indices and parameter order are fixed.
RERANK_PATHS = {
    "phi": "person_encoder",
    "fusion.rho": "fusion.hidden_layers",
    "fusion.out": "fusion.output_layer",
    "pair.text": "pair_reader.text_projection",
    "pair.crop": "pair_reader.crop_projections",
    "scene.a_E": "scene_interaction.position_bucket_factors",
    "scene.a_D": "scene_interaction.position_text_projection",
    "scene.a_e0": "scene_interaction.position_bias",
    "scene.a_gamma": "scene_interaction.text_scale_weight",
    "scene.a_gamma0": "scene_interaction.text_scale_bias",
    "scene.a_w0": "scene_interaction.crop_gate_weight",
    "scene.a_b0": "scene_interaction.crop_gate_bias",
    "scene.a_kappa": "scene_interaction.partition_gate_weight",
    "scene.a_W1": "scene_interaction.appearance_text_projection",
    "scene.a_W2": "scene_interaction.appearance_patch_projection",
    "scene.a_eta": "scene_interaction.appearance_affinity_scale",
}
GROUNDING_PATHS = {
    "kappa": "matching_logit_scale",
    "a": "body_cosine_scale",
    "c": "head_cosine_scale",
    "beta": "background_logit",
    "A": "description_projection",
    "B": "detection_projection",
    "C": "count_prior",
    "V": "token_attention",
    "G": "geometry_projection",
    "ctx_scale": "context_cosine_scale",
    "kernel": "relative_geometry_kernel",
    "gate": "context_gate",
    "gain": "context_gain",
}


def _map_key(key, mapping):
    matches = [old for old in mapping if key == old or key.startswith(old + ".")]
    assert len(matches) == 1, key
    old = matches[0]
    return mapping[old] + key[len(old) :]


def _bytes(tensor):
    return (
        tensor.detach()
        .cpu()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .numpy()
        .tobytes()
    )


def _assert_bijection(reference, actual, mapping):
    assert len(set(mapping.values())) == len(mapping)
    legacy = reference.state_dict()
    translated = [_map_key(k, mapping) for k in legacy]
    assert len(set(translated)) == len(legacy)
    assert translated == list(actual.state_dict())  # registration order, too
    assert list(reference.named_parameters()) and list(actual.named_parameters())
    assert [_map_key(k, mapping) for k, _ in reference.named_parameters()] == [
        k for k, _ in actual.named_parameters()
    ]
    for old, new in zip(legacy, translated, strict=True):
        expected, found = legacy[old], actual.state_dict()[new]
        assert expected.dtype == found.dtype and expected.shape == found.shape
        assert _bytes(expected) == _bytes(found), new
    assert [p.requires_grad for p in reference.parameters()] == [
        p.requires_grad for p in actual.parameters()
    ]


class _OriginalReranker(nn.Module):
    """Frozen pre-rename parameter paths, construction order and initialization."""

    def __init__(self, cfg, name=None):
        super().__init__()
        hidden = cfg["person_hidden_dim"]
        width = cfg["person_evidence_dim"]
        self.phi = nn.Sequential(
            nn.Linear(4 if name == "separate-scene-channel" else 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
            nn.GELU(),
        )
        self.scene = nn.Module()
        scene = self.scene
        p = cfg["apsi"]
        if name not in ("without-apsi", "image-sentence-context"):
            if name == "with-appearance-affinity":
                rank, basis = p["appearance_rank"], p["basis_rank"]
                scene.a_W1 = nn.Parameter(torch.zeros(768, rank))
                scene.a_W2 = nn.Parameter(torch.randn(basis, rank) / basis**0.5)
                scene.a_eta = nn.Parameter(torch.zeros(()))
            else:
                torch.randn(p["basis_rank"], p["appearance_rank"])
            scene.a_E = nn.Parameter(torch.zeros(33, 8))
            scene.a_D = nn.Parameter(torch.randn(768, 8) / 8**0.5)
            scene.a_e0 = nn.Parameter(torch.zeros(33))
            scene.a_gamma = nn.Parameter(torch.zeros(768))
            scene.a_gamma0 = nn.Parameter(
                torch.tensor(math.log(math.expm1(p["initial_text_scale"])))
            )
            scene.a_w0 = nn.Parameter(torch.zeros(768))
            share = p["initial_crop_share"]
            scene.a_b0 = nn.Parameter(torch.tensor(math.log(share / (1 - share))))
            scene.a_kappa = nn.Parameter(torch.zeros(()))
            with torch.no_grad():
                ring = (torch.arange(32) // 8).float()
                scene.a_e0[1:] = -float(p["initial_position_decay"]) * (ring + 1)
            if name == "without-position-logits":
                for parameter in (
                    scene.a_E,
                    scene.a_D,
                    scene.a_e0,
                ):
                    parameter.requires_grad_(False)
        self.fusion = nn.Module()
        fusion_width = cfg["fusion_hidden_dim"]
        self.fusion.rho = nn.Sequential(
            nn.Linear(2 * width + 5 + (name == "image-sentence-context"), fusion_width),
            nn.GELU(),
            nn.Linear(fusion_width, fusion_width),
            nn.GELU(),
        )
        # Historical initialization projected onto the two retained inputs.
        layer = self.fusion.rho[0]
        p = 2 * width
        cols = [*range(p), p + 1, p + 4, *range(p + 5, layer.in_features)]
        layer.weight = nn.Parameter(layer.weight.detach()[:, cols])
        layer.in_features = len(cols)
        self.fusion.out = nn.Linear(fusion_width, 1)
        nn.init.zeros_(self.fusion.out.weight)
        nn.init.zeros_(self.fusion.out.bias)
        self.pair = nn.Module()
        if name != "without-bilinear-reader":
            rank = cfg["condition_reader_rank"]
            self.pair.text = nn.Parameter(torch.randn(768, rank) / rank**0.5)
            self.pair.crop = nn.Parameter(torch.zeros(2, 768, rank))
        self.pool = nn.Module()


def _original_reranker(cfg, name):
    if name is None:
        return _OriginalReranker(cfg)
    state = torch.get_rng_state()
    reference = _OriginalReranker(cfg)
    seed = int.from_bytes(hashlib.sha256(state.numpy().tobytes()).digest()[:8], "big")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _OriginalReranker(cfg, name)
    shared = dict(reference.named_parameters())
    with torch.no_grad():
        for key, parameter in model.named_parameters():
            original = shared.get(key)
            if original is None:
                continue
            if parameter.shape == original.shape:
                parameter.copy_(original)
            elif (
                parameter.ndim == 2
                and parameter.shape[0] == original.shape[0]
                and parameter.shape[1] == original.shape[1] + 1
            ):
                parameter[:, : original.shape[1]].copy_(original)
    return model


class _OriginalGrounder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        rank = cfg["matching_rank"]
        self.kappa = nn.Parameter(
            torch.tensor(float(cfg["matching_logit_scale"])), requires_grad=False
        )
        self.a = nn.Parameter(torch.tensor(14.4))
        self.c = nn.Parameter(torch.tensor(3.6))
        self.beta = nn.Parameter(torch.tensor(1.8))
        self.drop = nn.Dropout(cfg["geometry_dropout"])
        self.match_drop = nn.Dropout(cfg["matching_dropout"])
        self.A = nn.Linear(768, rank, bias=False)
        self.B = nn.Linear(1536, rank, bias=False)
        self.C = nn.Linear(769, BINS)
        self.V = nn.Linear(768, 2)
        self.G = nn.Linear(2 * 768, GEOMETRY, bias=False)
        nn.init.zeros_(self.G.weight)
        self.ctx_scale = nn.Parameter(torch.tensor(18.0))
        self.kernel = nn.Linear(5, 1)
        nn.init.zeros_(self.kernel.weight)
        nn.init.zeros_(self.kernel.bias)
        self.gate = nn.Linear(769, 1)
        self.gain = nn.Parameter(torch.tensor(0.0))


@pytest.mark.parametrize("seed", [0, 7, 21])
@pytest.mark.parametrize("name", [None, *GOLDEN_ABLATIONS])
def test_reranker_state_mapping_is_byte_exact_bijection(name, seed):
    cfg = load_config("configs/whoweave.yaml")
    cfg["ablation"] = name
    torch.manual_seed(seed)
    reference = _original_reranker(cfg["rerank"]["model"], name)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(seed)
    actual = build_reranker(cfg)
    assert _bytes(torch.get_rng_state()) == _bytes(expected_rng)
    _assert_bijection(reference, actual, RERANK_PATHS)


@pytest.mark.parametrize("seed", [0, 7, 21])
def test_grounder_state_mapping_is_byte_exact_bijection(seed):
    cfg = load_config("configs/whoweave.yaml")["grounding"]
    torch.manual_seed(seed)
    reference = _OriginalGrounder(cfg)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(seed)
    actual = ReferenceSetGrounder(cfg)
    assert _bytes(torch.get_rng_state()) == _bytes(expected_rng)
    _assert_bijection(reference, actual, GROUNDING_PATHS)


def test_ablation_identities_and_labels_have_one_order():
    assert list(ABLATION_LABELS) == list(ABLATION_REGISTRY)
    from rcr.whoweave.rerank.model import IdentityBoundReranker

    for name, cls in ABLATION_REGISTRY.items():
        if name in ("shared-condition", "unanchored-roles", "without-cross-fitting"):
            assert cls is IdentityBoundReranker
            continue
        if name == "shared-independent-pooling":
            assert cls is ABLATION_REGISTRY["independent-pooling"]
            continue
        assert cls.__module__.rsplit(".", 1)[-1] == name.replace("-", "_")
        assert cls.__name__ == "".join(word.capitalize() for word in name.split("-"))


@pytest.mark.parametrize(
    "kind",
    [
        "coarse",
        "membership",
        "evidence",
        "condition-index",
        "reranker",
        "evaluation",
        "scores",
        "config",
        "resume",
    ],
)
def test_noncanonical_artifacts_require_rebuild(tmp_path, monkeypatch, kind):
    from rcr.whoweave.coarse.contracts import (
        COARSE_ARCHITECTURE_ID,
        COARSE_CHECKPOINT_FORMAT,
        validate_checkpoint_contract,
    )
    from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions
    from rcr.whoweave.coarse.training_run import TrainingRun
    from rcr.whoweave.evidence import load_condition_index, load_evidence_artifact
    from rcr.whoweave.rerank.evaluate import _load_model
    from rcr.whoweave.rerank.results import aggregate_results

    cfg = load_config("configs/whoweave.yaml")
    path = tmp_path / "artifact.pt"
    with pytest.raises(ValueError, match="rebuild with the current code"):
        if kind == "coarse":
            validate_checkpoint_contract(
                {
                    "architecture_version": COARSE_ARCHITECTURE_ID,
                    "checkpoint_format": COARSE_CHECKPOINT_FORMAT - 1,
                }
            )
        elif kind == "membership":
            torch.save({"predictions": {}}, path)
            cfg["grounding"]["predictions_path"] = str(path)
            ReferenceMembershipPredictions.from_config(cfg)
        elif kind == "evidence":
            torch.save({"coordinates": torch.zeros(1)}, path)
            load_evidence_artifact(path)
        elif kind == "condition-index":
            path.write_text(json.dumps({"sample_to_encoding_row": {}}))
            load_condition_index(path)
        elif kind == "reranker":
            torch.save({}, path)
            _load_model(path, cfg, None)
        elif kind == "evaluation":
            directory = tmp_path / "val" / "seed-0"
            directory.mkdir(parents=True)
            (directory / "manifest.json").write_text("{}")
            aggregate_results(tmp_path)
        elif kind == "scores":
            from rcr.common.io import coarse_output_directory
            from rcr.evaluation import runner
            from rcr.whoweave.coarse.contracts import SCORE_SCHEMA_VERSION

            monkeypatch.setattr(runner, "load_rcr_data", lambda *a, **kw: None)
            monkeypatch.setattr(runner, "split_samples", lambda *a: [])
            cfg["coarse"]["output_dir"] = str(tmp_path)
            directory = coarse_output_directory(cfg)
            directory.mkdir()
            torch.save(
                {"score_schema_version": SCORE_SCHEMA_VERSION - 1},
                directory / "rankings.pt",
            )
            runner.evaluate_run(cfg)
        elif kind == "config":
            path.write_text("method: whoweave\n")
            load_config(path)
        else:
            run = TrainingRun(cfg, tmp_path, {}, "cpu", resume=False)
            run.save()
            record = torch.load(run.path, weights_only=True)
            assert record["checkpoint_format"] == COARSE_CHECKPOINT_FORMAT
            record["checkpoint_format"] -= 1
            torch.save(record, run.path)
            TrainingRun(cfg, tmp_path, {}, "cpu", resume=True)


def test_reranker_digest_retains_ordered_coarse_seeds():
    from rcr.whoweave.rerank.train import reranker_config_digest

    cfg = load_config("configs/whoweave.yaml")
    original = reranker_config_digest(cfg)
    changed = deepcopy(cfg)
    changed["pipeline"]["seeds"].reverse()
    assert reranker_config_digest(changed) != original


@pytest.mark.parametrize(
    "suffix,digest",
    [
        ("pt", "00ae29ec1381ef5d582e1ad9317358f1899498b112a36b003f1a16f313116cbb"),
        ("json", "740b8e7e30a87011103527d0591ea9341cb6f141c77a7527d6e7a0596cd9764b"),
    ],
)
def test_golden_fixtures_unchanged(suffix, digest):
    path = Path(__file__).parent / "data" / f"rerank_golden.{suffix}"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
