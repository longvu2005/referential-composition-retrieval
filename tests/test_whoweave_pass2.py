"""Scoring/text/supervision contracts for the BHC-free production protocol."""

import copy
import json
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from test_naming_contracts import GOLDEN_ABLATIONS

from rcr.common.config import load_config, validate_config
from rcr.common.protocol import selection_key
from rcr.common.runtime import rng_state, seed_everything
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.ablation import (
    load_reranker_evidence,
    normalization_probe,
)
from rcr.whoweave.coarse.conditions import caption_prompt
from rcr.whoweave.evidence.condition_sentences import tokenize
from rcr.whoweave.features.public_text import canonical_condition, condition_prompt
from rcr.whoweave.grounding.train import _report, alignment_supervision
from rcr.whoweave.rerank.evaluate import score_shortlist
from rcr.whoweave.rerank.train import (
    StreamingMoments,
    fit_normalization_moments,
    fit_reranker,
)


class Words:
    eos_token_id = 1

    def __call__(self, texts, **kwargs):
        offsets = [[m.span() for m in re.finditer(r"\w+", text)] for text in texts]
        return {
            "input_ids": [
                [2 + sum(map(ord, text[a:b])) % 97 for a, b in row]
                for text, row in zip(texts, offsets, strict=True)
            ],
            "offset_mapping": offsets,
        }


class FrozenTower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(100, 8).requires_grad_(False)

    def forward(self, ids, visibility=None):
        weights = (
            torch.ones_like(ids, dtype=torch.float32)
            if visibility is None
            else visibility
        )
        return F.normalize((self.embedding(ids) * weights[..., None]).sum(1), dim=-1)


def query(text, ids=(1, 2)):
    return {"subjects": [{"subject_id": s} for s in ids], "final_change": text}


@pytest.mark.parametrize(
    "change,body",
    [
        (
            "Subject 1 is wearing red and Subject 2 is holding a bag.",
            "a person is wearing red and another person is holding a bag",
        ),
        ("Subject 1 is looking at Subject 2.", "a person is looking at another person"),
        (
            "the members of Subject 1 are sitting together.",
            "a group of people are sitting together",
        ),
        (
            "Subject 2 is standing while Subject 1 is looking at Subject 2.",
            "another person is standing while a person is looking at another person",
        ),
        (
            "  SUBJECT 2’s bag ISN’T  behind\n"
            "the members of Subject 1; neither is red !?;.",
            "another person's bag isn't behind a group of people; neither is red",
        ),
        (
            "Only two members of Subject 1 are not facing Subject 2.",
            "only two members of a person are not facing another person",
        ),
        (
            "a sign says Then retrieve target images where snow falls.",
            "a sign says then retrieve target images where snow falls",
        ),
    ],
)
def test_same_public_body_before_distinct_wrappers(change, body):
    row = query("  Then  retrieve TARGET images where " + change)
    assert canonical_condition(row) == body
    assert caption_prompt(row) == f"a photo of {body}"
    assert condition_prompt(row) == f"a photo where {body}"


@pytest.mark.parametrize("members", [[], [0], [0, 1, 2]])
def test_group_public_meaning_does_not_read_predicted_count(members):
    q = query("The members of Subject 37 are sitting with Subject 8.", (8, 37))
    annotated = dict(
        q,
        members=members,
        detection_count=len(members),
        case_type="IND",
        gt=members,
        subjects=[dict(s, identity_ids=members) for s in reversed(q["subjects"])],
    )
    assert (
        canonical_condition(annotated)
        == "a group of people are sitting with another person"
    )
    assert condition_prompt(annotated) == condition_prompt(q)
    assert caption_prompt(annotated) == caption_prompt(q)


@pytest.mark.parametrize("prompt", [caption_prompt, condition_prompt])
def test_validate_public_ids_before_either_export(prompt):
    with pytest.raises(ValueError, match="unknown Subject 3"):
        prompt(query("Subject 2 and the members of Subject 3 are waiting"))
    for ids in [(), (1, 1), (1, 2, 3)]:
        with pytest.raises(ValueError, match="distinct"):
            prompt(query("a landscape", ids))


def test_empty_or_implicit_subject_is_never_invented():
    for text in ["", "   ", "Then retrieve target images where", "  ...;!?"]:
        row = query(text, (7,))
        assert canonical_condition(row) == ""
        assert condition_prompt(row) is None
        assert caption_prompt(row) == "a photo of"
    assert condition_prompt(query("It is raining.")) == "a photo where it is raining"
    assert caption_prompt(query("A pair is sitting.")) == "a photo of a pair is sitting"


@pytest.mark.parametrize(
    "text",
    [
        "Subject 1 is red while Subject 2 is blue",
        "Subject 2 is blue while Subject 1 is red",
        "Subject 1 is red; Subject 1 is tall and Subject 2 is blue",
    ],
)
def test_sentence_uses_only_public_text(text):
    item = condition_prompt(query(text))
    ids, valid = tokenize([item], Words(), 32, 1)
    expected = Words()([item])["input_ids"][0]
    assert valid == [True] and ids[0, : len(expected) + 1].tolist() == expected + [1]
    assert FrozenTower().eval()(ids).shape == (1, 8)


@pytest.mark.parametrize(
    "text,length,partial",
    [
        ("Subject 1 is red " + "long " * 40 + "Subject 2 is blue", 12, False),
        ("Subject 1 and Subject 2 are here", 8, True),
        ("Subject 1 is red", 32, False),
        ("a landscape is visible", 32, False),
    ],
)
def test_sentence_tokenization_keeps_prefix_and_reserves_eos(text, length, partial):
    item = condition_prompt(query(text))
    ids, valid = tokenize([item], Words(), length, 1)
    tokens = Words()([item])["input_ids"][0][: length - 1]
    assert valid == [True]
    assert ids[0].tolist() == tokens + [1] + [0] * (length - len(tokens) - 1)
    if partial:
        assert len(tokens) == length - 1


def test_missing_mapping_empty_text_and_single_subject():
    with pytest.raises(ValueError, match="unknown Subject"):
        condition_prompt(query("Subject 3 is here"))
    with pytest.raises(ValueError, match="distinct"):
        condition_prompt(query("Subject 1 is here", (1, 1)))
    assert condition_prompt(query("  ", (1,))) is None
    item = condition_prompt(query("Subject 1 is here", (1,)))
    ids, valid = tokenize([item], Words(), 32, 1)
    assert valid == [True] and ids.shape == (1, 32)


def test_direct_sentence_export_without_fit(monkeypatch):
    from rcr.whoweave.evidence import condition_sentences as stage

    cfg = load_config("configs/whoweave.yaml")
    tower = FrozenTower().eval()
    monkeypatch.setattr(
        stage, "load_condition_text_encoder", lambda *_: (Words(), tower)
    )
    texts = [
        condition_prompt(query(t))
        for t in ["the members of Subject 1 are sitting", "Subject 2 is walking"]
    ]
    actual, valid = stage.encode_sentences(cfg, texts, 1, "cpu")
    ids, _ = tokenize(texts, Words(), cfg["architecture"]["token_length"], 1)
    assert valid == [True, True] and torch.equal(actual, tower(ids).half())
    assert not actual.requires_grad and tower.embedding.weight.grad is None
    with pytest.raises(ValueError, match="EOS"):
        stage.encode_sentences(cfg, texts, 2, "cpu")


@pytest.mark.parametrize(
    "detected,expected", [(["a"], 1 / 3), (["a", "b"], 2 / 3), ([], 0.0)]
)
def test_group_alignment_is_not_full_identity_coverage(detected, expected):
    sample = {"subjects": [{"identity_ids": ["a", "b", "c"]}]}
    gold, alignment = alignment_supervision(sample, detected)
    assert gold.sum() == len(detected)
    assert alignment["each_subject_has_aligned_detection"] == bool(detected)
    assert not alignment["all_identities_aligned"]
    report = _report(
        {"q": {"member_detection_indices": [list(range(len(detected)))]}},
        {"q": {"report_gold": gold, "alignment": alignment}},
        ["q"],
        {"q": "GROUP"},
    )["ALL"]
    assert report["aligned_identity_coverage"] == pytest.approx(expected)
    assert report["identity_recall_all_queries"] == pytest.approx(expected)
    assert report["full_identity_subjects"] == 0
    assert report["selection_subjects"] == int(bool(detected))


def test_two_subject_coverage_and_cross_assignment():
    gold, alignment = alignment_supervision(
        {"subjects": [{"identity_ids": ["a"]}, {"identity_ids": ["b"]}]}, ["a", "b"]
    )
    r = _report(
        {"q": {"member_detection_indices": [[1], [0]]}},
        {"q": {"report_gold": gold, "alignment": alignment}},
        ["q"],
        {"q": "DUAL"},
    )["ALL"]
    assert r["all_identities_aligned_query_rate"] == 1
    assert r["cross_subject_assignment_rate"] == 1
    assert r["full_identity_f1"] == r["identity_recall_all_queries"] == 0


@pytest.mark.parametrize("correction", [0, 1])
def test_streaming_matches_direct_order_and_chunking(correction):
    rows = (
        torch.randn(71, 5, generator=torch.Generator().manual_seed(24)).double() + 100
    )
    expected = rows.mean(0).float(), rows.std(0, correction=correction).float()
    for order in (torch.arange(len(rows)), torch.arange(len(rows)).flip(0)):
        for chunk in (1, 7, 71):
            stats = StreamingMoments()
            for part in rows[order].split(chunk):
                stats.update(part)
            actual = stats.finish(correction=correction)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, rtol=1e-7, atol=1e-7)
    empty = StreamingMoments()
    with pytest.raises(ValueError, match="no valid"):
        empty.finish()
    assert torch.equal(empty.finish(empty_width=3)[1], torch.ones(3))
    empty.update(torch.ones(1, 3))
    assert torch.equal(empty.finish(correction=correction)[1], torch.full((3,), 1e-6))


@pytest.fixture
def production(tmp_path):
    import test_whoweave

    return test_whoweave.config.__wrapped__(tmp_path)


def test_full_train_probe_order_chunk_direct_and_no_rng_sampling(production):
    cfg = production
    ev = load_reranker_evidence(cfg, ("train",), "cpu")
    runs = ev.banks["train"]
    pool = torch.arange(len(runs[0]["sample_ids"]))
    seed_everything(0)
    probe = normalization_probe(cfg)
    x, _, member, owner = probe.features(ev, runs[0], pool)
    rows = x[member[owner]].double()
    flat = runs[0]["image_features"][pool].flatten(0, 1).double()
    direct = {
        "pair_features": (
            rows.mean(0).float(),
            rows.std(0, correction=0).clamp_min(1e-6).float(),
        ),
        "image_features": (
            flat.mean(0).float(),
            flat.std(0, correction=1).clamp_min(1e-6).float(),
        ),
    }
    for chunk in (1, 3, 20):
        for indices in (pool, pool.flip(0)):
            seed_everything(0)
            cfg["rerank"]["train"]["normalization_batch_size"] = chunk
            diagnostic = {}
            actual = fit_normalization_moments(
                ev, runs, indices, cfg, diagnostics=diagnostic
            )
            assert diagnostic["queries"] == len(pool)
            for key in direct:
                for a, b in zip(actual[key], direct[key], strict=True):
                    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError, match="every TRAIN"):
        fit_normalization_moments(ev, runs, pool[:2], cfg)


@pytest.mark.parametrize("arm", [None, *GOLDEN_ABLATIONS])
def test_production_repeat_determinism_and_stable_rankings(production, arm):
    cfg = production
    cfg["ablation"] = arm
    ev = load_reranker_evidence(cfg, ("train", "val"), "cpu")
    seed_everything(0)
    moments = fit_normalization_moments(ev, ev.banks["train"], torch.arange(6), cfg)
    norm = {"moments": moments, "rng_after_probe": rng_state()}
    a, stats, _ = fit_reranker(cfg, ev, 0, normalization=norm)
    b, _, _ = fit_reranker(cfg, ev, 0, normalization=norm)
    assert tensor_digest(a.state_dict()) == tensor_digest(b.state_dict())
    run = ev.banks["val"][0]
    scores = score_shortlist(ev, a, stats, run, 3)
    other = score_shortlist(ev, b, stats, run, 3)
    assert torch.equal(scores, other)
    chunked = score_shortlist(ev, a, stats, run, 1)
    assert torch.equal(
        scores.argsort(dim=-1, descending=True, stable=True),
        chunked.argsort(dim=-1, descending=True, stable=True),
    )
    # The direct scorer accepts only the two declared image features.
    run["identity_confidence"] = torch.full_like(scores, 1e6)
    run["bound_context_scores"] = torch.full_like(scores, -1e6)
    assert torch.equal(scores, score_shortlist(ev, a, stats, run, 3))


def test_coarse_selection_uses_unrounded_recall_and_earliest():
    rows = [
        {"epoch": 3, "candidate_recall": 0.8, "full_map": 0.70000001},
        {"epoch": 7, "candidate_recall": 0.8, "full_map": 0.70000002},
    ]

    def choose(values):
        return max(values, key=lambda r: selection_key("coarse", r, r["epoch"]))[
            "epoch"
        ]

    assert choose(rows) == 3
    assert choose(rows[::-1]) == 3
    rows[0]["candidate_recall"] -= 1e-12
    assert choose(rows) == 7


@pytest.mark.parametrize(
    "kind",
    ["calibration", "confidence_weight", "context_weight", "normalization_query_limit"],
)
def test_migration_rejects_retired_keys_before_projection(production, tmp_path, kind):
    cfg = copy.deepcopy(production)
    if kind == "calibration":
        cfg["coarse"]["train"][kind] = {}
    elif kind == "normalization_query_limit":
        cfg["rerank"]["train"][kind] = 1536
    else:
        cfg["coarse"]["scoring"][kind] = 0.0
    with pytest.raises(ValueError, match="removed"):
        validate_config(cfg)
    # A resolved snapshot cannot discard retired keys while projecting science.
    cfg["_resolved"] = True
    path = tmp_path / "old.json"
    path.write_text(__import__("yaml").safe_dump(cfg))
    with pytest.raises(ValueError, match="removed"):
        load_config(path)


def test_guard_detects_all_file_creation_and_modification(tmp_path):
    from conftest import protected_tree_snapshot

    roots = [tmp_path / name for name in ("results", "runs", "cache", "checkpoints")]
    before = protected_tree_snapshot(roots)
    for root in roots:
        root.mkdir()
        (root / "artifact").write_text("before")
    created = protected_tree_snapshot(roots)
    assert len(created.keys() - before.keys()) == 4
    for root in roots:
        (root / "artifact").write_text("changed")
    after = protected_tree_snapshot(roots)
    assert all(after[key] != created[key] for key in created)


def test_write_guard_refuses_before_modifying_and_in_child(tmp_path, monkeypatch):
    import subprocess
    import sys

    import artifact_guard

    protected = tmp_path / "protected"
    protected.mkdir()
    root = protected.resolve()
    # Restore the real-artifact guard before optional scratch cleanup.
    with monkeypatch.context() as guard:
        guard.setattr(artifact_guard, "ACTIVE_ROOTS", (root,))
        with pytest.raises(AssertionError, match="protected research"):
            (protected / "new.pt").write_bytes(b"forbidden")
        assert not (protected / "new.pt").exists()
        code = (
            "import artifact_guard; from pathlib import Path; "
            f"artifact_guard.ACTIVE_ROOTS=(Path({str(root)!r}),); "
            f"Path({str(protected / 'child.pt')!r}).write_bytes(b'forbidden')"
        )
        child = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        assert child.returncode != 0 and "protected research" in child.stderr
        assert not (protected / "child.pt").exists()


def test_val_replay_archive_rejects_test_before_tensor_load(tmp_path, monkeypatch):
    from rcr.common.io import sha256_file
    from tools.audit.coarse_selection_replay import FORMAT, main, replay

    initial = torch.tensor([[0, 1, 2]])
    components = [
        torch.tensor([[[0.2, 0, 0, 0], [0.1, 0, 0, 0]]]),
        torch.tensor([[[0.1, 0, 0, 0], [0.2, 0, 0, 0]]]),
    ]
    archive = {
        "split": "val",
        "seed": 0,
        "correspondence_weights": [1.0, 0.0, 0.0, 0.0],
        "epochs": [
            {
                "epoch": epoch,
                "initial_rankings": initial,
                "shortlist_indices": initial[:, :2],
                "correspondence_components": components[i],
                "historical_coarse_scores": torch.tensor([[0.0, 1.0]])
                if i == 0
                else torch.tensor([[1.0, 0.0]]),
                "full_gallery_positive_mask": torch.tensor([[True, False, False]]),
                "reranker_base_scores": components[i][..., 0],
            }
            for i, epoch in enumerate((3, 7))
        ],
    }
    manifest = {
        "format": FORMAT,
        "split": "val",
        "seed": 0,
        "snapshot_sha256": "a" * 64,
    }
    result = replay(archive, manifest)
    assert (
        result["new_selected_epoch"] == 3 and result["historical_selected_epoch"] == 7
    )
    assert all(
        row["tail_changes"] == row["top500_set_changes"] == 0 for row in result["table"]
    )
    assert all(row["reranker_input_base_equal"] for row in result["table"])
    path = tmp_path / "archive.pt"
    torch.save(archive, path)
    manifest["sha256"] = sha256_file(path)
    path.with_suffix(".json").write_text(json.dumps(manifest))
    assert main(["--input", str(path), "--output", str(tmp_path / "output.json")]) == 0
    manifest["split"] = "test"
    path.with_suffix(".json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        torch, "load", lambda *a, **kw: pytest.fail("must refuse before labels")
    )
    with pytest.raises(ValueError, match="VAL manifest"):
        main(["--input", str(path), "--output", str(tmp_path / "refused.json")])


def test_actual_bank_query_permutation_does_not_select_album_prefix(production):
    from rcr.whoweave.evidence import load_candidate_bank_split

    cfg = production
    ev = load_reranker_evidence(cfg, ("train",), "cpu")
    original = ev.banks["train"][0]
    raw = load_candidate_bank_split(cfg, 0, "train")
    order = torch.arange(len(raw["sample_ids"])).flip(0)
    metadata = {"sample_ids", "case_types", "album_components"}
    reordered = {
        key: [value[i] for i in order.tolist()]
        if key in metadata
        else value[order]
        if isinstance(value, torch.Tensor)
        and value.ndim
        and value.shape[0] == len(order)
        and key != "gallery_image_indices"
        else value
        for key, value in raw.items()
    }
    changed = ev._pack(reordered, original["identity_vectors"])
    pool = torch.arange(len(order))
    states = []
    moments = []
    for run in (original, changed):
        seed_everything(0)
        moments.append(fit_normalization_moments(ev, [run], pool, cfg))
        states.append(tensor_digest(rng_state()))
    assert states[0] == states[1]
    for key in moments[0]:
        for a, b in zip(moments[0][key], moments[1][key], strict=True):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("detected", [["a"], ["a", "b"], ["a", "b", "c"]])
def test_count_target_is_aligned_detection_count(detected):
    # Explicit bins are checked without forcing the decoder to the GT size.
    from rcr.whoweave.grounding.train import collate_grounding_queries

    gold, _ = alignment_supervision(
        {"subjects": [{"identity_ids": ["a", "b", "c"]}]}, detected
    )
    n = len(detected)
    item = {
        "text_start": 0,
        "text": torch.zeros(1, 768),
        "body": torch.zeros(n, 768),
        "head": torch.zeros(n, 768),
        "gold": gold,
    }
    from rcr.whoweave.grounding.model import GEOMETRY

    item["geom"] = torch.zeros(n, GEOMETRY)
    batch = collate_grounding_queries(
        [item],
        "cpu",
        {"states": torch.zeros(1, 4, 768), "token_lengths": torch.tensor([3])},
        4,
    )
    assert batch[-2].item() == n - 1


def test_joint_basis_really_uses_patch_crop_and_text(production):
    import numpy as np

    from rcr.whoweave.evidence import (
        load_candidate_bank_split,
        load_evidence_artifact,
        save_evidence_artifact,
    )
    from rcr.whoweave.evidence.scene_tokens import fit_scene_basis

    cfg = production
    cfg["evidence"]["scene_tokens"].update(
        image_sampling_draws=8, max_sampled_patches=24, max_sampled_crops=30
    )
    common = load_evidence_artifact(
        Path(cfg["evidence"]["candidate_bank_dir"]) / "gallery-geometry.pt"
    )
    train = load_candidate_bank_split(cfg, 0, "train")
    units = np.random.default_rng(14).normal(size=(8, 4, 768)).astype(np.float16)
    slot = torch.arange(8)
    diagnostic = {}
    basis, _ = fit_scene_basis(units, slot, common, train, cfg, diagnostics=diagnostic)
    assert all(diagnostic["source_rows"][k] > 0 for k in ("patch", "crop", "text"))
    assert all(diagnostic["gram_traces"][k] > 0 for k in ("patch", "crop", "text"))
    assert diagnostic["train_query_ids"] == train["sample_ids"]
    original = basis @ basis.T
    for source in ("patch", "crop", "text"):
        modified = units.copy()
        if source == "patch":
            modified[:, :, 0] += 5
        else:
            path = cfg["evidence"][
                "crop_vectors_path" if source == "crop" else "condition_sentences_path"
            ]
            saved = load_evidence_artifact(path)
            changed = copy.deepcopy(saved)
            changed["body" if source == "crop" else "vectors"][..., 1] += 100
            save_evidence_artifact(changed, path)
        result, _ = fit_scene_basis(modified, slot, common, train, cfg)
        assert (original - result @ result.T).abs().max() > 1e-3, source
        if source != "patch":
            save_evidence_artifact(saved, path)


def test_three_train_partitions_preserve_all_full_positives():
    from rcr.whoweave.evidence.candidate_bank import partition_album_components

    rows = [
        {
            "query_image_id": f"album{i}_ref",
            "target_image_id": f"album{i}_target",
            "positive_image_ids": [f"linked{i}_pos"],
        }
        for i in range(6)
    ]
    gallery = [
        image
        for row in rows
        for image in (
            row["query_image_id"],
            row["target_image_id"],
            *row["positive_image_ids"],
        )
    ]
    images, queries, loads = partition_album_components(rows, gallery, 3)
    assert len(loads) == 3 and all(loads)
    for row, part in zip(rows, queries, strict=True):
        assert all(
            images[gallery.index(image)] == part for image in row["positive_image_ids"]
        )
