"""Main Subject-reader leakage, attention, folds, selection and resume contracts."""

import copy
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from reader_helpers import resources

from rcr.common.config import load_config
from rcr.common.crossfit import crossfit_folds
from rcr.common.json_views import object_spans, selected_jsonl
from rcr.common.runtime import rng_state, seed_everything
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.evidence.condition_sentences import SentenceEncoder, tokenize
from rcr.whoweave.features.public_text import condition_prompt
from rcr.whoweave.reader import fit, stage
from rcr.whoweave.reader.data import (
    load_targets,
    member_slots,
    strict_slots,
    subject_target,
)
from rcr.whoweave.reader.model import (
    RoleReader,
    SubjectConditionReader,
    reader_tokens,
    role_loss,
    role_margin,
)
from rcr.whoweave.reader.public import verified_pairs


def sample(sid="q", text="Subject 1 wears red while Subject 2 sits", count=2):
    return {
        "sample_id": sid,
        "final_change": text,
        "subjects": [{"subject_id": i + 1} for i in range(count)],
    }


def cached(reader, rows):
    ids, _ = tokenize(
        [condition_prompt(s) or "" for s in rows],
        reader.resources.tokenizer,
        reader.length,
        reader.resources.tokenizer.eos_token_id,
    )
    return F.normalize(
        SentenceEncoder(reader.resources.tower)(ids).half().float(), dim=-1
    )


def test_attention_formula_offsets_fallback_swap_and_frozen_gradients():
    cfg = load_config("configs/whoweave.yaml")
    reader = RoleReader(cfg, "cpu", resources(cfg))
    # Float64 frozen attention removes incidental duplicate-row rounding in the
    # random tower; the trainable P/R/b retain the production float32 dtype.
    reader.resources.tower.double()
    rows = [
        sample(),
        sample("one", "Subject 1 smiles", 1),
        sample("missing", "Subject 1 smiles"),
        sample("empty", ""),
    ]
    base = cached(reader, rows)
    model = SubjectConditionReader(reader)
    initial = model(rows, base)
    assert torch.equal(initial, base[:, None].expand(-1, 2, -1))
    # Train the unfrozen role parameters through the frozen attention layers.
    reader.requires_grad_(True)
    reader.resources.tower.requires_grad_(False)
    with torch.no_grad():
        reader.R.weight.normal_(0, 0.05)
        reader.buckets.normal_(0, 0.05)
    frozen = tensor_digest(reader.resources.tower.state_dict())
    target = F.normalize(torch.randn(4, 2, 768), dim=-1)
    role_loss(reader(rows, base), target, 10).backward()
    assert reader.P.weight.grad.abs().sum() > 0
    assert reader.R.weight.grad.abs().sum() > 0
    assert reader.buckets.grad.abs().sum() > 0
    assert all(
        p.grad is None and not p.requires_grad
        for p in reader.resources.tower.parameters()
    )
    assert frozen == tensor_digest(reader.resources.tower.state_dict())
    role, views = reader(rows, base), model(rows, base)
    d = (role[:, 0] - role[:, 1]) / 2
    assert torch.equal(views, torch.stack((base + d, base - d), 1))
    assert torch.equal(views[1:], base[1:, None].expand(-1, 2, -1))
    torch.testing.assert_close(views.mean(1), base, rtol=0, atol=1e-7)
    torch.testing.assert_close(
        role_margin(views, target), role_margin(role, target), rtol=1e-5, atol=1e-6
    )
    swapped = [{**s, "subjects": list(reversed(s["subjects"]))} for s in rows]
    assert torch.equal(model(swapped, base), views.flip(1))
    # Exchanging the labels in the text keeps the sentence and exchanges v1 and v2.
    relabeled = [
        {**s, "final_change": s["final_change"].translate(str.maketrans("12", "21"))}
        for s in rows[:1]
    ]
    assert relabeled[0]["final_change"] != rows[0]["final_change"]
    assert condition_prompt(relabeled[0]) == condition_prompt(rows[0])
    assert torch.equal(cached(reader, relabeled), base[:1])
    assert not torch.equal(views[0, 0], views[0, 1])
    assert torch.equal(model(relabeled, base[:1]), views[:1].flip(1))
    _, masks, _ = reader_tokens(
        [sample(text="the members of Subject 1 see Subject 2 while Subject 1 smiles")],
        reader.resources.tokenizer,
        64,
        2,
    )
    assert masks[0, 0].sum() > masks[0, 1].sum()
    _, truncated, _ = reader_tokens(rows, reader.resources.tokenizer, 3, 2)
    assert not truncated.any()
    assert role_loss(torch.eye(2)[None], torch.eye(2)[None], 1) < role_loss(
        torch.eye(2).flip(0)[None], torch.eye(2)[None], 1
    )


def test_shared_folds_join_identity_album_and_images_and_ignore_order():
    rows = [
        dict(
            sample_id=str(i),
            subjects=[{"identity_ids": [str(i)]}],
            query_image_id=f"a{i}_ref",
            target_image_id=f"b{i}_target",
            positive_image_ids=[f"b{i}_target"],
        )
        for i in range(8)
    ]
    rows[1]["subjects"][0]["identity_ids"] = ["0"]
    rows[2]["positive_image_ids"].append("b1_other")
    rows[3]["query_image_id"] = rows[2]["target_image_id"]
    folds, digest = crossfit_folds(rows)
    assert len({folds[str(i)] for i in range(4)}) == 1
    assert len(set(folds.values())) == 5
    assert crossfit_folds(rows[::-1]) == (folds, digest)
    with pytest.raises(ValueError):
        crossfit_folds(rows, 4)


def test_epoch_selection_pair_weights_and_earliest_tie():
    histories = [
        [{"epoch": e, "inner": {"loss": losses[e - 1]}} for e in (1, 2, 3)]
        for losses in ([0, 2, 0], *[[2, 0, 2]] * 4)
    ]
    assert fit.choose_epoch(histories, [20, 1, 1, 1, 1])[0] == 1
    assert fit.choose_epoch(histories, [1] * 5)[0] == 2


@pytest.fixture
def reader_bundle(tmp_path):
    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["seed"] = 0
    cfg["role_reader"]["epochs"] = 2
    cfg["runtime"]["device"] = "cpu"
    root = tmp_path / "final"
    (root / "splits").mkdir(parents=True)
    cfg["data"]["final_dir"] = str(root)
    cfg["supervision"]["cache_path"] = str(tmp_path / "supervision.json")
    rows, pairs, labels = [], [], {}
    for q in range(10):
        row = sample(str(q))
        row.update(
            query_image_id=f"a{q // 2}_reference",
            target_image_id=f"a{q // 2}_{q}",
            positive_image_ids=[f"a{q // 2}_{q}"],
        )
        for s in row["subjects"]:
            s["identity_ids"] = [f"id{q // 2}-{s['subject_id']}"]
        labels[row["target_image_id"]] = [s["identity_ids"][0] for s in row["subjects"]]
        rows.append(row)
        pairs.append(
            {
                "split": "train",
                "status": "verified",
                "sample_id": str(q),
                "pair_id": str(q),
                "case_type": "DUAL",
                "target_image_id": row["target_image_id"],
                "negative_change": "Subject 2 wears red while Subject 1 sits",
            }
        )
    (root / "splits/train.txt").write_text("\n".join(str(i) for i in range(10)))
    # Routing must not decode held-out identity payloads.
    val = sample("VAL")
    (root / "samples.jsonl").write_text(
        "\n".join(map(json.dumps, rows + [val]))
        + '\n{"sample_id":"TEST","payload":INVALID}\n'
    )
    (root / "context_pairs.jsonl").write_text(
        "\n".join(map(json.dumps, pairs)) + '\n{"split":"test","payload":INVALID}\n'
    )
    Path(cfg["supervision"]["cache_path"]).write_text(
        json.dumps({"identities": labels})[:-1] + ',"TEST":INVALID}'
    )
    reader = RoleReader(cfg, "cpu", resources(cfg))
    ev = SimpleNamespace(
        cfg=cfg,
        device="cpu",
        reader_resources=reader.resources,
        scene_logit_scale=10.0,
        banks={
            "train": [{"sample_ids": [str(i) for i in range(10)], "split": "train"}],
            "val": [{"sample_ids": ["VAL"], "split": "val"}],
        },
        condition_sentences=cached(reader, rows + [val]),
        condition_sentence_index={str(i): i for i in range(10)} | {"VAL": 10},
        image_ids=list(labels),
        offsets=torch.arange(11) * 2,
        body=F.normalize(torch.randn(20, 768), dim=-1),
        head=F.normalize(torch.randn(20, 768), dim=-1),
        head_valid=torch.ones(20, dtype=torch.bool),
    )
    return cfg, ev, rows


@pytest.mark.parametrize("seed", [0, 7, 21])
def test_reader_fits_only_TRAIN_ownership_and_exact_resume(
    reader_bundle, tmp_path, monkeypatch, seed
):
    cfg, ev, rows = reader_bundle
    cfg["pipeline"]["seed"] = seed
    real = fit.stage
    calls = []

    def observed(cfg, evidence, examples, training, held, *args, **kwargs):
        assert set(evidence.banks) == {"train"}
        assert all(r["sample"]["sample_id"] != "VAL" for r in examples)
        ids = [r["sample"]["sample_id"] for r in examples]
        calls.append(({ids[i] for i in training}, {ids[i] for i in held}))
        return real(cfg, evidence, examples, training, held, *args, **kwargs)

    monkeypatch.setattr(fit, "stage", observed)
    seed_everything(seed)
    rng = tensor_digest(rng_state())
    inner, folds, selection = fit.fit_readers(cfg, ev, tmp_path / "reader")
    assert rng == tensor_digest(rng_state())
    assert len(calls) == 5
    by_id = {r["sample_id"]: r for r in rows}
    for f, (training, held) in enumerate(calls[:5]):
        assert all(folds[s] == f for s in held)
        assert not {by_id[s]["query_image_id"] for s in held} & {
            by_id[s]["query_image_id"] for s in training
        }
        assert not {
            i for s in held for t in by_id[s]["subjects"] for i in t["identity_ids"]
        } & {
            i for s in training for t in by_id[s]["subjects"] for i in t["identity_ids"]
        }
    fit.assemble_views(cfg, ev, inner, folds)
    first = ev.condition_views.vectors.clone()
    from rcr.whoweave.reader.views import read_views

    val = [sample("VAL")]
    expected = sum(read_views(r, ev, val) for r in inner.values()) / 5
    torch.testing.assert_close(first[-1:], expected)
    inner2, folds2, selection2 = fit.fit_readers(cfg, ev, tmp_path / "reader")
    assert folds2 == folds and selection2 == selection
    fit.assemble_views(cfg, ev, inner2, folds2)
    assert torch.equal(first, ev.condition_views.vectors)
    with pytest.raises(PermissionError):
        load_targets(cfg, ev, ["VAL"])
    monkeypatch.setenv("WHOWEAVE_TEST_GATE", "test")
    with pytest.raises(PermissionError):
        fit.fit_readers(cfg, ev, tmp_path / "refused")


def test_stage_snapshots_match_straight_fit_and_interrupted_resume(
    reader_bundle, tmp_path
):
    cfg, ev, _ = reader_bundle
    examples, _ = load_targets(cfg, ev)
    args = (cfg, ev, examples, list(range(8)), [8, 9])
    complete, _ = stage.stage(*args, 2, 0, tmp_path / "all", "fixed", keep_epochs=True)
    for epoch in (1, 2):
        straight, _ = stage.stage(
            cfg,
            ev,
            examples,
            list(range(8)),
            [],
            epoch,
            0,
            tmp_path / f"straight-{epoch}",
            "fixed",
        )
        snapshot = torch.load(tmp_path / f"all/epoch-{epoch}.pt", weights_only=True)
        assert tensor_digest(straight.state_dict()) == tensor_digest(
            snapshot["model_state_dict"]
        )
    stage.stage(*args, 1, 0, tmp_path / "resume", "fixed", keep_epochs=True)
    resumed, _ = stage.stage(
        *args, 2, 0, tmp_path / "resume", "fixed", keep_epochs=True
    )
    assert tensor_digest(complete.state_dict()) == tensor_digest(resumed.state_dict())
    a, b = [
        torch.load(tmp_path / folder / "last.pt", weights_only=True)
        for folder in ("all", "resume")
    ]
    assert tensor_digest(a["optimizer_state_dict"]) == tensor_digest(
        b["optimizer_state_dict"]
    )
    assert tensor_digest(a["rng_state"]) == tensor_digest(b["rng_state"])


def test_strict_filter_reasons_and_no_reader_label_lookup_at_inference():
    one = {"subjects": [{"identity_ids": ["1"]}, {"identity_ids": ["2"]}]}
    assert strict_slots(one, ["1", "2"]) == ([0, 1], "kept")
    assert strict_slots(one, ["1", "1"])[1] == "not_exactly_one_crop"
    group = copy.deepcopy(one)
    group["subjects"][0]["identity_ids"].append("3")
    assert strict_slots(group, ["1", "2"])[1] == "several_people"


def test_member_targets_keep_the_single_person_loss_and_average_groups(reader_bundle):
    cfg, ev, rows = reader_bundle
    ev.head_valid[1] = False
    members, counts = load_targets(cfg, ev)
    cfg["role_reader"]["targets"] = "single"
    single, old_counts = load_targets(cfg, ev)
    assert counts == old_counts and len(members) == 10
    views = F.normalize(torch.randn(10, 2, 768), dim=-1)
    targets, old = (
        torch.stack([e["target"] for e in rows]) for rows in (members, single)
    )
    # The original Eq. 4 target: normalized body plus valid head, one crop each.
    direct = F.normalize(ev.body + ev.head * ev.head_valid[:, None], dim=-1)
    assert torch.equal(old, direct.view(10, 2, 768))
    assert torch.equal(targets, old)
    assert torch.equal(role_loss(views, targets, 10), role_loss(views, old, 10))

    group = {"subjects": [{"identity_ids": ["1", "3", "4"]}, {"identity_ids": ["2"]}]}
    assert member_slots(group, ["1", "2", "3", None]) == ([[0, 2], [1]], "kept")
    assert member_slots(group, ["1", "2", "3", "3"]) == ([[0], [1]], "kept")
    assert member_slots(group, ["1", None, "3"])[1] == "no_matched_member"
    expected = F.normalize((direct[0] + direct[2]) / 2, dim=-1)
    torch.testing.assert_close(subject_target(ev, [0, 2]), expected)


def test_registered_TRAIN_cohort_and_fold_balance():
    """Reads TRAIN rows and their cached alignment only; skips without local data."""
    root = Path("dataset/data/final")
    ids = (
        (root / "splits/train.txt").read_text().split()
        if (root / "splits/train.txt").exists()
        else []
    )
    if not ids:
        pytest.skip("local TRAIN data unavailable")
    rows = list(selected_jsonl(root / "samples.jsonl", "sample_id", set(ids)))
    folds, _ = crossfit_folds(rows)
    assert sorted(Counter(folds.values()).values()) == [978, 978, 979, 979, 979]
    pairs = verified_pairs(root / "context_pairs.jsonl", "train", set(ids))
    assert Counter(p["case_type"] for p in pairs) == {"DUAL": 394, "RELATIONAL": 465}
    assert {
        case: [
            sum(r["case_type"] == case and folds[r["sample_id"]] == f for r in rows)
            for f in range(5)
        ]
        for case in ("DUAL", "RELATIONAL")
    } == {"DUAL": [71, 51, 129, 75, 68], "RELATIONAL": [86, 71, 95, 134, 79]}
    cache = Path("cache/train-supervision.json")
    if not cache.is_file():
        pytest.skip("local TRAIN supervision cache unavailable")
    labels = object_spans(object_spans(cache.read_text())["identities"])
    samples = {r["sample_id"]: r for r in rows}
    counts = Counter()
    for pair in pairs:
        row = samples[pair["sample_id"]]
        _, reason = strict_slots(row, json.loads(labels[row["target_image_id"]]))
        counts[pair["case_type"] + "/" + reason] += 1
    assert counts == {
        "DUAL/kept": 359,
        "RELATIONAL/kept": 419,
        "DUAL/not_exactly_one_crop": 30,
        "RELATIONAL/not_exactly_one_crop": 36,
        "DUAL/several_people": 5,
        "RELATIONAL/several_people": 10,
    }


def test_equal_Subject_views_match_shared_sentence_intermediates_exactly(monkeypatch):
    from test_whoweave_consistency import RerankingTest

    from rcr.whoweave.rerank.model import (
        AdaptivePersonSceneInteraction,
        IdentityBoundReranker,
    )
    from rcr.whoweave.rerank.train import fit_normalization_moments

    case = RerankingTest()
    case.setUp()
    model = case.model
    with torch.no_grad():
        model.pair_reader.crop_projections.normal_(0, 0.02)
        for parameter in model.scene_interaction.parameters():
            parameter.normal_(0, 0.02)
        model.fusion.output_layer.weight.normal_(0, 0.02)
    reference = copy.deepcopy(model)

    # Independent implementation of the shared-vector equations.
    def pair_sentence(self, ev, text, flat_b, sub):
        return ev.condition_sentences[text[flat_b]]

    def scene_sentence(self, ev, text):
        sentence = ev.condition_sentences[text].float()
        return sentence[:, None].repeat(1, 3, 1)[:, :2]

    import types

    reference.condition_views = types.MethodType(pair_sentence, reference)
    reference.scene_interaction.condition_views = types.MethodType(
        scene_sentence, reference.scene_interaction
    )
    pick = torch.arange(2)
    actual = model.features(case.ev, case.run_data, pick)
    expected = reference.features(case.ev, case.run_data, pick)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    x, local, member, owner = actual
    normalized = (x - case.stats["pair_features"][0]) / case.stats["pair_features"][1]
    assert torch.equal(
        model.pool_person_features(
            normalized, local, member, owner, 2, 2, case.run_data, pick
        ),
        reference.pool_person_features(
            normalized, local, member, owner, 2, 2, case.run_data, pick
        ),
    )
    assert torch.equal(
        model(case.ev, case.run_data, pick, case.stats),
        reference(case.ev, case.run_data, pick, case.stats),
    )
    cfg = load_config("configs/whoweave.yaml")
    moments = fit_normalization_moments(case.ev, [case.run_data], pick, cfg)
    with monkeypatch.context() as patch:
        patch.setattr(IdentityBoundReranker, "condition_views", pair_sentence)
        patch.setattr(AdaptivePersonSceneInteraction, "condition_views", scene_sentence)
        shared_moments = fit_normalization_moments(case.ev, [case.run_data], pick, cfg)
    assert all(
        torch.equal(a, b)
        for key in moments
        for a, b in zip(moments[key], shared_moments[key], strict=True)
    )


def test_main_pair_probes_reencode_text_and_keep_membership_shortlist_and_images(
    tmp_path,
):
    import numpy as np
    from test_whoweave_consistency import RerankingTest

    from rcr.whoweave.reader.pairs import (
        pair_records,
        replace_conditions,
        summarize_records,
    )
    from rcr.whoweave.reader.views import ViewTable
    from rcr.whoweave.rerank.evaluate import score_shortlist

    cfg = load_config("configs/whoweave.yaml")
    cfg["data"]["final_dir"] = str(tmp_path)
    cfg["rerank"]["evaluate"]["batch_size"] = 2
    case = RerankingTest()
    case.setUp()
    ev, run = case.ev, case.run_data
    rows = [sample("q0"), sample("q1")]
    raw = RoleReader(cfg, "cpu", resources(cfg))
    with torch.no_grad():
        raw.R.weight.normal_(0, 0.1)
    reader = SubjectConditionReader(raw)
    ev.condition_sentences = cached(raw, rows)
    ev.condition_views = ViewTable(reader, rows, reader(rows, ev.condition_sentences))
    ev.image_ids = ["album_0", "album_1"]
    run.update(
        split="train",
        public_subject_counts=torch.tensor([2, 2]),
        within_candidate_position=torch.tensor([0, 1] * 4),
        flat_detection_counts=torch.tensor([2] * 4),
        candidate_keys=[(q, i) for q in run["sample_ids"] for i in ev.image_ids],
        case_types=np.array(["DUAL", "RELATIONAL"]),
        album_components=np.array(["album", "album"]),
    )
    run["reference_detection_rows"][1, 1] = -1
    pairs = [
        dict(
            pair_id=str(q),
            sample_id=row["sample_id"],
            split="train",
            status="verified",
            target_image_id=ev.image_ids[q],
            case_type=run["case_types"][q],
            negative_change=(
                "Subject 2 wears red while Subject 1 sits"
                if q == 0
                else "Subject 1 stands while Subject 2 sits"
            ),
        )
        for q, row in enumerate(rows)
    ]
    (tmp_path / "context_pairs.jsonl").write_text(
        "\n".join(map(json.dumps, pairs)) + '\n{"split":"test","payload":INVALID}\n'
    )

    def digest_run():
        return tensor_digest(
            {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in run.items()}
        )

    before = digest_run(), tensor_digest(ev.condition_sentences)
    records, excluded = pair_records(cfg, ev, case.model, case.stats, run)
    assert not excluded and len(records) == 2
    assert records[0]["role_only"] and not records[1]["role_only"]
    assert records[0]["both_members"] and not records[1]["both_members"]
    changed = [
        {**row, "final_change": pairs[q]["negative_change"]}
        for q, row in enumerate(rows)
    ]
    modified, sub = replace_conditions(cfg, ev, run, changed)
    expected = score_shortlist(modified, case.model, case.stats, sub, 2)
    assert [r["T_score"] for r in records] == [float(expected[q, q]) for q in range(2)]
    assert torch.equal(
        modified.condition_views.vectors, reader(changed, modified.condition_sentences)
    )
    assert torch.equal(sub["image_features"], run["image_features"])
    assert torch.equal(sub["candidate_image_indices"], run["candidate_image_indices"])
    assert torch.equal(
        sub["reference_subject_indices"], run["reference_subject_indices"]
    )
    assert (digest_run(), tensor_digest(ev.condition_sentences)) == before
    report = summarize_records(records, draws=20)
    assert report["edited/including_missing/RELATIONAL"]["missing_members"] == 1
    assert report["edited/both_members/RELATIONAL"]["n"] == 0
    assert report["role_only/both_members/DUAL"]["M"]["name"] == "role correctness"
    assert (
        report["edited/including_missing/RELATIONAL"]["M"]["name"]
        == "membership sensitivity"
    )
    with pytest.raises(PermissionError):
        pair_records(cfg, ev, case.model, case.stats, {**run, "split": "test"})
