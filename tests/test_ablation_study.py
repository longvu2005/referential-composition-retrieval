"""Mechanics of the frozen-main extension, with synthetic public inputs only."""

import copy
import hashlib
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from test_whoweave_ablations import synthetic_case

from rcr.common import provenance
from rcr.common.config import load_config
from rcr.common.official import campaign_inputs, official_methods, study
from rcr.whoweave.ablation import build_reranker
from rcr.whoweave.ablation.views import (
    RECONSTRUCTION_ATOL,
    RoleViews,
    check_reconstruction,
    condition_table,
)
from rcr.whoweave.diagnostics import relabel as joint
from rcr.whoweave.diagnostics import run_study
from rcr.whoweave.diagnostics.exchange import (
    exchange_hook,
    verified_diagnostics,
    wrong_person,
)
from rcr.whoweave.diagnostics.relabel import (
    agreements,
    members,
    relabel,
    reordered_labels,
)
from rcr.whoweave.features.public_text import condition_spans
from rcr.whoweave.reader.pairs import swap_memberships
from rcr.whoweave.reader.views import ViewTable
from rcr.whoweave.rerank.evaluate import score_shortlist
from tools import sigir_report
from tools.sigir_report import accuracy_summary, endpoints, interaction, supported

NEW = [
    "shared-condition",
    "shared-independent-pooling",
    "unanchored-roles",
    "without-cross-fitting",
]


def test_source_inventory_and_resume(tmp_path, monkeypatch):
    root = provenance.REPOSITORY
    inventory = json.loads((root / "configs/main_source.json").read_text())
    for _, path in provenance._sources():
        target = tmp_path / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    shutil.copyfile(
        root / "configs/main_source.json", tmp_path / "configs/main_source.json"
    )
    assert len(inventory["files"]) == 122
    digest = "31ab364d809fafb8fde1576d61bfc55caf6d922dd83d4b19d9081f6f3e071a5d"
    monkeypatch.setattr(provenance, "REPOSITORY", tmp_path)

    def current():
        provenance.source_digest.cache_clear()
        return provenance.source_digest()

    try:
        assert current() == digest
        initial = provenance.extension_digest()
        out = tmp_path / "fit"
        provenance.fit_extension(out, create=True)
        path = tmp_path / "tools/probes.py"
        path.write_bytes(path.read_bytes() + b"\n")
        assert current() == digest and provenance.extension_digest() != initial
        with pytest.raises(ValueError, match="extension"):
            provenance.fit_extension(out, create=True)
        path = tmp_path / "src/rcr/whoweave/rerank/model.py"
        path.write_bytes(path.read_bytes() + b"\n")
        fallback = hashlib.sha256()
        for label, file in provenance._sources():
            fallback.update(label.encode())
            fallback.update(file.read_bytes())
        assert current() == fallback.hexdigest() != digest
        inventory["extension"].append("src/rcr/whoweave/rerank/model.py")
        (tmp_path / "configs/main_source.json").write_text(json.dumps(inventory))
        assert current() != digest
        with pytest.raises(ValueError, match="inventory"):
            provenance.extension_digest()
    finally:
        provenance.source_digest.cache_clear()


def setup_arm(name):
    case = synthetic_case()
    cfg = load_config("configs/whoweave.yaml")
    cfg["ablation"] = name
    torch.manual_seed(13)
    case.model = build_reranker(cfg)
    with torch.no_grad():
        case.model.fusion.output_layer.weight.normal_()
        scene = case.model.scene_interaction
        if hasattr(scene, "partition_gate_weight"):
            scene.partition_gate_weight.fill_(0.7)
        case.ev.condition_views.vectors[:, 1].neg_()
    case.ev.condition_sentence_index = {"q0": 0, "q1": 1}
    case.ev.banks = {"train": [{"sample_ids": ["q0"]}], "val": [{"sample_ids": ["q1"]}]}
    return cfg, case


@pytest.mark.parametrize("arm", NEW)
def test_view_replacement_and_checkpoint_round_trip(arm, tmp_path, monkeypatch):
    from rcr.whoweave.ablation import views

    cfg, case = setup_arm(arm)
    ev, run = case.ev, case.run_data
    original = ev.condition_views
    s = ev.condition_sentences

    def role(samples, cached):
        return torch.stack((cached, -cached), 1)

    def anchored(samples, cached):
        return torch.stack((2 * cached, 0 * cached), 1)

    original.reader = anchored
    original.vectors = anchored(None, s)
    original.vectors[0] = s[0]
    expected = original.vectors.clone()
    if arm == "unanchored-roles":
        outer = SimpleNamespace(
            resources=None, load=lambda: SimpleNamespace(reader=role)
        )
        original.reader = outer
        path = tmp_path / "role-reader/inner-3/epoch-7.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"held out")
        entry = {
            "fold": 3,
            "signature": "fold-3",
            "held_out_ids": ["q0"],
            "epoch_sha256": {"7": provenance.sha256_file(path)},
        }
        record = {
            "sample_ids": ["q0"],
            "validation_ids": ["q1"],
            "selection": {"selected_epochs": 7, "inner": [entry]},
        }
        monkeypatch.setattr(views, "load_phase", lambda *_: {"values": record})
        monkeypatch.setattr(
            views, "phase_path", lambda *_: tmp_path / "fitted/role-reader.pt"
        )

        def snapshot(cfg, ev, source, signature, epoch):
            assert (source, signature, epoch) == (path, "fold-3", 7)
            return SimpleNamespace(
                reader=lambda rows, cached: cached[:, None].expand(-1, 2, -1)
            )

        monkeypatch.setattr(views, "snapshot_reader", snapshot)
        expected[1] = role(None, s)[1]
    elif arm == "without-cross-fitting":
        expected[0] = anchored(None, s)[0]
    else:
        expected = s[:, None].expand(-1, 2, -1)
    ev.condition_views = condition_table(cfg, ev)
    assert torch.equal(ev.condition_views.vectors, expected)
    changed = ev.condition_views.reencode(original.samples, -s)
    assert torch.equal(changed.vectors, -expected)
    # Identical model construction (B1 for B3), with exactly the expected views.
    reference = copy.copy(ev)
    reference.condition_views = ViewTable(None, original.samples, expected)
    base = "independent-pooling" if arm == "shared-independent-pooling" else None
    _, reference_case = setup_arm(base)

    def capture(model, evidence):
        seen = {}

        def wrap(owner, name, key, indices):
            fn = getattr(owner, name)

            def traced(*args):
                seen[key] = [args[i].detach().clone() for i in indices]
                return fn(*args)

            monkeypatch.setattr(owner, name, traced)

        wrap(model.pair_reader, "conditions", "crop", [1, 2])
        wrap(model.scene_interaction, "selection", "apsi", [1, 2, 3, 4])
        wrap(model, "pool_person_features", "pool", [0, 1, 2, 3])
        wrap(model.fusion, "forward", "fusion", [0, 3])
        pick = torch.arange(2)
        scores = model(evidence, run, pick, case.stats)
        scores.sum().backward()
        assert model.fusion.output_layer.weight.grad.abs().sum() > 0
        return seen, scores

    seen, scores = capture(case.model, ev)
    control, baseline = capture(reference_case.model, reference)
    for k in seen:
        for x, y in zip(seen[k], control[k], strict=True):
            assert torch.equal(x, y), k
    assert torch.equal(scores, baseline)
    checkpoint = tmp_path / "model.pt"
    torch.save(case.model.state_dict(), checkpoint)
    restored = build_reranker(cfg)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(
        score_shortlist(ev, restored, case.stats, run, 2), scores
    )


def test_role_fallback_and_reconstruction_threshold():
    cached = torch.tensor([[0.0, -0.0, 1.0]])
    reader = RoleViews(lambda rows, s: s[:, None].expand(-1, 2, -1), {})
    roles = reader([{"sample_id": "one"}], cached)
    assert torch.equal(roles[:, 0].view(torch.int32), cached.view(torch.int32))
    check_reconstruction(cached, roles, roles + 0.5 * RECONSTRUCTION_ATOL)
    with pytest.raises(AssertionError):
        check_reconstruction(cached, roles, roles + 2 * RECONSTRUCTION_ATOL)


@pytest.mark.parametrize(
    "name", [m for m in official_methods() if m != "image-level-fusion"]
)
def test_one_membership_intervention_and_structural_ties(name):
    cfg, case = setup_arm(None if name == "main" else name)
    ev, run = case.ev, case.run_data
    run["reference_detection_rows"] = torch.tensor([[0, 1, 6], [0, 1, -1]])
    run["reference_subject_indices"] = torch.tensor([[0, 0, 1], [0, 1, -1]])
    if name in ("shared-condition", "shared-independent-pooling"):
        ev.condition_views = condition_table(cfg, ev)
    other = copy.copy(ev)
    table = ev.condition_views
    other.condition_views = ViewTable(None, table.samples, table.vectors.flip(1))
    swapped = swap_memberships(run)
    for q in range(2):
        valid = run["reference_detection_rows"][q] >= 0
        assert torch.equal(
            table.vectors[q, swapped["reference_subject_indices"][q, valid]],
            other.condition_views.vectors[
                q, run["reference_subject_indices"][q, valid]
            ],
        )

    def score(ev, run):
        return score_shortlist(ev, case.model, case.stats, run, 2)

    moved = score(ev, swapped)
    torch.testing.assert_close(moved, score(other, run), atol=1e-6, rtol=1e-5)
    if name in ("shared-condition", "shared-independent-pooling"):
        assert torch.equal(moved, score(ev, run))
    if name == "independent-pooling":
        base = score(ev, run)
        torch.testing.assert_close(moved[1], base[1], atol=1e-6, rtol=1e-5)
        assert not torch.allclose(base[0], moved[0])


@pytest.mark.parametrize("name", [None, "without-position-logits"])
def test_context_partition_and_gate_by_person(name):
    _, case = setup_arm(name)
    ev, run = case.ev, case.run_data
    model = case.model
    scene = model.scene_interaction
    pick = torch.tensor([0])
    ev.subject_views = ev.condition_views.batch(run, pick)
    rows = torch.tensor([2, 3])
    owner = torch.zeros(2, dtype=torch.long)
    text = run["condition_sentence_rows"][pick]
    value, partition, covered = scene.context(
        model.pair_reader, ev, run, pick, owner, owner, rows, text
    )
    scene.collect_pair_diagnostics = True
    scene.mix(
        [torch.ones(2, 2)],
        value,
        partition,
        covered,
        ev,
        text,
        owner,
        torch.tensor([0, 1]),
    )
    share, _ = scene._gate_pairs
    for v in (value, partition, share):
        if name:
            assert torch.equal(v[0], v[1])
        else:
            assert (v[0] != v[1]).all()


@pytest.mark.parametrize("kind", ["context", "crop", "both"])
def test_wrong_person_exchange_is_query_local(kind):
    # Query 1 sees the very same target rows as query 0.
    rows = torch.tensor([5, 6, 7, 8, 5, 6, 7, 8])
    owner = torch.tensor([0] * 4 + [1] * 4)
    local = torch.tensor([0, 0, 0, 1, 2, 2, 2, 3])
    cos = [(rows * scale)[:, None] for scale in (2, 3)]
    args = (
        cos,
        None,
        None,
        None,
        torch.tensor([0, 1]),
        None,
        local,
        owner,
        rows,
        None,
        None,
    )
    changed = exchange_hook({0: [(5, 6)]}, kind)(None, args)
    swapped = torch.tensor([6, 5, 7, 8, 5, 6, 7, 8])
    assert torch.equal(changed[8], rows if kind == "crop" else swapped)
    for matrix, scale in zip(changed[0], (2, 3), strict=True):
        assert torch.equal(
            matrix[:, 0], (rows if kind == "context" else swapped) * scale
        )


@pytest.mark.parametrize("name", ["without-apsi", "without-position-logits", None])
def test_context_exchange_ties_and_untouched_candidates(name):
    _, case = setup_arm(name)

    def score():
        return score_shortlist(case.ev, case.model, case.stats, case.run_data, 2)

    base = score()
    with case.model.scene_interaction.register_forward_pre_hook(
        exchange_hook({0: [(2, 3)]}, "context")
    ):
        moved = score()
    assert torch.equal(base[1], moved[1]) and base[0, 1] == moved[0, 1]
    assert bool(base[0, 0] == moved[0, 0]) == bool(name)


def test_joint_relabel_and_agreements():
    row = {
        "final_desc": "Identify Subject 1 as L and Subject 2 as R",
        "final_change": "Subject 1 waves at Subject 2",
        "subjects": [{"subject_id": 1}, {"subject_id": 2}],
    }
    other = relabel(row)
    assert other["final_desc"] == "Identify Subject 2 as L and Subject 1 as R"
    assert other["final_change"] == "Subject 2 waves at Subject 1"
    assert condition_spans(row)[0] != condition_spans(other)[0]
    assert relabel(other) == row
    run = {
        "candidate_image_indices": torch.tensor([[0, 1]]),
        "tail_image_indices": torch.tensor([[2, 3]]),
        "reference_detection_rows": torch.tensor([[2, 3]]),
        "reference_subject_indices": torch.tensor([[0, 1]]),
        "num_full_positives": torch.tensor([1]),
    }
    for key in ("id_positive_mask", "full_positive_mask"):
        run[key] = torch.tensor([[True, False]])
        run["tail_" + key] = torch.tensor([[False, False]])
    alt = {
        **run,
        "candidate_image_indices": torch.tensor([[1, 2]]),
        "tail_image_indices": torch.tensor([[0, 3]]),
        "reference_subject_indices": torch.tensor([[1, 0]]),
    }
    assert members(run, 0) == members(alt, 0, True)
    moved = reordered_labels(run, alt)
    assert moved["tail_full_positive_mask"].tolist() == [[True, False]]
    a = agreements([0, 1, 2, 3], [1, 2, 0, 3], {0: 0.0, 1: 2.0}, {1: 3.0, 2: 1.0})
    assert a == pytest.approx(
        dict(
            shortlist_overlap=0.5,
            top1_agreement=0,
            top10_overlap=1,
            kendall_tau_b=1 / 3,
            mean_abs_score_change_sd=1,
        )
    )


@pytest.mark.parametrize("split", ["val", "test"])
def test_joint_missing_scene_uses_runtime_root(cached_workflow, monkeypatch, split):
    from rcr.common.data import load_rcr_inputs
    from rcr.whoweave.evidence import scene_tokens
    from rcr.whoweave.evidence.scene_inputs import read_scene_input
    from rcr.whoweave.grounding import oracle

    cfg = cached_workflow
    data = load_rcr_inputs(cfg["data"]["final_dir"])  # Default root from grounding.
    sample = data.samples[0]
    image_id = sample["query_image_id"]
    path = Path(cfg["data"]["image_root"]) / data.images_by_id[image_id]["path"]
    path.parent.mkdir(parents=True)
    Image.new("RGB", (2, 3)).save(path)
    directory = Path(cfg["grounding"]["predictions_path"]).parent
    for suffix in ("vectors", "token-states"):
        prefix = "test-" if split == "test" else ""
        (directory / f"{prefix}description-{suffix}.pt").touch()
    torch.save({"model_state_dict": {}}, directory / "reference-grounder.pt")

    def items(cfg, *, test_only):
        assert test_only == (split == "test")
        item = dict(body=None, head=None, geom=None, text_start=0, text=torch.ones(2))
        tokens = dict(states=torch.ones(2), token_lengths=torch.ones(2))
        return data, {sample["sample_id"]: item}, None, None, tokens, "cpu"

    monkeypatch.setattr(joint.grounding, "_grounding_items", items)
    monkeypatch.setattr(joint, "ReferenceSetGrounder", lambda cfg: torch.nn.Identity())
    monkeypatch.setattr(joint.grounding, "predict_member_sets", lambda *args: [{}])
    scene_data, _, _ = joint.ground_again(cfg, split, [sample], True)
    assert data.image_root != scene_data.image_root
    cfg["evidence"]["scene_tokens"].update(native_grid_size=1, prepared_image_dir=None)
    cfg["rerank"]["model"]["apsi"]["grid_size"] = 1
    common = dict(image_ids=[image_id], image_sizes=torch.tensor([[2, 3]]))
    monkeypatch.setattr(oracle, "load_evidence_artifact", lambda path: common)

    @contextmanager
    def units(cfg, data, common, missing, device):
        assert missing == [0]
        assert read_scene_input(cfg, data, common, missing[0]).size == (2, 3)
        yield np.ones((1, 1, 1), dtype=np.float32)

    monkeypatch.setattr(scene_tokens, "native_scene_units", units)
    cache = SimpleNamespace(
        image_to_row=torch.tensor([-1]),
        coordinates=torch.empty(0, 1, 1),
        basis=torch.ones(1, 1),
    )
    ev = SimpleNamespace(scene_tokens=cache, device="cpu")
    joint.extend_oracle_scene(ev, cfg, scene_data, torch.tensor([[0]]))
    assert cache.image_to_row.tolist() == [0] and cache.coordinates.item() == 1


@pytest.mark.parametrize("reuse", [False, True])
def test_joint_uses_official_test_captions(cached_workflow, monkeypatch, reuse):
    from rcr.common import campaign, detection, official
    from rcr.common.data import load_rcr_inputs
    from rcr.whoweave.evidence import candidate_bank
    from rcr.whoweave.features import build, encoders, test_inputs

    cfg = cached_workflow
    main = official.method_config(cfg, 7, "main")
    parent = campaign.main_manifest_path(main)
    parent.parent.mkdir(parents=True)
    parent.touch()
    monkeypatch.setenv("ALLOW_TEST", "1")
    monkeypatch.setenv("WHOWEAVE_TEST_GATE", "test")
    monkeypatch.setattr(campaign, "verify_seed", lambda _: "main")
    monkeypatch.setattr(official, "verify_official_manifest", lambda _: "matrix")
    if not reuse:
        # Force the frozen resolver down its seed-local feature path.
        monkeypatch.setattr(
            detection, "DetectionCache", lambda _: SimpleNamespace(image_ids=[])
        )
    bank = test_inputs.test_input_config(main)
    public = load_rcr_inputs(bank["data"]["final_dir"], splits=("test",), cfg=bank)
    samples, texts = build.split_prompts(public, ["test"])
    root = Path(cfg["data"]["pooled_text_cache"])
    if not reuse:
        root = parent.parent / "seed-7/public-test-features/text"
        monkeypatch.setattr(
            encoders,
            "encode_native_text",
            lambda rows, *a, **kw: torch.ones(len(rows), 768),
        )
        encoders.build_pooled_text_cache(texts, root, "cpu")
    assert Path(bank["data"]["pooled_text_cache"]) == root
    cache = encoders.PooledTextCache(root)
    stored = cache.get(texts)
    calls = []

    def encode(rows, device, *, batch_size):
        calls.extend(rows)
        return (stored[0] + 1e-5).expand(len(rows), -1)

    monkeypatch.setattr(candidate_bank, "encode_native_text", encode)
    monkeypatch.setattr(joint, "load_phase", lambda *_: {"values": {"eos_token_id": 1}})
    monkeypatch.setattr(
        joint,
        "encode_sentences",
        lambda cfg, rows, *a: (torch.ones(len(rows), 768), [True] * len(rows)),
    )
    view = test_inputs.test_input_config(
        official.method_config(cfg, 7, "shared-condition")
    )
    assert Path(view["data"]["pooled_text_cache"]) == root
    ev = SimpleNamespace(
        cfg=view,
        device="cpu",
        condition_views=SimpleNamespace(
            reader=lambda rows, x: x[:, None].expand(-1, 2, -1)
        ),
    )
    _, original = joint.text_evidence(ev, samples)
    assert not calls
    assert torch.equal(original.get(texts).view(torch.int32), stored.view(torch.int32))

    changed = dict(relabel(samples[0]), sample_id="changed")
    prompt = joint.caption_prompt(changed)
    _, mixed = joint.text_evidence(ev, [*samples, changed])
    assert calls == [prompt]
    assert torch.equal(mixed.get(texts).view(torch.int32), stored.view(torch.int32))
    assert torch.equal(mixed.get([prompt]), stored[:1] + 1e-5)
    assert prompt not in encoders.PooledTextCache(root)


def test_joint_noop_requires_exact_order_and_membership():
    run = dict(
        candidate_image_indices=torch.tensor([[1, 2]]).repeat(200, 1),
        tail_image_indices=torch.tensor([[3, 4, 5]]).repeat(200, 1),
        public_subject_counts=torch.full((200,), 2),
        reference_detection_rows=torch.tensor([[7, 8]]).repeat(200, 1),
        reference_subject_indices=torch.tensor([[0, 1]]).repeat(200, 1),
    )
    joint.check_noop(run, run)
    other = copy.deepcopy(run)
    other["tail_image_indices"][0] = torch.tensor([3, 5, 4])
    with pytest.raises(ValueError, match="1/200 queries, first affected rank 4"):
        joint.check_noop(run, other)
    other["candidate_image_indices"][1] = torch.tensor([2, 1])
    with pytest.raises(ValueError, match="2/200 queries, first affected rank 1"):
        joint.check_noop(run, other)
    with pytest.raises(ValueError, match="membership differs for 200/200 queries"):
        joint.check_noop(run, swap_memberships(run))


def test_bootstrap_inputs_and_registration():
    ap = {
        "Main": [[0.9, 0.4]],
        "A1": [[0.4, 0.1]],
        "B1": [[0.3, 0.6]],
        "B3": [[0.1, 0.2]],
    }
    np.testing.assert_allclose(interaction(ap, study()["interaction"]), [[0.3, -0.1]])
    q = {
        "full_ap": np.array([1.0, 0.0, 1.0, 1.0, 1.0]),
        "case_types": np.array(["INDIVIDUAL", "GROUP", "DUAL", "DUAL", "RELATIONAL"]),
    }
    q.update(id_r1=q["full_ap"], id_filtered_full_ap=q["full_ap"])
    assert endpoints(q)["Full"] == 80 and endpoints(q)["Macro"] == 75
    q["full_ap"][-1] = 0
    assert endpoints(q)["TWO-SUBJECT"] == pytest.approx(200 / 3)
    group = [
        dict(
            sample_id=str(i),
            pair_id=str(i),
            case="DUAL",
            album="a",
            M_margin=m,
            M_ap_change=0.01,
        )
        for i, m in enumerate((1, 1, 0))
    ]
    result = accuracy_summary([group] * 3, "M")
    assert result["delta_points"] == pytest.approx(250 / 3) and supported(result)
    assert not supported({**result, "ci95": [50, 99]})
    assert not supported({**result, "signs": [1, -1, 1]})


@pytest.mark.parametrize(
    ("ci", "expected"),
    [
        ([-2, 1], "weak check passed"),
        ([-2, 0], "weak check passed"),
        ([-2, -0.01], "weak check failed"),
        (None, "weak check unavailable"),
    ],
)
def test_identity_checks_use_upper_bound_of_main_minus_c1(ci, expected):
    plan = study()
    # Input bundles store the opposite direction (arm minus main).
    estimate = dict(
        delta_points=1,
        ci95=[-ci[1], -ci[0]] if ci else None,
        signs=[1, -1, 1],
        seed_points=[2, -1, 2],
        null=0,
    )
    retrieval = {name: {"minus_main": {}} for name in plan["retrieval"]}
    retrieval["without-apsi"]["minus_main"] = dict.fromkeys(
        ("Full", "ID-filtered Full", "ID-R@1"), estimate
    )
    report = dict(split="test", retrieval=retrieval, interaction={})
    rows = sigir_report.contrasts(report, plan)
    assert {r["metric"]: r["verdict"] for r in rows} == {
        "Full": "inconclusive",
        "ID-filtered Full": expected,
        "ID-R@1": expected,
    }
    assert all(r["ci95"] == ci and r["signs"] == [-1, 1, -1] for r in rows)


def test_registered_pair_accuracy_pools_only_two_subject_role_pairs():
    plan = study()
    cases = ["DUAL", "DUAL", "RELATIONAL", "DUAL", "GROUP"]
    pairs = [
        dict(
            sample_id=str(i),
            pair_id=str(i),
            case=case,
            role_only=i != 3,
            album="a",
            M_margin=1 if i < 2 else -1,
            T_margin=-1 if i < 2 else 1,
            M_ap_change=0,
            T_ap_change=0,
        )
        for i, case in enumerate(cases)
    ]
    queries = dict(
        case_types=np.array(cases),
        album_components=np.array(["a"] * len(cases)),
        M_ap_change=np.zeros(len(cases)),
        reassigned_ap_change=np.zeros(len(cases)),
    )
    detail = dict(
        pairs=pairs,
        excluded=[],
        stored_scores=dict(n=5, max_abs=0, atol=joint.NOOP_ATOL),
        W=dict(
            records=[], verified_pairs=5, unique_targets=5, eligible=0, exclusions={}
        ),
    )
    main = sigir_report.diagnostics("main", plan, [queries] * 3, [detail] * 3, "val")
    accuracy = main["accuracy"]
    for key, dual, relational in (("M", 100, 0), ("T", 0, 100)):
        assert accuracy[key]["n"] == 3
        assert accuracy[key]["delta_points"] == pytest.approx(
            (2 * dual + relational) / 3
        )
        assert accuracy[key + "/DUAL"]["delta_points"] == dual
        assert accuracy[key + "/RELATIONAL"]["delta_points"] == relational
        assert accuracy[key + "/edited"]["n"] == 1
        assert accuracy[key + "/all"]["n"] == 5
    report = dict(
        split="val",
        seeds=plan["seeds"],
        retrieval={name: {"minus_main": {}} for name in plan["retrieval"]},
        diagnostics={"main": main},
        interaction={},
        oracle_coverage=dict(eligible=0, total=5),
        probes={},
        grounding={},
    )
    report["contrasts"] = sigir_report.contrasts(report, plan)
    assert {r["metric"]: r["verdict"] for r in report["contrasts"]} == {
        "M": "supported",
        "T": "inconclusive",
        "W-context": "inconclusive",
    }
    report["retrieval"] = {}
    markdown, csv = sigir_report.render(report), sigir_report.render_csv(report)
    assert "weak check" in markdown and "cannot establish non-inferiority" in markdown
    for key in ("M/DUAL", "M/RELATIONAL", "T/DUAL", "T/RELATIONAL"):
        assert f"| main | {key} | {accuracy[key]['n']} |" in markdown
        assert f"diagnostics,main,{key},,,accuracy," in csv


def test_missing_campaign_and_test_probes_refused(tmp_path):
    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"].update(
        output_root=str(tmp_path / "official/runs"),
        results_root=str(tmp_path / "official/results"),
    )
    with pytest.raises(FileNotFoundError, match="campaign.json"):
        campaign_inputs(cfg)
    with pytest.raises(PermissionError):
        run_study(cfg, "test")
    with pytest.raises(PermissionError):
        verified_diagnostics(cfg, None, None, None, {"split": "test"}, None, None)
    with pytest.raises(PermissionError):
        wrong_person(cfg, None, None, None, {"split": "test"}, None, None)


def test_grounding_arm_reuses_frozen_descriptions(tmp_path):
    from rcr.common.protocol import seed_config
    from rcr.whoweave.grounding.ablation import grounding_variant_config
    from rcr.whoweave.grounding.paper import folder, prepare_grounding_arm

    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["output_root"] = str(tmp_path)
    main = seed_config(cfg, 7)
    arm = grounding_variant_config(main, "without-count-prior")
    with pytest.raises(FileNotFoundError):
        prepare_grounding_arm(main, arm)
    source = folder(main, None)
    source.mkdir(parents=True)
    for name in ("description-vectors.pt", "description-token-states.pt"):
        (source / name).write_bytes(b"frozen inputs")
    prepare_grounding_arm(main, arm)
    prepare_grounding_arm(main, arm)
    for path in source.iterdir():
        assert (folder(arm, None) / path.name).samefile(path)


def test_seed_feature_parent_does_not_authorize_arm(tmp_path, monkeypatch):
    from rcr.common import campaign, official, protocol

    cfg = load_config("configs/whoweave.yaml")
    cfg["pipeline"]["output_root"] = str(tmp_path)
    main = official.method_config(cfg, 7, "main")
    arm = official.method_config(cfg, 7, "shared-condition")
    parent = campaign.main_manifest_path(main)
    parent.touch()
    assert official.manifest_path(main) == official.manifest_path(arm) == parent
    assert official.matrix_path(arm) != parent
    monkeypatch.setattr(campaign, "verify_seed", lambda _: "main")
    monkeypatch.setattr(official, "verify_official_manifest", lambda _: "matrix")
    monkeypatch.setenv("WHOWEAVE_TEST_GATE", "test")
    monkeypatch.setenv("ALLOW_TEST", "1")

    @protocol.test_access_scope
    def verify():
        assert protocol.require_test_access(main) == "main"
        assert protocol.require_test_access(arm) == "matrix"
        assert protocol.require_test_access(main) == "main"

    verify()


def test_verified_target_deduplication_and_exclusions(monkeypatch):
    from rcr.whoweave.diagnostics import exchange

    cfg, case = setup_arm(None)
    run, ev = case.run_data, case.ev
    run.update(split="val", case_types=["DUAL"] * 2, album_components=["x", "y"])
    ev.offsets = torch.tensor([2, 4, 6])
    ev.image_ids = ["a", "b"]
    samples = [
        {
            "sample_id": sid,
            "subjects": [{"identity_ids": ["left"]}, {"identity_ids": ["right"]}],
        }
        for sid in run["sample_ids"]
    ]
    cache = SimpleNamespace(
        by_id={"a": 0, "b": 1, "outside": 2},
        detections=SimpleNamespace(load_geometry=lambda j: j),
    )
    monkeypatch.setattr(
        exchange,
        "load_rcr_data",
        lambda *a, **kw: SimpleNamespace(gt_head_boxes_by_image={}),
    )
    monkeypatch.setattr(exchange, "split_samples", lambda *_: samples)
    monkeypatch.setattr(exchange, "GalleryCache", lambda **_: cache)
    monkeypatch.setattr(
        exchange,
        "align_identities",
        lambda j, *a, **kw: ["left", "right"] if j == 0 else ["left", None],
    )
    pairs = [
        {"sample_id": "q0", "target_image_id": key}
        for key in ("a", "a", "b", "outside")
    ]
    scores = score_shortlist(ev, case.model, case.stats, run, 2)
    answer = wrong_person(cfg, ev, case.model, case.stats, run, pairs, scores)
    assert (answer["verified_pairs"], answer["unique_targets"], answer["eligible"]) == (
        4,
        3,
        1,
    )
    assert answer["exclusions"] == {
        "not_exactly_one_crop": 1,
        "target_outside_shortlist": 1,
    }
    assert set(answer["records"][0]) >= {
        "W-crop_margin",
        "W-context_margin",
        "W-both_margin",
    }


def test_original_target_replay_rejects_changed_score_or_text(tmp_path):
    from rcr.whoweave.diagnostics import verify_target_scores

    stored = dict(pair_id="p", pair_text_sha256="text", original_score=2.0)
    (tmp_path / "metrics.json").write_text(
        json.dumps({"condition_swaps": {"records": [stored]}})
    )
    assert verify_target_scores(tmp_path, [stored])["max_abs"] == 0
    for change in ({"original_score": 2.001}, {"pair_text_sha256": "changed"}):
        with pytest.raises(ValueError):
            verify_target_scores(tmp_path, [{**stored, **change}])


def test_text_swap_ap_is_per_negative_with_repeated_query(monkeypatch):
    from rcr.whoweave.diagnostics import exchange

    cfg, case = setup_arm(None)
    ev, run = case.ev, case.run_data
    cfg["rerank"]["evaluate"]["batch_size"] = 2
    run.update(
        split="val",
        candidate_image_indices=torch.tensor([[0, 1], [0, 1]]),
        gallery_image_indices=torch.arange(3),
        reference_image_indices=torch.tensor([2, 2]),
        tail_image_indices=torch.empty(2, 0, dtype=torch.long),
        num_full_positives=torch.ones(2),
    )
    for label in ("full_positive_mask", "id_positive_mask"):
        run[label] = torch.tensor([[True, False], [True, False]])
        run["tail_" + label] = torch.empty(2, 0, dtype=torch.bool)
    records = [{"sample_id": "q0", "pair_id": i} for i in range(2)]
    pairs = [
        {**record, "negative_change": edit}
        for record, edit in zip(records, ("miss", "hit"), strict=True)
    ]
    monkeypatch.setattr(exchange, "pair_records", lambda *_: (records, []))
    monkeypatch.setattr(exchange, "verified_pairs", lambda *_: pairs)
    monkeypatch.setattr(exchange, "wrong_person", lambda *_: {})

    def replace(cfg, ev, sub, samples):
        assert [s["sample_id"] for s in samples] == run["sample_ids"]
        return samples[0]["final_change"], sub

    monkeypatch.setattr(exchange, "replace_conditions", replace)
    monkeypatch.setattr(
        exchange,
        "score_shortlist",
        lambda edit, *_: torch.tensor([[float(edit == "hit"), 0.5], [0.0, 0.0]]),
    )
    result = verified_diagnostics(cfg, ev, None, None, run, None, np.ones(2))
    assert [r["T_ap_change"] for r in result["pairs"]] == [-0.5, 0.0]
