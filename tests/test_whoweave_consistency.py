"""Check batch independence using synthetic inputs and model parameters."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rcr.common.config import load_config
from rcr.whoweave.ablation import (
    ABLATION_REGISTRY,
    build_reranker,
)
from rcr.whoweave.grounding.model import (
    GEOMETRY,
    ReferenceSetGrounder,
    decode_member_sets,
)
from rcr.whoweave.rerank.model import IdentityBoundReranker


def settings():
    """Use the reviewed constructor settings, including the derived scene rank."""
    return load_config("configs/whoweave.yaml")


class GroundingTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(0)
            self.model = ReferenceSetGrounder(settings()["grounding"]).eval()
            # A controlled boundary case. Both valid detections have negative
            # context. Padding must not act as a third candidate for centering.
            self.model.context_gain.fill_(1.0)
            self.model.context_gate.weight.zero_()
            self.model.context_gate.bias.zero_()
            self.model.description_projection.weight.zero_()
            self.model.count_prior.weight.zero_()
            self.model.count_prior.bias.zero_()
            self.model.count_prior.bias[1] = 2.9

    @torch.no_grad()
    def ground(self, counts, focus=0):
        batch, width = len(counts), max(counts)
        text = torch.eye(1, 768).expand(batch, 1, 768)
        tokens = torch.zeros(batch, 1, 64, 768)
        tmask = torch.zeros(batch, 1, 64, dtype=torch.bool)
        tmask[:, :, 0] = True
        det = torch.arange(width)[None] < torch.tensor(counts)[:, None]
        body = torch.zeros(batch, width, 768)
        body[..., 0] = -0.05
        body[..., 1] = (1 - 0.05**2) ** 0.5
        body[~det] = 0
        geom = torch.zeros(batch, width, GEOMETRY)
        geom[..., 2:4] = 0.25
        n = torch.tensor(counts).clamp_min(1)
        geom[..., 0] = torch.arange(width)[None] / n[:, None]
        geom[~det] = 0
        scores, prior = self.model(text, tokens, tmask, body, body, geom, det)
        first = scores[focus, 0, : counts[focus]]
        utility = first[None] - self.model.background_logit
        members = decode_member_sets(
            utility.double().numpy(), prior[focus].double().numpy()
        )
        return first, members

    def test_context_is_independent_of_batch_padding(self):
        alone, selected = self.ground([2])
        mixed, other = self.ground([2, 3])
        reverse, reverse_members = self.ground([3, 2], focus=1)
        torch.testing.assert_close(alone, torch.full_like(alone, -0.9))
        torch.testing.assert_close(alone, reverse)
        self.assertEqual(selected, reverse_members)
        self.assertEqual(selected, [[0, 1]])
        self.assertEqual(selected, other, f"{alone.tolist()} vs {mixed.tolist()}")
        torch.testing.assert_close(alone, mixed, rtol=1e-5, atol=1e-6)

    def test_no_reference_detections(self):
        scores, members = self.ground([0])
        self.assertEqual(scores.numel(), 0)
        self.assertEqual(members, [[]])
        for counts, focus in (([0, 3], 0), ([3, 0], 1)):
            other, selected = self.ground(counts, focus=focus)
            self.assertEqual(selected, members)
            torch.testing.assert_close(scores, other)

    def test_single_detection_has_no_neighbor(self):
        alone, selected = self.ground([1])
        mixed, other = self.ground([1, 3])
        self.assertEqual(selected, other)
        self.assertEqual(selected, [[0]])
        torch.testing.assert_close(alone, mixed, rtol=1e-5, atol=1e-6)
        reversed_order, reversed_members = self.ground([3, 1], focus=1)
        torch.testing.assert_close(alone, reversed_order)
        self.assertEqual(selected, reversed_members)


def unit_vectors(*shape):
    return F.normalize(torch.randn(*shape), dim=-1)


class RerankingTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(7)
            cfg = settings()["rerank"]["model"]
            self.model = IdentityBoundReranker(cfg).eval()
            # A fresh zero output layer would make score comparisons uninformative.
            self.model.fusion.output_layer.weight.normal_(0, 0.15)
            rank = cfg["apsi"]["basis_rank"]
            patches = cfg["apsi"]["grid_size"] ** 2
            self.ev = SimpleNamespace(
                device="cpu",
                body=unit_vectors(10, 768),
                head=unit_vectors(10, 768),
                head_valid=torch.ones(10, dtype=torch.bool),
                condition_sentences=unit_vectors(2, 768),
                scene_logit_scale=20.0,
                scene_tokens=SimpleNamespace(
                    token_count=patches,
                    basis=torch.eye(768, rank),
                    coordinates=unit_vectors(2, patches, rank),
                    image_to_row=torch.arange(2),
                    position_buckets=torch.randint(0, 33, (10, patches)),
                ),
            )
            self.stats = {
                "image_features": (torch.zeros(2), torch.ones(2)),
                "pair_features": (torch.zeros(3), torch.ones(3)),
            }
            self.run_data = dict(
                query_detection_offsets=torch.tensor([0, 4, 8]),
                candidate_detection_rows=torch.tensor([2, 3, 4, 5] * 2),
                candidate_segments=torch.arange(4).repeat_interleave(2),
                reference_detection_rows=torch.tensor([[0, 1], [0, 1]]),
                reference_subject_indices=torch.tensor([[0, 1], [0, 1]]),
                condition_sentence_rows=torch.tensor([0, 1]),
                identity_vectors=(unit_vectors(10, 256), unit_vectors(10, 256)),
                candidate_image_indices=torch.tensor([[0, 1], [0, 1]]),
                image_features=torch.randn(2, 2, 2),
                has_two_subjects=torch.tensor([True, True]),
            )

            from rcr.whoweave.reader.views import ViewTable

            self.run_data["sample_ids"] = ["q0", "q1"]
            self.ev.condition_views = ViewTable(
                None,
                [{"sample_id": s} for s in self.run_data["sample_ids"]],
                self.ev.condition_sentences[:, None].expand(-1, 2, -1).clone(),
            )

    @torch.no_grad()
    def scores(self, indices):
        out = self.model(self.ev, self.run_data, torch.tensor(indices), self.stats)
        self.assertTrue(torch.isfinite(out).all().item())
        return out

    def compare_batches(self):
        together = self.scores([0, 1])[0]
        alone = self.scores([0])[0]
        reversed_order = self.scores([1, 0])[1]
        for other in (alone, reversed_order):
            torch.testing.assert_close(together, other, rtol=1e-5, atol=1e-6)

    def test_valid_reranker_batch(self):
        self.compare_batches()

    def test_no_selected_reference_members(self):
        self.run_data["reference_detection_rows"][0].fill_(-1)
        self.run_data["reference_subject_indices"][0].fill_(-1)
        self.run_data["has_two_subjects"][0] = False
        self.compare_batches()

    def test_empty_person_branch_still_trains_image_fusion(self):
        self.run_data["reference_detection_rows"].fill_(-1)
        self.run_data["reference_subject_indices"].fill_(-1)
        self.run_data["has_two_subjects"].fill_(False)
        self.model.train()
        scores = self.model(self.ev, self.run_data, torch.tensor([0, 1]), self.stats)
        scores.sum().backward()
        grad = self.model.fusion.output_layer.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all().item())
        self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_no_condition_sentence(self):
        # The reviewed evidence loader represents a missing lookup by -1.
        self.run_data["condition_sentence_rows"][0] = -1
        self.compare_batches()

    def test_no_candidate_detections(self):
        # Query zero retrieves images with no detections. Query one is unchanged.
        self.run_data["query_detection_offsets"] = torch.tensor([0, 0, 4])
        self.run_data["candidate_detection_rows"] = torch.tensor([2, 3, 4, 5])
        self.run_data["candidate_segments"] = torch.tensor([2, 2, 3, 3])
        self.run_data["candidate_image_indices"][0] = torch.tensor([2, 3])
        self.ev.scene_tokens.image_to_row = torch.arange(4)
        coords = self.ev.scene_tokens.coordinates
        self.ev.scene_tokens.coordinates = torch.cat((coords, torch.zeros_like(coords)))
        self.compare_batches()

    def test_relabeling_subjects_preserves_shared_sentence_score(self):
        before = self.scores([0, 1])
        slots = self.run_data["reference_subject_indices"]
        self.run_data["reference_subject_indices"] = 1 - slots
        after = self.scores([0, 1])
        torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()


@pytest.fixture
def reranker_case(request, monkeypatch):
    case = RerankingTest()
    case.setUp()
    run, ev = case.run_data, case.ev
    run["within_candidate_position"] = torch.tensor([0, 1] * 4)
    run["flat_detection_counts"] = torch.full((4,), 2)
    ev.image_vectors = unit_vectors(2, 768)
    ev.scene_tokens.affinity = torch.zeros(10, ev.scene_tokens.token_count)
    return case


@pytest.mark.parametrize("ablation", [None, *ABLATION_REGISTRY])
@pytest.mark.parametrize(
    "empty", ["members", "views", "detections", "view-table", "reference-width", None]
)
def test_all_readers_empty_mixed_reverse_and_backward(reranker_case, ablation, empty):
    case = reranker_case
    cfg = settings()
    cfg["ablation"] = ablation
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        model = build_reranker(cfg)
        with torch.no_grad():
            model.fusion.output_layer.weight.normal_(0, 0.15)
    case.model = model
    width = (
        3
        if isinstance(model.person_encoder, torch.nn.ModuleDict)
        else model.person_encoder[0].in_features
    )
    case.stats["pair_features"] = (torch.zeros(width), torch.ones(width))
    run, ev = case.run_data, case.ev
    case.scores([0, 1])  # Populate diagnostics before an empty call.
    if empty == "members":
        run["reference_detection_rows"][0].fill_(-1)
    elif empty == "views":
        run["condition_sentence_rows"][0] = -1
    elif empty == "detections":
        run["query_detection_offsets"] = torch.tensor([0, 0, 4])
        run["candidate_detection_rows"] = torch.tensor([2, 3, 4, 5])
        run["candidate_segments"] = torch.tensor([2, 2, 3, 3])
        run["within_candidate_position"] = torch.tensor([0, 1, 0, 1])
        run["flat_detection_counts"] = torch.tensor([0, 0, 2, 2])
    elif empty == "view-table":
        ev.condition_sentences = torch.empty(0, 768)
        run["condition_sentence_rows"].fill_(-1)
    elif empty == "reference-width":
        run["reference_detection_rows"] = torch.empty(2, 0, dtype=torch.long)
        run["reference_subject_indices"] = torch.empty(2, 0, dtype=torch.long)
    case.compare_batches()
    assert case.scores([0]).abs().sum() > 0
    if empty:
        x, _, member, _ = model.features(ev, run, torch.tensor([0]))
        assert x.shape == (0, member.shape[1], width)
        assert x.dtype == next(model.person_encoder.parameters()).dtype
        assert x.device == next(model.person_encoder.parameters()).device
        assert model.scene_interaction.mean_crop_share is None
    captured = []
    hook = model.person_pooling.register_forward_hook(
        lambda module, args, output: captured.append(output.detach())
    )
    model.train()
    result = model(ev, run, torch.tensor([0, 1]), case.stats)
    result.sum().backward()
    hook.remove()
    if empty:
        assert torch.count_nonzero(captured[0][0]) == 0
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert model.fusion.output_layer.weight.grad.abs().sum() > 0
    # Base remains query-local even when person evidence is absent.
    torch.testing.assert_close(result.detach(), case.scores([0, 1]))


def test_missing_view_never_reads_another_query(reranker_case):
    case = reranker_case
    case.run_data["condition_sentence_rows"][0] = -1
    before = case.scores([0, 1])
    case.ev.condition_sentences[0].fill_(float("nan"))
    after = case.scores([0, 1])
    torch.testing.assert_close(before, after)


@pytest.mark.parametrize(
    "field,value",
    [
        ("condition_sentence_rows", -2),
        ("condition_sentence_rows", 2),
        ("reference_detection_rows", -2),
        ("reference_detection_rows", 10),
        ("reference_subject_indices", -1),
        ("reference_subject_indices", 2),
        ("candidate_detection_rows", -1),
        ("candidate_detection_rows", 10),
    ],
)
def test_corrupt_indices_raise_before_empty_fallback(reranker_case, field, value):
    case = reranker_case
    case.run_data[field].fill_(value)
    with pytest.raises(ValueError, match="corrupt"):
        case.scores([0])


@pytest.mark.parametrize("counts", [[0], [1], [0, 1, 3], [2, 3]])
def test_grounding_empty_and_padded_backward_is_finite(counts):
    case = GroundingTest()
    case.setUp()
    batch, width = len(counts), max(counts)
    text = torch.randn(batch, 1, 768)
    tokens = torch.randn(batch, 1, 2, 768)
    body = torch.randn(batch, width, 768)
    geom = torch.zeros(batch, width, GEOMETRY)
    det = torch.arange(width)[None] < torch.tensor(counts)[:, None]
    scores, prior = case.model(
        text, tokens, torch.ones(batch, 1, 2, dtype=torch.bool), body, body, geom, det
    )
    assert torch.isfinite(scores).all() and torch.isfinite(prior).all()
    (scores.sum() + prior.sum()).backward()
    grads = [p.grad for p in case.model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_empty_query_batch(reranker_case):
    case = reranker_case
    result = case.model(
        case.ev, case.run_data, torch.empty(0, dtype=torch.long), case.stats
    )
    assert result.shape == (0, 2)
    result.sum().backward()


@pytest.mark.parametrize("bad", ["missing", "shape", "non-finite"])
def test_corrupt_view_cache_is_not_missing_signal(tmp_path, bad):

    from rcr.common.config import load_config
    from rcr.whoweave import sentence_schema
    from rcr.whoweave.evidence.condition_sentences import load_sentences

    cfg = load_config("configs/whoweave.yaml")
    path = tmp_path / "sentences.pt"
    cfg["evidence"]["condition_sentences_path"] = str(path)
    if bad != "missing":
        v = torch.zeros(
            (1, 3, 768) if bad == "shape" else (1, 768), dtype=torch.float16
        )
        if bad == "non-finite":
            v[0, 0] = float("nan")
        torch.save(
            dict(
                format="whoweave-frozen-evidence-4",
                vectors=v,
                sentence_schema=sentence_schema(cfg),
            ),
            path,
        )
    with pytest.raises(
        (FileNotFoundError, ValueError), match="sentences.pt|shared sentence"
    ):
        load_sentences(cfg)


@pytest.mark.parametrize("ablation", [None, "separate-scene-channel"])
def test_empty_features_preserve_model_dtype(reranker_case, ablation):
    case = reranker_case
    cfg = settings()
    cfg["ablation"] = ablation
    case.model = build_reranker(cfg).double()
    case.run_data["reference_detection_rows"].fill_(-1)
    width = case.model.person_encoder[0].in_features
    case.stats["pair_features"] = (torch.zeros(width), torch.ones(width))
    result = case.scores([0, 1])
    assert result.dtype == torch.float64


def test_image_sentence_single_candidate_is_finite(reranker_case):
    case = reranker_case
    cfg = settings()
    cfg["ablation"] = "image-sentence-context"
    case.model = build_reranker(cfg)
    with torch.no_grad():
        case.model.fusion.output_layer.weight.fill_(0.1)
    run = case.run_data
    for key in (
        "candidate_image_indices",
        "image_features",
    ):
        run[key] = run[key][:, :1]
    run.update(
        query_detection_offsets=torch.tensor([0, 2, 4]),
        candidate_detection_rows=torch.tensor([2, 3, 4, 5]),
        candidate_segments=torch.tensor([0, 0, 1, 1]),
        within_candidate_position=torch.tensor([0, 1, 0, 1]),
        flat_detection_counts=torch.tensor([2, 2]),
    )
    result = case.model(case.ev, run, torch.tensor([0, 1]), case.stats)
    assert torch.isfinite(result).all() and result.abs().sum() > 0
    result.sum().backward()
    assert all(
        torch.isfinite(p.grad).all()
        for p in case.model.parameters()
        if p.grad is not None
    )


def test_corrupt_fractional_view_index_raises(reranker_case):
    case = reranker_case
    case.run_data["condition_sentence_rows"] = torch.tensor([0.5, 1.0])
    with pytest.raises(ValueError, match="corrupt condition sentence index"):
        case.scores([0])


@torch.no_grad()
def test_shared_sentence_detection_rows_and_corrected_scene_values(reranker_case):
    """Independently compute the packed pair tensor with a nontrivial reader/gate."""
    case = reranker_case
    ev, run, model = case.ev, case.run_data, case.model
    pair, gate, scene = model.pair_reader, model.scene_interaction, ev.scene_tokens
    pair.crop_projections.normal_(0, 0.02)
    gate.position_bucket_factors.normal_(0, 0.1)
    gate.crop_gate_weight.normal_(0, 0.1)
    gate.partition_gate_weight.fill_(-0.4)
    ev.head_valid[3] = False
    ev.head[3] = ev.body[3]
    scene.image_to_row[1] = -1
    run["candidate_detection_rows"][:4] = torch.tensor([3, 2, 5, 4])
    x, local, member, _ = model.features(ev, run, torch.tensor([0]))
    assert member.all() and local.tolist() == [0, 0, 1, 1]
    v = ev.condition_sentences[0]
    vt = v @ scene.basis
    beta = (
        gate.position_bias
        + (v @ gate.position_text_projection) @ gate.position_bucket_factors.T
    )
    gamma = F.softplus(v @ gate.text_scale_weight + gate.text_scale_bias)
    body, head = [
        v + projection @ (pair.text_projection.T @ v)
        for projection in pair.crop_projections
    ]
    ib, ih = run["identity_vectors"]
    for i, row in enumerate([3, 2, 5, 4]):
        identity = ib[:2] @ ib[row]
        if row != 3:
            identity = (identity + ih[:2] @ ih[row]) / 2
        mixed = ev.body[row] @ body
        if i < 2:
            patches = scene.coordinates[0]
            logits = (
                ev.scene_logit_scale * gamma * (patches @ vt)
                + beta[scene.position_buckets[row].long()]
            )
            context = logits.softmax(0) @ (patches @ (scene.basis.T @ body))
            evidence = logits.logsumexp(0) - torch.tensor(float(len(logits))).log()
            share = torch.sigmoid(
                gate.crop_gate_bias
                + gate.crop_gate_weight @ v
                - gate.partition_gate_weight * evidence
            )
            mixed = share * mixed + (1 - share) * context
        expected = torch.stack(
            (identity, mixed.expand(2), (ev.head[row] @ head).expand(2)), -1
        )
        torch.testing.assert_close(x[i], expected, rtol=1e-5, atol=1e-6)


def test_sentence_slot_layout_and_initialization_draws():
    from rcr.whoweave.reader.views import ViewTable
    from rcr.whoweave.rerank.model import AdaptivePersonSceneInteraction

    table = torch.randn(3, 768)
    rows = torch.tensor([2, 0])
    views = ViewTable(
        None,
        [{"sample_id": str(i)} for i in range(3)],
        table[:, None].expand(-1, 2, -1),
    )
    packed = views.batch(
        {"sample_ids": ["0", "1", "2"], "condition_sentence_rows": torch.arange(3)},
        rows,
    )
    reference = table[rows, None].repeat(1, 3, 1)[:, :2]
    torch.testing.assert_close(packed, reference, check_stride=True, rtol=0, atol=0)
    cfg = settings()["rerank"]["model"]["apsi"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        state = torch.get_rng_state()
        module = AdaptivePersonSceneInteraction(cfg)
        after = torch.get_rng_state()
        torch.set_rng_state(state)
        torch.randn(cfg["basis_rank"], cfg["appearance_rank"])
        expected = torch.randn(768, 8) / 8**0.5
        assert torch.equal(module.position_text_projection, expected)
        assert torch.equal(torch.get_rng_state(), after)
