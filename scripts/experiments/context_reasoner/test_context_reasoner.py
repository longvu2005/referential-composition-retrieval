import torch

from rcr.proposed.nn.reasoning import pair_visual
from scripts.experiments.context_reasoner.clauses import atoms
from scripts.experiments.context_reasoner.diagnose import album_components, paired_ci
from scripts.experiments.context_reasoner.fit import split_albums
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_reasoner.scorer import (
    Evidence,
    ordered_reads,
    raw_scores,
)
from scripts.experiments.context_reasoner.spatial_2x2 import group_correct


def sample(change, ids=(1, 2)):
    return {
        "subjects": [{"subject_id": value} for value in ids],
        "final_change": f"then retrieve target images where {change}",
    }


def test_direction_tracks_assignment_and_not_subject_names():
    original = sample("Subject 1 is giving a ball to Subject 2")
    renamed = sample("Subject 83 is giving a ball to Subject 12", (83, 12))
    inverted = sample("Subject 2 is giving a ball to Subject 1")
    passive = sample("Subject 2 is receiving a ball from Subject 1")
    assert relations(original) == relations(renamed) == relations(passive)
    assert (relations(inverted)[0].actor, relations(inverted)[0].other) == (1, 0)
    assert not relations(sample("Subject 1 is not giving a ball to Subject 2"))
    assert not relations(sample("Subject 1 is holding the hand of Subject 2"))[
        0
    ].directed

    eye = torch.eye(768)[:2]
    visual = pair_visual(
        eye[None],
        eye[None],
        torch.zeros(1, 768),
        torch.zeros(1, 2, 9),
        torch.zeros(1, 2, 2),
    )
    evidence = Evidence(
        visual,
        eye[None, :, None].expand(1, 2, 4, 768),
        torch.zeros(1, 768),
        torch.zeros(1, dtype=torch.bool),
    )
    edge = relations(original)[0]
    bank = {edge.actor_prompt: eye[0], edge.other_prompt: eye[1]}
    zero = torch.zeros(768)

    def text(prompts):
        return torch.stack([bank.get(p, zero) for p in prompts])

    bound = raw_scores(ordered_reads(original, evidence, text), "native_roles")
    assert bound[0, 0] > bound[0, 1]
    torch.testing.assert_close(
        bound, raw_scores(ordered_reads(renamed, evidence, text), "native_roles")
    )
    torch.testing.assert_close(
        bound.flip(1),
        raw_scores(ordered_reads(inverted, evidence, text), "native_roles"),
    )
    # Reindexing the detection table together with assignment keeps person evidence.
    positions = torch.tensor([1, 0])
    detector = eye[positions]
    torch.testing.assert_close(detector[positions], evidence.visual.body[0])


def test_album_clusters_follow_positive_images_and_use_paired_query_weights():
    rows = [
        {
            "query_image_id": "A_2",
            "target_image_id": "B_1",
            "positive_image_ids": ["B_1"],
        },
        {
            "query_image_id": "B_2",
            "target_image_id": "C_1",
            "positive_image_ids": ["C_1"],
        },
        {
            "query_image_id": "D_1",
            "target_image_id": "D_2",
            "positive_image_ids": ["D_2"],
        },
    ]
    clusters = album_components(rows)
    assert clusters.tolist() == ["A", "A", "D"]
    ci = paired_ci([0.1, 0.3, 0.2], clusters, draws=128)
    assert ci["album_components"] == 2
    torch.testing.assert_close(torch.tensor(ci["ci95"]), torch.tensor([0.2, 0.2]))


def test_train_calibration_keeps_large_album_component_together():
    rows = [{"album_component": "large"}] * 75
    rows += [{"album_component": f"small-{i}"} for i in range(25)]
    fit, calibration = split_albums(rows)
    assert len(fit) == 80 and len(calibration) == 20
    assert {row["album_component"] for row in fit}.isdisjoint(
        row["album_component"] for row in calibration
    )


def test_spatial_clause_tail_keeps_actor_and_ties_fail_group():
    changed = sample(
        "Subject 1 is standing to the left of Subject 2 while holding a cup"
    )
    assert atoms(changed) == (("a person holding a cup",), ())
    assert group_correct(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
    assert not group_correct(torch.zeros(2, 2))
