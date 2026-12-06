"""Regression cases for the diagnostic case flags, oracles and review intake."""

import csv

import pytest
import torch
from audit_ladder import audit_pairs, first_failure, identified_matches
from audit_review import cells, validate_submission
from grounding_trial import singular_membership
from unary import extract, joint_rename

from rcr.common.io import iter_jsonl, write_jsonl


def sample():
    return {
        "subjects": [{"subject_id": 1}, {"subject_id": 2}],
        "final_desc": (
            "Identify Subject 1 as the man in blue and Subject 2 as the woman in red"
        ),
        "final_change": (
            "then retrieve target images where Subject 1 is sitting "
            "and Subject 2 is reading"
        ),
    }


def test_no_annotation_is_distinct_from_a_detector_miss():
    membership = torch.eye(2)
    truth = membership.bool()
    reference = torch.tensor([1, 2])
    groups = list(reference[:, None])
    detected = torch.tensor([[1, 0], [1, 0], [1, 2]])
    actual = [
        torch.tensor([[True], [True], [True]]),
        torch.tensor([[False], [True], [True]]),
    ]
    assignment = torch.tensor([[0, -1], [0, -1], [0, -1]])
    parsed, _ = extract(sample())
    result = audit_pairs(
        membership,
        assignment,
        groups,
        reference,
        detected,
        truth,
        torch.zeros(3, dtype=torch.bool),
        parsed,
        torch.ones(3, dtype=torch.bool),
        target_annotation=actual,
    )
    assert result["flags"].bitwise_and(2).ne(0).tolist() == [False, True, False]
    assert result["first"].tolist() == [0, 2, 7]
    assert result["annotated_target_ids"].tolist() == [1, 2, 2]
    assert result["correct_complete"].tolist() == [False, False, False]


def test_first_failure_is_always_an_active_bit():
    bits = torch.tensor([0, 1 << 3, (1 << 0) | (1 << 3), 1 << 8, 1 << 11])
    assert first_failure(bits).tolist() == [0, 4, 1, 9, 12]


def test_oracle_matching_respects_current_ownership_and_unique_slots():
    reference = torch.tensor([4, 5, 0])
    selected = torch.tensor([True, False, True])
    target = torch.tensor([[5, 4, 99], [5, 0, 99], [4, 4, 99]])
    legacy = torch.tensor([[0, -1, 1], [0, -1, 2], [1, -1, 2]])
    assert identified_matches(reference, selected, target, legacy).tolist() == [
        [1, -1, -1],
        [-1, -1, 2],
        [-1, -1, 2],
    ]


def test_grounding_trial_is_public_only_and_respects_rename_and_crop_order():
    public = sample()
    initial = torch.tensor([[0.9, 0.8, 0.7], [0.0, 0.0, 0.0]])
    values = torch.tensor([[2.0, 1.8, 1.3], [1.1, 1.0, -0.7]])
    valid = torch.ones(3, dtype=torch.bool)
    result, change = singular_membership(public, values, valid, initial)
    assert change == "changed" and result.gt(0).nonzero().tolist() == [[0, 0], [1, 1]]
    columns = torch.tensor([2, 1, 0])
    renamed, role = joint_rename(public)
    result2, change2 = singular_membership(
        renamed, values[role][:, columns], valid[columns], initial[role][:, columns]
    )
    assert change2 == change
    torch.testing.assert_close(result2, result[role][:, columns])
    group = {
        **public,
        "final_desc": public["final_desc"].replace("the man", "the group of men"),
    }
    assert singular_membership(group, values, valid, initial)[1] == "outside_rule"
    assert (
        singular_membership(public, values - 2, valid, initial)[1]
        == "no_pair_above_background"
    )


def test_review_admits_only_requested_cells_and_preserves_unknown(tmp_path):
    task = {
        "review_id": "smoke",
        "cohort": "train",
        "sample_id": "sample",
        "selector": "selector",
        "reference": {"image_id": "reference"},
        "targets": [{"image_id": "a"}, {"image_id": "b"}],
        "positive_condition": "q1",
        "opposite_condition": "q2",
        "outcomes": [[{"value": True}, None], [{"value": False}, None]],
    }
    write_jsonl(tmp_path / "queue.jsonl", [task])
    missing = list(cells([task]))
    assert len(missing) == 2
    submitted = [
        {**missing[0], "label": "Ambiguous", "reviewer": "tester", "notes": "uncertain"}
    ]
    path = tmp_path / "submitted.csv"

    def write(rows):
        with path.open("w", newline="") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(rows)

    write(submitted)
    dest = tmp_path / "reviewed.jsonl"
    validate_submission(tmp_path, path, dest)
    (record,) = list(iter_jsonl(dest))
    assert record["label"] == "Ambiguous" and record["condition"] == "q1"
    assert record["queue_sha256"] and record["submission_sha256"]
    submitted[0]["condition"] = "unverified revision"
    write(submitted)
    with pytest.raises(ValueError, match="Stale"):
        validate_submission(tmp_path, path, tmp_path / "second.jsonl")
