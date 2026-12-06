from pathlib import Path

import pytest

from labelstudio.context_pairs.app import ReviewState
from rcr.common.io import load_jsonl, write_jsonl
from rcr.dataset.context_pairs import digest, write_catalog
from rcr.dataset.text import CHANGE_PREFIX

ORIGINAL = CHANGE_PREFIX + "Subject 1 is to the left of Subject 2"
PROPOSAL = CHANGE_PREFIX + "Subject 1 is to the right of Subject 2"
EDIT = "Subject 2 is standing to the left of Subject 1"


@pytest.fixture
def queue(tmp_path):
    pairs = [
        {
            "pair_id": pair_id,
            "sample_id": f"{split}-sample",
            "split": split,
            "case_type": "RELATIONAL",
            "reference": {"image_id": "reference"},
            "target": {"image_id": "target", "path": "target.jpg", "boxes": {}},
            "final_change": ORIGINAL,
        }
        for pair_id, split in zip(
            ("edit", "legacy", "skip", "error"),
            ("train", "val", "test", "test"),
            strict=True,
        )
    ]
    candidates = []
    for pair in pairs:
        pair_id = pair["pair_id"]
        if pair_id in ("skip", "error"):
            row = {"pair_id": pair_id, "status": pair_id, "reason": "example"}
        else:
            row = {
                "pair_id": pair_id,
                "status": "candidate",
                "negative_change": PROPOSAL,
                "source": {"model": "gemini"},
            }
        candidates.append({**row, "candidate_sha256": digest(row)})
    write_jsonl(tmp_path / "candidates.jsonl", candidates)
    write_jsonl(
        tmp_path / "reviewed.jsonl",
        [
            {
                "pair_id": "legacy",
                "candidate_sha256": candidates[1]["candidate_sha256"],
                "decision": "accept",
            }
        ],
    )
    return pairs, candidates, tmp_path


def test_review_correction_persists_and_publishes(queue):
    pairs, candidates, work = queue
    state = ReviewState(pairs, work, work)
    assert [(item["pair_id"], item["decision"]) for item in state.tasks()] == [
        ("edit", None),
        ("legacy", "accept"),
    ]
    task = state.task("edit")
    assert task["final_change"] == ORIGINAL
    assert task["negative_change"] == PROPOSAL
    assert state.image_path("edit") == work / "target.jpg"

    submission = {
        "pair_id": "edit",
        "candidate_sha256": task["candidate_sha256"],
        "decision": "accept",
        "negative_change": EDIT,
    }
    edited = state.save(submission)
    assert edited["negative_change"] == CHANGE_PREFIX + EDIT
    assert ReviewState(pairs, work, work).task("edit")["review"] == edited
    assert load_jsonl(work / "candidates.jsonl") == candidates

    catalog = write_catalog(work / "context_pairs.jsonl", pairs, work_dir=work)
    assert [row["status"] for row in catalog] == [
        "verified",
        "verified",
        "skip",
        "error",
    ]
    assert catalog[0]["negative_change"] == CHANGE_PREFIX + EDIT
    assert catalog[1]["negative_change"] == PROPOSAL

    state.save({**submission, "decision": "reject", "negative_change": ""})
    row = write_catalog(work / "context_pairs.jsonl", pairs, work_dir=work)[0]
    assert row["status"] == "rejected"
    assert "negative_change" not in row


def test_review_preserves_decisions_and_requires_current_valid_candidate(queue):
    pairs, candidates, work = queue
    state = ReviewState(pairs, work, work)
    payload = {
        "pair_id": "edit",
        "candidate_sha256": candidates[0]["candidate_sha256"],
        "decision": "accept",
        "negative_change": EDIT,
    }
    with pytest.raises(ValueError, match="candidate has changed"):
        state.save({**payload, "candidate_sha256": "stale"})
    with pytest.raises(ValueError, match="condition is unchanged"):
        state.save({**payload, "negative_change": ORIGINAL})
    assert len(load_jsonl(work / "reviewed.jsonl")) == 1
    assert state.task("edit")["review"] is None
    state.save(payload)

    regenerated = {**candidates[0], "source": {"model": "new run"}}
    del regenerated["candidate_sha256"]
    regenerated["candidate_sha256"] = digest(regenerated)
    write_jsonl(work / "candidates.jsonl", [regenerated, *candidates[1:]])
    assert ReviewState(pairs, work, work).task("edit")["review"] is None
    assert (
        write_catalog(work / "context_pairs.jsonl", pairs, work_dir=work)[0]["status"]
        == "pending_review"
    )

    pairs[0]["target"]["path"] = Path("../target.jpg")
    with pytest.raises(ValueError, match="unsafe target image path"):
        ReviewState(pairs, work, work).image_path("edit")


def test_review_serves_targets_through_symlinked_split_folders(queue, tmp_path_factory):
    pairs, _, work = queue
    shared = tmp_path_factory.mktemp("pipa") / "train"
    shared.mkdir()
    (shared / "target.jpg").write_bytes(b"jpeg")
    image_root = work / "images"
    image_root.mkdir()
    (image_root / "train").symlink_to(shared, target_is_directory=True)
    pairs[0]["target"]["path"] = "train/target.jpg"

    path = ReviewState(pairs, work, image_root).image_path("edit")
    assert path == image_root / "train" / "target.jpg"
    assert path.read_bytes() == b"jpeg"
