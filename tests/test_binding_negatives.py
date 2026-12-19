import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from labelstudio.binding_negatives.app import (
    BindingNegativeHandler,
    BindingNegativeState,
    binding_negative_candidates,
    normalize_binding_negative_sets,
    publish,
    validate_binding_negative_set,
)


def _task(sample_id, seed, others, case_type="DUAL", split="val"):
    return {
        "sample_id": sample_id,
        "case_type": case_type,
        "query_image_id": "q",
        "query_image_url": f"/images/{split}/q.jpg",
        "seed_target_image_id": seed,
        "subjects": [
            {"subject_id": 1, "identity_ids": ["1"]},
            {"subject_id": 2, "identity_ids": ["2"]},
        ],
        "final_desc": "Identify Subject 1 as A and Subject 2 as B",
        "final_change": "then retrieve target images where Subject 1 sits",
        "candidates": [
            {
                "image_id": image_id,
                "image_url": f"/images/{split}/{image_id}.jpg",
                "is_seed": image_id == seed,
                "subject_boxes": [
                    {
                        "subject_id": 1,
                        "identity_id": "1",
                        "x": 1,
                        "y": 2,
                        "width": 3,
                        "height": 4,
                    }
                ],
            }
            for image_id in [seed, *others]
        ],
        "positive_image_ids": [seed],
    }


# CLIP order is the catalog order and deliberately not lexicographic.
SOURCE = _task("s1", "seed", ["c", "a", "p", "b"])
POSITIVE = {"sample_id": "s1", "positive_image_ids": ["seed", "p"]}


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_candidates_drop_positives_and_keep_catalog_order():
    ids = [c["image_id"] for c in binding_negative_candidates(SOURCE, POSITIVE)]
    assert ids == ["c", "a", "b"]


def test_validation_canonicalizes_order_and_accepts_empty_review():
    row = validate_binding_negative_set(
        SOURCE, POSITIVE, {"sample_id": "s1", "binding_negative_image_ids": ["b", "c"]}
    )
    assert row == {"sample_id": "s1", "binding_negative_image_ids": ["c", "b"]}
    empty = {"sample_id": "s1", "binding_negative_image_ids": []}
    assert validate_binding_negative_set(SOURCE, POSITIVE, empty) == empty


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        (["p"], "is a Full Positive"),
        (["seed"], "is a Full Positive"),
        (["q"], "outside the candidate catalog"),
        (["a", "a"], "duplicate"),
        (["a", ""], "string list"),
        ("a", "string list"),
    ],
)
def test_validation_rejects_invalid_selections(ids, message):
    with pytest.raises(ValueError, match=message):
        validate_binding_negative_set(
            SOURCE, POSITIVE, {"sample_id": "s1", "binding_negative_image_ids": ids}
        )


def test_validation_rejects_invalid_positive_set():
    with pytest.raises(ValueError, match="seed target must remain selected"):
        binding_negative_candidates(
            SOURCE, {"sample_id": "s1", "positive_image_ids": ["p"]}
        )


def test_normalize_orders_rows_and_rejects_unknown_samples():
    other = _task("s0", "seed0", ["x"])
    positives = [POSITIVE, {"sample_id": "s0", "positive_image_ids": ["seed0"]}]
    rows = normalize_binding_negative_sets(
        [other, SOURCE],
        positives,
        [
            {"sample_id": "s1", "binding_negative_image_ids": ["a"]},
            {"sample_id": "s0", "binding_negative_image_ids": []},
        ],
    )
    assert [row["sample_id"] for row in rows] == ["s0", "s1"]
    with pytest.raises(ValueError, match="without catalog/positive set"):
        normalize_binding_negative_sets(
            [SOURCE],
            [POSITIVE],
            [{"sample_id": "s9", "binding_negative_image_ids": []}],
        )


@pytest.fixture
def files(tmp_path):
    catalog = [
        SOURCE,
        _task("all-positive", "seed2", ["z"]),
        _task("unreviewed", "seed3", ["y"]),
        _task("s4", "seed4", ["w"], case_type="INDIVIDUAL", split="test"),
        _task("t-train", "seed5", ["v"], split="train"),
    ]
    positives = [
        POSITIVE,
        {"sample_id": "all-positive", "positive_image_ids": ["seed2", "z"]},
        {"sample_id": "s4", "positive_image_ids": ["seed4"]},
        {"sample_id": "t-train", "positive_image_ids": ["seed5"]},
    ]
    paths = {
        "input": tmp_path / "positive_set_input.jsonl",
        "positives": tmp_path / "positive_sets.jsonl",
        "output": tmp_path / "binding_negatives" / "binding_negatives.jsonl",
    }
    _write(paths["input"], catalog)
    _write(paths["positives"], positives)
    return paths


def _state(files):
    return BindingNegativeState(files["input"], files["positives"], files["output"])


def test_state_builds_queue_from_reviewed_tasks_with_candidates(files):
    state = _state(files)
    assert [row["sample_id"] for row in state.rows] == ["s1", "s4"]
    assert (
        state.skipped_other_split,
        state.skipped_unreviewed,
        state.skipped_without_candidates,
    ) == (1, 1, 1)
    assert [(t["sample_id"], t["split"]) for t in state.tasks()["tasks"]] == [
        ("s1", "val"),
        ("s4", "test"),
    ]
    task = state.task(sample_id="s1")
    assert task["is_completed"] is False
    payload = task["task"]
    assert payload["split"] == "val"
    assert payload["seed"]["image_id"] == "seed"
    assert payload["seed"]["image_url"] == "/api/image?path=val/seed.jpg"
    assert payload["seed"]["boxes"][0]["subject_id"] == 1
    assert [c["image_id"] for c in payload["candidates"]] == ["c", "a", "b"]
    assert payload["candidates"][0]["image_url"] == "/api/image?path=val/c.jpg"
    assert payload["binding_negative_image_ids"] == []
    assert payload["positive_count"] == 2


def test_state_saves_in_catalog_order_and_reloads(files):
    state = _state(files)
    state.save({"sample_id": "s4", "binding_negative_image_ids": []})
    state.save({"sample_id": "s1", "binding_negative_image_ids": ["b", "c"]})
    lines = [json.loads(line) for line in files["output"].read_text().splitlines()]
    assert lines == [
        {"sample_id": "s1", "binding_negative_image_ids": ["c", "b"]},
        {"sample_id": "s4", "binding_negative_image_ids": []},
    ]
    reloaded = _state(files)
    assert reloaded.tasks()["completed"] == 2
    assert reloaded.task(sample_id="s1")["task"]["binding_negative_image_ids"] == [
        "c",
        "b",
    ]


def test_state_rejects_labels_made_stale_by_positive_edits(files):
    _state(files).save({"sample_id": "s1", "binding_negative_image_ids": ["a"]})
    _write(
        files["positives"],
        [
            {"sample_id": "s1", "positive_image_ids": ["seed", "a"]},
            {"sample_id": "s4", "positive_image_ids": ["seed4"]},
        ],
    )
    with pytest.raises(ValueError, match="binding negative a is a Full Positive"):
        _state(files)


@pytest.mark.parametrize("sample_id", ["all-positive", "t-train"])
def test_state_rejects_saved_task_outside_queue(files, sample_id):
    files["output"].parent.mkdir()
    _write(
        files["output"],
        [{"sample_id": sample_id, "binding_negative_image_ids": []}],
    )
    with pytest.raises(ValueError, match=sample_id):
        _state(files)


def test_state_rejects_train_save(files):
    with pytest.raises(ValueError, match="unknown sample_id"):
        _state(files).save({"sample_id": "t-train", "binding_negative_image_ids": []})


def test_http_roundtrip(files, tmp_path):
    image = tmp_path / "images" / "val" / "c.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"jpeg")
    handler = type(
        "Handler",
        (BindingNegativeHandler,),
        {"state": _state(files), "image_root": tmp_path / "images"},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/") as response:
            assert b"Binding-negative" in response.read()
        with urllib.request.urlopen(f"{base}/api/tasks") as response:
            assert json.load(response)["total"] == 2
        with urllib.request.urlopen(f"{base}/api/image?path=val/c.jpg") as response:
            assert response.read() == b"jpeg"
        request = urllib.request.Request(
            f"{base}/api/binding-negative",
            data=json.dumps(
                {"sample_id": "s1", "binding_negative_image_ids": ["a"]}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            data = json.load(response)
        assert data["binding_negative"]["binding_negative_image_ids"] == ["a"]
        assert data["summary"]["completed"] == 1
        bad = urllib.request.Request(
            f"{base}/api/binding-negative",
            data=json.dumps(
                {"sample_id": "s1", "binding_negative_image_ids": ["p"]}
            ).encode(),
        )
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(bad)
        assert "Full Positive" in json.load(error.value)["error"]
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/api/image?path=../secret")
    finally:
        server.shutdown()
        server.server_close()


def _final(files, tmp_path, *, s1_positives=("seed", "p"), split_of_a="val"):
    """Final dataset matching the catalog: s1 in val, s4 in test, t-train in train."""
    final = tmp_path / "final"
    (final / "splits").mkdir(parents=True)
    catalog = [json.loads(line) for line in files["input"].read_text().splitlines()]
    by_id = {row["sample_id"]: row for row in catalog}
    positives = {"s1": list(s1_positives), "s4": ["seed4"], "t-train": ["seed5"]}
    samples = [
        {
            "sample_id": sample_id,
            "case_type": by_id[sample_id]["case_type"],
            "query_image_id": "q",
            "target_image_id": by_id[sample_id]["seed_target_image_id"],
            "positive_image_ids": positives[sample_id],
            "subjects": by_id[sample_id]["subjects"],
            "final_desc": by_id[sample_id]["final_desc"],
            "final_change": by_id[sample_id]["final_change"],
        }
        for sample_id in ("s4", "t-train", "s1")
    ]
    _write(final / "samples.jsonl", samples)
    (final / "splits" / "train.txt").write_text("t-train\n")
    (final / "splits" / "val.txt").write_text("s1\n")
    (final / "splits" / "test.txt").write_text("s4\n")
    image_ids = {"q", "seed", "a", "b", "c", "p", "seed4", "w", "seed5", "v"}
    split = {"seed4": "test", "w": "test", "seed5": "train", "v": "train"}
    split["a"] = split_of_a
    _write(
        final / "images.jsonl",
        [
            {"image_id": i, "path": f"{split.get(i, 'val')}/{i}.jpg"}
            for i in sorted(image_ids)
        ],
    )
    _write(
        final / "head_boxes.jsonl",
        [
            {"image_id": i, "identity_id": identity}
            for i in sorted(image_ids)
            for identity in ("1", "2")
        ],
    )
    return final


def _publish(files, final):
    return publish(files["input"], files["positives"], files["output"], final)


def test_publish_writes_reviewed_rows_in_split_order(files, tmp_path):
    state = _state(files)
    state.save({"sample_id": "s4", "binding_negative_image_ids": []})
    state.save({"sample_id": "s1", "binding_negative_image_ids": ["b", "c"]})
    final = _final(files, tmp_path)
    rows = _publish(files, final)
    written = [
        json.loads(line)
        for line in (final / "binding_negatives.jsonl").read_text().splitlines()
    ]
    assert (
        rows
        == written
        == [
            {
                "sample_id": "s1",
                "split": "val",
                "case_type": "DUAL",
                "query_image_id": "q",
                "target_image_id": "seed",
                "binding_negative_image_ids": ["c", "b"],
            },
            {
                "sample_id": "s4",
                "split": "test",
                "case_type": "INDIVIDUAL",
                "query_image_id": "q",
                "target_image_id": "seed4",
                "binding_negative_image_ids": [],
            },
        ]
    )


def test_publish_rejects_positives_that_differ_from_final(files, tmp_path):
    _state(files).save({"sample_id": "s1", "binding_negative_image_ids": ["a"]})
    final = _final(files, tmp_path, s1_positives=("seed",))
    with pytest.raises(ValueError, match="Full Positives differ from the final"):
        _publish(files, final)
    assert not (final / "binding_negatives.jsonl").exists()


def test_publish_rejects_image_outside_query_split(files, tmp_path):
    _state(files).save({"sample_id": "s1", "binding_negative_image_ids": ["a"]})
    final = _final(files, tmp_path, split_of_a="test")
    with pytest.raises(ValueError, match="must be a val gallery image"):
        _publish(files, final)
    assert not (final / "binding_negatives.jsonl").exists()


def test_publish_rejects_image_missing_required_identity(files, tmp_path):
    _state(files).save({"sample_id": "s1", "binding_negative_image_ids": ["a"]})
    final = _final(files, tmp_path)
    boxes = final / "head_boxes.jsonl"
    rows = [json.loads(line) for line in boxes.read_text().splitlines()]
    _write(boxes, [r for r in rows if (r["image_id"], r["identity_id"]) != ("a", "2")])
    with pytest.raises(ValueError, match="every required identity"):
        _publish(files, final)


def test_publish_rejects_train_decisions(files, tmp_path):
    files["output"].parent.mkdir()
    _write(
        files["output"],
        [{"sample_id": "t-train", "binding_negative_image_ids": ["v"]}],
    )
    final = _final(files, tmp_path)
    with pytest.raises(ValueError, match="VAL and TEST only"):
        _publish(files, final)
    assert not (final / "binding_negatives.jsonl").exists()
