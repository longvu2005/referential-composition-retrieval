"""Minimal local UI for RCR Binding-negative selection.

A Binding negative contains every required identity and the requested states,
actions or relations, but at least one condition is not satisfied by the
specified Subject. Binding negatives are annotated for VAL and TEST queries
only. Tasks come from the Full Positive catalog without its reviewed Full
Positives; the remaining candidates keep the catalog's CLIP order.
Validation lives here, outside ``src/rcr``, so the method source inventory
is unchanged.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from rcr.common.io import atomic_write_text, index_unique, load_jsonl, write_jsonl
from rcr.common.io import image_relative_path as _image_relative_path
from rcr.dataset.cases import CASE_TYPES
from rcr.dataset.positives import validate_positive_set

INPUT = Path("dataset/data/work/positives/positive_set_input.jsonl")
POSITIVES = Path("dataset/data/work/positives/positive_sets.jsonl")
OUTPUT = Path("dataset/data/work/binding_negatives/binding_negatives.jsonl")
IMAGE_ROOT = Path("dataset/data/raw/images")
FINAL_DIR = Path("dataset/data/final")
FINAL_FILE = "binding_negatives.jsonl"
SPLITS = ("val", "test")
HTML = Path(__file__).with_name("app.html")


def task_split(source: dict) -> str:
    """Return the image split of a catalog task, read from its query image path."""

    return _image_relative_path(source["query_image_url"]).parts[0]


def binding_negative_candidates(source: dict, positive: dict) -> list[dict]:
    """Return the non-positive catalog candidates in their original order."""

    positive_ids = set(validate_positive_set(source, positive)["positive_image_ids"])
    return [
        candidate
        for candidate in source["candidates"]
        if candidate["image_id"] not in positive_ids
    ]


def validate_binding_negative_set(source: dict, positive: dict, payload: dict) -> dict:
    """Validate one submission and return the canonical Binding-negative row.

    An empty list records a reviewed task without Binding negatives.
    """

    sample_id = source["sample_id"]
    if payload.get("sample_id") != sample_id:
        raise ValueError(f"{sample_id}: sample_id mismatch")

    image_ids = payload.get("binding_negative_image_ids")
    if not isinstance(image_ids, list) or any(
        not isinstance(image_id, str) or not image_id for image_id in image_ids
    ):
        raise ValueError(
            f"{sample_id}: binding_negative_image_ids must be a string list"
        )
    selected = set(image_ids)
    if len(selected) != len(image_ids):
        raise ValueError(f"{sample_id}: duplicate binding_negative_image_id")

    candidate_ids = [
        candidate["image_id"]
        for candidate in binding_negative_candidates(source, positive)
    ]
    invalid = selected - set(candidate_ids)
    if invalid:
        image_id = sorted(invalid)[0]
        reason = (
            "is a Full Positive"
            if image_id in positive["positive_image_ids"]
            else "is outside the candidate catalog"
        )
        raise ValueError(f"{sample_id}: binding negative {image_id} {reason}")

    return {
        "sample_id": sample_id,
        "binding_negative_image_ids": [
            image_id for image_id in candidate_ids if image_id in selected
        ],
    }


def normalize_binding_negative_sets(
    catalog: list[dict], positives: list[dict], decisions: list[dict]
) -> list[dict]:
    """Validate all decisions before returning them in catalog/candidate order."""

    sources = index_unique(catalog, "sample_id", "catalog")
    positive_by_id = index_unique(positives, "sample_id", "positive decisions")
    saved = index_unique(decisions, "sample_id", "binding-negative decisions")
    unknown = set(saved) - (set(sources) & set(positive_by_id))
    if unknown:
        raise ValueError(
            f"binding-negative decision without catalog/positive set: {min(unknown)}"
        )
    return [
        validate_binding_negative_set(
            source, positive_by_id[source["sample_id"]], saved[source["sample_id"]]
        )
        for source in catalog
        if source["sample_id"] in saved
    ]


def build_final_binding_negatives(
    catalog: list[dict],
    positives: list[dict],
    decisions: list[dict],
    samples: list[dict],
    splits: dict[str, list[str]],
    images: list[dict],
    head_boxes: list[dict],
) -> list[dict]:
    """Bind reviewed decisions to the final dataset; refuse stale or invalid labels.

    Only VAL and TEST queries are accepted; rows follow their split files. An
    empty list records a reviewed query without Binding negatives.
    """

    rows = normalize_binding_negative_sets(catalog, positives, decisions)
    by_decision = {row["sample_id"]: row for row in rows}
    catalog_by_id = {row["sample_id"]: row for row in catalog}
    positive_by_id = {row["sample_id"]: row for row in positives}
    samples_by_id = index_unique(samples, "sample_id", "samples")
    split_by_sample = {}
    for split, sample_ids in splits.items():
        for sample_id in sample_ids:
            if sample_id in split_by_sample:
                raise ValueError(f"{sample_id}: listed in more than one split")
            split_by_sample[sample_id] = split
    image_split = {
        row["image_id"]: Path(row["path"]).parts[0]
        for row in index_unique(images, "image_id", "images").values()
    }
    identities: dict[str, set[str]] = {}
    for box in head_boxes:
        identities.setdefault(box["image_id"], set()).add(str(box["identity_id"]))

    missing = set(by_decision) - set(samples_by_id)
    if missing:
        raise ValueError(f"{min(missing)}: decision is outside final/samples.jsonl")
    outside = {i for i in by_decision if split_by_sample.get(i) not in SPLITS}
    if outside:
        raise ValueError(
            f"{min(outside)}: Binding negatives are annotated for VAL and TEST only"
        )
    tracked = ("case_type", "subjects", "final_desc", "final_change", "query_image_id")
    output = []
    for split in SPLITS:
        for sample_id in splits[split]:
            decision = by_decision.get(sample_id)
            if decision is None:
                continue
            sample, task = samples_by_id[sample_id], catalog_by_id[sample_id]
            if (
                any(task[key] != sample[key] for key in tracked)
                or task["seed_target_image_id"] != sample["target_image_id"]
                or positive_by_id[sample_id]["positive_image_ids"]
                != sample["positive_image_ids"]
            ):
                raise ValueError(
                    f"{sample_id}: catalog or Full Positives differ from the final "
                    "sample; recheck its Binding negatives"
                )
            required = {
                str(identity)
                for subject in sample["subjects"]
                for identity in subject["identity_ids"]
            }
            for image_id in decision["binding_negative_image_ids"]:
                if (
                    image_id == sample["query_image_id"]
                    or image_split.get(image_id) != split
                    or not required <= identities.get(image_id, set())
                ):
                    raise ValueError(
                        f"{sample_id}: binding negative {image_id} must be a "
                        f"{split} gallery image with every required identity"
                    )
            output.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "case_type": sample["case_type"],
                    "query_image_id": sample["query_image_id"],
                    "target_image_id": sample["target_image_id"],
                    "binding_negative_image_ids": decision[
                        "binding_negative_image_ids"
                    ],
                }
            )
    return output


def publish(
    input_path: Path = INPUT,
    positives_path: Path = POSITIVES,
    decisions_path: Path = OUTPUT,
    final_dir: Path = FINAL_DIR,
) -> list[dict]:
    """Validate every decision, then replace final/binding_negatives.jsonl."""

    rows = build_final_binding_negatives(
        load_jsonl(input_path),
        load_jsonl(positives_path),
        load_jsonl(decisions_path),
        load_jsonl(final_dir / "samples.jsonl"),
        {
            split: (final_dir / "splits" / f"{split}.txt").read_text().split()
            for split in ("train", "val", "test")
        },
        load_jsonl(final_dir / "images.jsonl"),
        load_jsonl(final_dir / "head_boxes.jsonl"),
    )
    atomic_write_text(
        final_dir / FINAL_FILE,
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
    )
    return rows


def _image_url(url: str) -> str:
    return f"/api/image?path={_image_relative_path(url).as_posix()}"


def _image_view(candidate: dict) -> dict:
    return {
        "image_id": candidate["image_id"],
        "image_url": _image_url(candidate["image_url"]),
        "boxes": candidate.get("subject_boxes", []),
    }


def build_task_payload(row: dict, positive: dict, decision: dict | None) -> dict:
    """Build a task from non-positive candidates; nothing is selected by default.

    The seed target (first catalog candidate, a Full Positive) is shown as the
    reference that satisfies every condition.
    """

    candidates = binding_negative_candidates(row, positive)
    return {
        "sample_id": row["sample_id"],
        "case_type": row["case_type"],
        "split": task_split(row),
        "subjects": row["subjects"],
        "final_desc": row["final_desc"],
        "final_change": row["final_change"],
        "positive_count": len(positive["positive_image_ids"]),
        "seed": _image_view(row["candidates"][0]),
        "candidates": [_image_view(candidate) for candidate in candidates],
        "binding_negative_image_ids": (
            decision["binding_negative_image_ids"] if decision is not None else []
        ),
    }


class BindingNegativeState:
    def __init__(
        self,
        input_path: Path = INPUT,
        positives_path: Path = POSITIVES,
        output_path: Path = OUTPUT,
    ) -> None:
        self.output = output_path
        catalog = load_jsonl(input_path)
        catalog_by_id = index_unique(catalog, "sample_id", input_path.name)
        positives = index_unique(
            load_jsonl(positives_path), "sample_id", positives_path.name
        )
        unknown = set(positives) - set(catalog_by_id)
        if unknown:
            raise ValueError(
                f"{positives_path.name} contains IDs outside {input_path.name}: "
                f"{min(unknown)}"
            )

        # Only reviewed Full Positive tasks with non-positive candidates are shown.
        self.rows: list[dict] = []
        self.positives: dict[str, dict] = {}
        self.skipped_other_split = 0
        self.skipped_unreviewed = 0
        self.skipped_without_candidates = 0
        for row in catalog:
            sample_id = row["sample_id"]
            if task_split(row) not in SPLITS:
                self.skipped_other_split += 1
                continue
            if sample_id not in positives:
                self.skipped_unreviewed += 1
                continue
            positive = validate_positive_set(row, positives[sample_id])
            if not binding_negative_candidates(row, positive):
                self.skipped_without_candidates += 1
                continue
            self.rows.append(row)
            self.positives[sample_id] = positive
        self.rows_by_id = {row["sample_id"]: row for row in self.rows}
        self.index_by_id = {row["sample_id"]: i for i, row in enumerate(self.rows)}

        existing = load_jsonl(output_path) if output_path.exists() else []
        saved = index_unique(existing, "sample_id", output_path.name)
        stale = [sample_id for sample_id in saved if sample_id not in self.rows_by_id]
        if stale:
            raise ValueError(
                f"{output_path.name} contains {stale[0]} without a reviewed "
                "VAL/TEST Full Positive task that has non-positive candidates"
            )
        self.decisions = {
            sample_id: validate_binding_negative_set(
                self.rows_by_id[sample_id], self.positives[sample_id], row
            )
            for sample_id, row in saved.items()
        }
        self.lock = threading.Lock()

    def tasks(self) -> dict:
        """Return lightweight task metadata for navigation and filtering."""

        tasks = [
            {
                "index": index,
                "sample_id": row["sample_id"],
                "case_type": row["case_type"],
                "split": task_split(row),
                "completed": row["sample_id"] in self.decisions,
            }
            for index, row in enumerate(self.rows)
        ]
        completed = sum(item["completed"] for item in tasks)
        return {
            "total": len(tasks),
            "completed": completed,
            "pending": len(tasks) - completed,
            "case_types": list(CASE_TYPES),
            "tasks": tasks,
        }

    def task(self, index: int | None = None, sample_id: str | None = None) -> dict:
        """Load a task by its sample ID, with index kept for navigation."""

        if sample_id is not None:
            row = self.rows_by_id.get(sample_id)
            if row is None:
                raise ValueError("unknown sample_id")
            index = self.index_by_id[sample_id]
        else:
            index = 0 if index is None else index
            if index < 0 or index >= len(self.rows):
                raise ValueError("task index out of range")
            row = self.rows[index]

        decision = self.decisions.get(row["sample_id"])
        summary = self.tasks()
        return {
            "index": index,
            "total": summary["total"],
            "completed": summary["completed"],
            "pending": summary["pending"],
            "is_completed": decision is not None,
            "task": build_task_payload(row, self.positives[row["sample_id"]], decision),
        }

    def save(self, payload: dict) -> dict:
        sample_id = payload.get("sample_id")
        source = self.rows_by_id.get(sample_id)
        if source is None:
            raise ValueError("unknown sample_id")
        row = validate_binding_negative_set(source, self.positives[sample_id], payload)

        with self.lock:
            self.decisions[sample_id] = row
            self.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.output.with_name(f".{self.output.name}.tmp")
            write_jsonl(
                temporary,
                [
                    self.decisions[source_row["sample_id"]]
                    for source_row in self.rows
                    if source_row["sample_id"] in self.decisions
                ],
            )
            os.replace(temporary, self.output)
        return row


class BindingNegativeHandler(BaseHTTPRequestHandler):
    state: BindingNegativeState
    image_root: Path = IMAGE_ROOT

    def _json(self, value: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, error: Exception) -> None:
        self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def _bytes(self, data: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._bytes(HTML.read_bytes(), "text/html; charset=utf-8")
                return

            if parsed.path == "/api/tasks":
                self._json(self.state.tasks())
                return

            if parsed.path == "/api/task":
                params = parse_qs(parsed.query)
                sample_id = params.get("id", [None])[0]
                index = None
                if sample_id is None:
                    index = int(params.get("index", ["0"])[0])
                self._json(self.state.task(index=index, sample_id=sample_id))
                return

            if parsed.path == "/api/image":
                raw_path = parse_qs(parsed.query).get("path", [""])[0]
                relative = Path(unquote(raw_path))
                if not raw_path or relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("unsafe image path")
                image_path = self.image_root / relative
                self._bytes(
                    image_path.read_bytes(),
                    mimetypes.guess_type(image_path.name)[0]
                    or "application/octet-stream",
                )
                return

            self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as error:  # local annotation server: surface useful errors
            self._error(error)

    def do_POST(self) -> None:  # noqa: N802
        try:
            if urlparse(self.path).path != "/api/binding-negative":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            row = self.state.save(payload)
            self._json({"binding_negative": row, "summary": self.state.tasks()})
        except Exception as error:  # local annotation server: surface useful errors
            self._error(error)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the local RCR Binding-negative UI, or publish its reviewed "
            "decisions to final/binding_negatives.jsonl."
        )
    )
    parser.add_argument(
        "command", nargs="?", choices=("serve", "publish"), default="serve"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--positives", type=Path, default=POSITIVES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    parser.add_argument("--final-dir", type=Path, default=FINAL_DIR)
    args = parser.parse_args()

    if args.command == "publish":
        rows = publish(args.input, args.positives, args.output, args.final_dir)
        counts = {split: sum(row["split"] == split for row in rows) for split in SPLITS}
        found = sum(bool(row["binding_negative_image_ids"]) for row in rows)
        images = sum(len(row["binding_negative_image_ids"]) for row in rows)
        print(f"Published {args.final_dir / FINAL_FILE}")
        print(
            f"Reviewed queries: {len(rows)} {counts}; with Binding negatives: "
            f"{found}; Binding-negative images: {images}"
        )
        return

    state = BindingNegativeState(args.input, args.positives, args.output)
    handler = type(
        "BoundBindingNegativeHandler",
        (BindingNegativeHandler,),
        {"state": state, "image_root": args.image_root},
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"RCR Binding-negative selection: http://{args.host}:{args.port}")
    print(f"Input:     {args.input}")
    print(f"Positives: {args.positives}")
    print(f"Output:    {args.output}")
    print(
        f"VAL/TEST tasks: {len(state.rows)} "
        f"(skipped {state.skipped_other_split} TRAIN, "
        f"{state.skipped_unreviewed} without a positive decision, "
        f"{state.skipped_without_candidates} without non-positive candidates)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
