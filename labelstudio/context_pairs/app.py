"""Local review UI for generated RCR context pairs."""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from rcr.common.data import load_rcr_data
from rcr.common.io import atomic_write_text, index_unique, load_jsonl
from rcr.dataset.context_pairs import (
    WORK_DIR,
    normalize_negative_change,
    pair_inputs,
    validate_candidate,
)

HTML = Path(__file__).with_name("app.html")


class ReviewState:
    def __init__(self, pairs, work_dir: Path, image_root: Path) -> None:
        self.image_root = image_root
        self.output = work_dir / "reviewed.jsonl"
        self.lock = Lock()
        self.pairs = {row["pair_id"]: row for row in pairs}
        source = work_dir / "candidates.jsonl"
        if not source.is_file():
            raise ValueError(f"{source} is missing. Run collect first.")
        self.candidates = {
            pair_id: row
            for pair_id, row in index_unique(
                load_jsonl(source), "pair_id", str(source)
            ).items()
            if row["status"] == "candidate"
        }
        for pair_id, candidate in self.candidates.items():
            pair = self.pairs.get(pair_id)
            if pair is None:
                raise ValueError(
                    f"{pair_id}: candidate is absent from this export. "
                    "Use the dataset export used for the batch."
                )
            validate_candidate(pair, candidate)
        existing = load_jsonl(self.output) if self.output.is_file() else []
        self.reviews = index_unique(existing, "pair_id", str(self.output))

    def _review(self, candidate: dict) -> dict | None:
        review = self.reviews.get(candidate["pair_id"])
        if review and review["candidate_sha256"] == candidate["candidate_sha256"]:
            return review
        return None

    def tasks(self) -> list[dict]:
        rows = []
        for pair_id, candidate in self.candidates.items():
            pair = self.pairs[pair_id]
            review = self._review(candidate)
            rows.append(
                {
                    **{
                        key: pair[key]
                        for key in ("pair_id", "sample_id", "split", "case_type")
                    },
                    "decision": review["decision"] if review else None,
                }
            )
        return rows

    def task(self, pair_id: str) -> dict:
        candidate = self.candidates[pair_id]
        pair = self.pairs[pair_id]
        return {
            "pair_id": pair_id,
            "candidate_sha256": candidate["candidate_sha256"],
            "target_image_id": pair["target"]["image_id"],
            "target_boxes": pair["target"]["boxes"],
            "final_change": pair["final_change"],
            "negative_change": candidate["negative_change"],
            "review": self._review(candidate),
        }

    def image_path(self, pair_id: str) -> Path:
        if pair_id not in self.candidates:
            raise KeyError(pair_id)
        # Split folders under the image root may be symlinks to a shared PIPA
        # copy, so validate the catalog path instead of its resolved location.
        relative = Path(self.pairs[pair_id]["target"]["path"])
        if not relative.parts or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe target image path")
        return self.image_root / relative

    def save(self, payload: dict) -> dict:
        pair_id = payload.get("pair_id")
        if not isinstance(pair_id, str) or pair_id not in self.candidates:
            raise ValueError("unknown pair ID")
        candidate = self.candidates[pair_id]
        fingerprint = candidate["candidate_sha256"]
        if payload.get("candidate_sha256") != fingerprint:
            raise ValueError("the candidate has changed; reload the task")
        decision = payload.get("decision")
        if decision not in ("accept", "reject"):
            raise ValueError("decision must be accept or reject")

        row = {
            "pair_id": pair_id,
            "candidate_sha256": fingerprint,
            "decision": decision,
        }
        if decision == "accept":
            suggestion = candidate["negative_change"]
            corrected = normalize_negative_change(
                payload.get("negative_change", suggestion),
                self.pairs[pair_id]["final_change"],
            )
            if corrected != suggestion:
                row["negative_change"] = corrected

        with self.lock:
            reviews = {**self.reviews, pair_id: row}
            atomic_write_text(
                self.output,
                "".join(
                    json.dumps(record, ensure_ascii=False) + "\n"
                    for record in reviews.values()
                ),
            )
            self.reviews = reviews
        return row


class ReviewHandler(BaseHTTPRequestHandler):
    state: ReviewState

    def _send(self, data: bytes, content_type: str, status: HTTPStatus) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, value, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(
            json.dumps(value, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            status,
        )

    def do_GET(self) -> None:  # noqa: N802
        request = urlsplit(self.path)
        pair_id = parse_qs(request.query).get("id", [""])[0]
        try:
            if request.path == "/":
                self._send(HTML.read_bytes(), "text/html; charset=utf-8", HTTPStatus.OK)
            elif request.path == "/api/tasks":
                self._json(self.state.tasks())
            elif request.path == "/api/task":
                self._json(self.state.task(pair_id))
            elif request.path == "/api/image":
                path = self.state.image_path(pair_id)
                mime_type = mimetypes.guess_type(path.name)[0] or ""
                if not mime_type.startswith("image/"):
                    raise ValueError("unsupported target image type")
                self._send(path.read_bytes(), mime_type, HTTPStatus.OK)
            else:
                self._json({"error": "unknown route"}, HTTPStatus.NOT_FOUND)
        except (KeyError, FileNotFoundError):
            self._json(
                {"error": "task or target image not found"}, HTTPStatus.NOT_FOUND
            )
        except ValueError as error:
            self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except OSError as error:
            self._json(
                {"error": f"Could not read target image: {error}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_POST(self) -> None:  # noqa: N802
        if urlsplit(self.path).path != "/api/review":
            self._json({"error": "unknown route"}, HTTPStatus.NOT_FOUND)
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("expected a JSON review")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65_536:
                raise ValueError("invalid review size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("expected a JSON object")
            self._json(self.state.save(payload))
        except ValueError as error:
            self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except OSError as error:
            self._json(
                {"error": f"Could not save review: {error}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--final-dir", type=Path, default=Path("dataset/data/final"))
    parser.add_argument(
        "--image-root", type=Path, default=Path("dataset/data/raw/images")
    )
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    try:
        data = load_rcr_data(args.final_dir, args.image_root)
        work_dir = args.work_dir or (
            WORK_DIR / "partial" if data.manifest.get("partial") else WORK_DIR
        )
        pairs = pair_inputs(
            data.samples,
            data.images_by_id.values(),
            (box for boxes in data.gt_head_boxes_by_image.values() for box in boxes),
            data.splits,
        )
        state = ReviewState(pairs, work_dir, data.image_root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    handler = type("BoundReviewHandler", (ReviewHandler,), {"state": state})
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(
            f"RCR context-pair review: http://{args.host}:{server.server_port}",
            flush=True,
        )
        print(f"Output: {state.output}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
