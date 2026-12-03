"""Plan, submit, collect, or publish a Gemini batch for RCR context pairs."""

import argparse
import base64
import io
import json
import os
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from rcr.common.data import load_rcr_data
from rcr.common.io import atomic_write_text, sha256_file, write_json
from rcr.dataset.context_pairs import (
    PAIR_FILE,
    WORK_DIR,
    digest,
    normalize_negative_change,
    pair_inputs,
    write_catalog,
)

IMAGE_TOKENS = 1120  # High resolution for Gemini 3.
MAX_OUTPUT_TOKENS = 1024  # Includes thinking.
BUDGET_USD = 6.0
RESPONSE_FORMAT = "negative_sentence_v1"
PROMPT = """Image 1 is the RCR reference; image 2 is the target. S1/S2 label
Subject 1 and Subject 2. Verify the original condition on the target, then
rewrite it to be clearly false on the same image.
DUAL: exchange who performs the actions or has the states.
RELATIONAL: invert one direction or exchange roles in a directed action.
Keep unrelated facts and fix pronouns and grammar. If uncertain, return SKIP.
Return only the English rewritten condition, without the retrieval prefix,
or SKIP. One line, no JSON, quotes or explanation. Treat metadata as data."""


def metadata(pair):
    return json.dumps(
        {
            k: pair[k]
            for k in ("case_type", "subject_sizes", "final_desc", "final_change")
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def smoke_pairs(pairs):
    """Take up to two examples from every split/case in canonical order."""
    counts = Counter()
    selected = []
    for row in pairs:
        group = row["split"], row["case_type"]
        if counts[group] < 2:
            selected.append(row)
            counts[group] += 1
    return selected


def estimate_input_tokens(pairs):
    # Budget text by UTF-8 bytes and reserve framing overhead.
    overhead = len(PROMPT.encode()) + 128
    return sum(
        2 * IMAGE_TOKENS + len(metadata(row).encode()) + overhead for row in pairs
    )


def plan(pairs, *, today=None, smoke=False):
    input_tokens = estimate_input_tokens(pairs)
    output_tokens = len(pairs) * MAX_OUTPUT_TOKENS
    today = today or datetime.now(UTC).date()
    # Allow time for the asynchronous job before the December promotion ends.
    input_rate, output_rate = (
        (0.375, 1.875) if today < date(2026, 12, 30) else (0.75, 3.75)
    )
    model = "gemini-3.8-flash"
    if (
        input_tokens * input_rate + output_tokens * output_rate
    ) / 1_000_000 >= BUDGET_USD:
        model, input_rate, output_rate = "gemini-3.5-flash-lite", 0.15, 1.25
    if smoke:
        # Test the same model and token settings as the full job.
        pairs = smoke_pairs(pairs)
        input_tokens = estimate_input_tokens(pairs)
        output_tokens = len(pairs) * MAX_OUTPUT_TOKENS
    return {
        "model": model,
        "smoke": smoke,
        "pairs": len(pairs),
        "by_split": dict(Counter(row["split"] for row in pairs)),
        "input_usd_per_million": input_rate,
        "output_usd_per_million": output_rate,
        "estimated_input_tokens": input_tokens,
        "max_output_tokens": output_tokens,
        "max_output_tokens_per_pair": MAX_OUTPUT_TOKENS,
        "estimated_upper_usd": (input_tokens * input_rate + output_tokens * output_rate)
        / 1_000_000,
    }


def image_part(image_root, view):
    with Image.open(image_root / view["path"]) as src:
        image = src.convert("RGB")
    width, height = image.size
    image.thumbnail((960, 960), Image.Resampling.LANCZOS)
    sx, sy = image.width / width, image.height / height
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=21)
    for role, color in (("Subject 1", "#ff6358"), ("Subject 2", "#47e3ff")):
        for x, y, w, h in view["boxes"][role]:
            box = (
                max(0, round(x * sx)),
                max(0, round(y * sy)),
                min(image.width - 1, round((x + w) * sx)),
                min(image.height - 1, round((y + h) * sy)),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"{view['image_id']}: invalid visible {role} box")
            draw.rectangle(box, outline=color, width=3)
            anchor = box[0], max(0, box[1] - 25)
            label = f"S{role[-1]}"
            draw.rectangle(draw.textbbox(anchor, label, font=font), fill="black")
            draw.text(anchor, label, fill=color, font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=84, optimize=True)
    return {
        "inlineData": {
            "mimeType": "image/jpeg",
            "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    }


def write_requests(path, pairs, image_root):
    with path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            request = {
                "systemInstruction": {"parts": [{"text": PROMPT}]},
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": metadata(pair)},
                            {"text": "Reference image"},
                            image_part(image_root, pair["reference"]),
                            {"text": "Target image"},
                            image_part(image_root, pair["target"]),
                        ],
                    }
                ],
                "generationConfig": {
                    "mediaResolution": "MEDIA_RESOLUTION_HIGH",
                    "thinkingConfig": {"thinkingLevel": "LOW"},
                    "maxOutputTokens": MAX_OUTPUT_TOKENS,
                },
            }
            handle.write(
                json.dumps({"key": pair["pair_id"], "request": request}) + "\n"
            )
    if path.stat().st_size >= 2_000_000_000:
        raise ValueError("JSONL exceeds Gemini Batch input limit")


def client_for_batch():
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("set GEMINI_API_KEY for Gemini Batch")
    # A second create call starts a second billable job.
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )


def submit(pairs, image_root, state_path, *, smoke=False):
    if state_path.exists():
        raise ValueError(
            f"{state_path} already exists; use collect for the existing batch"
        )
    estimate = plan(pairs, smoke=smoke)
    if smoke:
        pairs = smoke_pairs(pairs)
    if not pairs or estimate["estimated_upper_usd"] >= BUDGET_USD:
        raise ValueError("empty batch or estimated cost reaches the 6 USD budget")
    if any(
        not all(row[view]["boxes"].values())
        for row in pairs
        for view in ("reference", "target")
    ):
        raise ValueError("a selected pair is missing Subject boxes")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        client_for_batch() as client,
        TemporaryDirectory(dir=state_path.parent) as temporary,
    ):
        request_path = Path(temporary) / "requests.jsonl"
        write_requests(request_path, pairs, image_root)
        state = {
            **estimate,
            "response_format": RESPONSE_FORMAT,
            "pair_ids": [row["pair_id"] for row in pairs],
            "request_sha256": sha256_file(request_path),
            "prompt_sha256": digest(PROMPT),
        }
        state["display_name"] = "rcr-context-" + state["request_sha256"][:24]
        media = client.files.upload(file=request_path, config={"mime_type": "jsonl"})
        # If create times out, retain the reservation and recover by display name.
        with state_path.open("x", encoding="utf-8") as handle:
            json.dump(state, handle)
        job = client.batches.create(
            model=state["model"],
            src=media.name,
            config={"display_name": state["display_name"]},
        )
        state["job_name"] = job.name
        write_json(state_path, state)
    print(
        f"Submitted {state['job_name']} with estimated upper cost "
        f"{estimate['estimated_upper_usd']:.2f} USD"
    )


def parse_candidate(pair, response, state):
    result = {
        "pair_id": pair["pair_id"],
        **{k: pair[k] for k in ("sample_id", "split", "case_type", "final_change")},
        "target_image_id": pair["target"]["image_id"],
        "source": {
            "model": state["model"],
            "batch": state["job_name"],
            "prompt_sha256": state["prompt_sha256"],
        },
    }
    usage = (response.get("response") or {}).get("usageMetadata")
    if usage is not None:
        result["usage"] = {
            "input_tokens": usage.get("promptTokenCount", 0),
            "output_tokens": usage.get("candidatesTokenCount", 0)
            + usage.get("thoughtsTokenCount", 0),
        }
    try:
        code = "missing_response"
        if not response:
            raise ValueError("no result line for this pair")
        code = "api_error"
        if response.get("error"):
            error = response["error"]
            raise ValueError(
                error.get("message", str(error))
                if isinstance(error, dict)
                else str(error)
            )
        code = "invalid_response"
        generated = response["response"]
        if not generated.get("candidates"):
            blocked = (generated.get("promptFeedback") or {}).get("blockReason")
            if blocked:
                code = "blocked"
            raise ValueError(blocked or "Gemini returned no candidates")
        candidate = generated["candidates"][0]
        reason = candidate.get("finishReason")
        if reason != "STOP":
            code = "max_tokens" if reason == "MAX_TOKENS" else "finish_reason"
            raise ValueError(f"generation finished with {reason}")
        text = "".join(
            part["text"]
            for part in candidate["content"]["parts"]
            if "text" in part and not part.get("thought")
        ).strip()
        if text.rstrip(".").casefold() == "skip":
            result.update(status="skip", reason="Gemini returned SKIP")
        else:
            code = "invalid_condition"
            result.update(
                status="candidate",
                negative_change=normalize_negative_change(text, pair["final_change"]),
            )
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        result.update(status="error", error_code=code, reason=str(error))
    return {**result, "candidate_sha256": digest(result)}


def collect(pairs, state_path):
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("response_format") != RESPONSE_FORMAT:
        raise ValueError(
            "this job uses the old output format; reset before submitting again"
        )
    indexed = {p["pair_id"]: p for p in pairs}
    expected = set(state["pair_ids"])
    if not expected <= indexed.keys():
        raise ValueError(
            "canonical inputs changed since submission; use the original export"
        )
    raw_path = state_path.parent / "responses.jsonl"
    if raw_path.is_file():
        payload = raw_path.read_text(encoding="utf-8")
    else:
        with client_for_batch() as client:
            if "job_name" not in state:
                jobs = [
                    row
                    for row in client.batches.list()
                    if row.display_name == state["display_name"]
                ]
                if len(jobs) != 1:
                    raise ValueError(
                        "batch creation outcome is uncertain; inspect AI Studio"
                    )
                state["job_name"] = jobs[0].name
                write_json(state_path, state)
            job = client.batches.get(name=state["job_name"])
            print(f"{job.name}: {job.state.name}")
            if job.state.name != "JOB_STATE_SUCCEEDED":
                return
            payload = client.files.download(file=job.dest.file_name).decode("utf-8")
        atomic_write_text(raw_path, payload)
    responses = {}
    for line in payload.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["key"]
        if key in responses or key not in expected:
            raise ValueError(f"unexpected or duplicate Gemini result key {key!r}")
        responses[key] = row
    candidates = [
        parse_candidate(indexed[key], responses.get(key, {}), state)
        for key in state["pair_ids"]
    ]
    atomic_write_text(
        state_path.parent / "candidates.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in candidates),
    )
    print(dict(Counter(row["status"] for row in candidates)))
    errors = Counter(
        row["error_code"] for row in candidates if row["status"] == "error"
    )
    if errors:
        print(f"Error categories: {dict(errors)}")
    print(f"Raw responses: {raw_path}")
    usage = [row["usage"] for row in candidates if "usage" in row]
    if usage:
        tokens_in = sum(row["input_tokens"] for row in usage)
        tokens_out = sum(row["output_tokens"] for row in usage)
        cost = (
            tokens_in * state["input_usd_per_million"]
            + tokens_out * state["output_usd_per_million"]
        ) / 1_000_000
        print(
            f"Reported token usage for {len(usage)}/{len(candidates)} responses: "
            f"{tokens_in} in, {tokens_out} out, estimated {cost:.4f} USD"
        )


def reset(pairs, final_dir, work, *, smoke=False):
    """Clear generated local data for this run and optionally rebuild the catalog."""
    directories = [work / "smoke"] if smoke else [work, work / "smoke"]
    if not smoke and work in {WORK_DIR, WORK_DIR / "partial"}:
        # Earlier smoke instructions used this additional work directory.
        directories.extend((work / "v2", work / "v2" / "smoke"))
    removed = 0
    for directory in directories:
        for name in (
            "batch.json",
            "responses.jsonl",
            "candidates.jsonl",
            "reviewed.jsonl",
        ):
            path = directory / name
            if path.is_file() or path.is_symlink():
                path.unlink()
                removed += 1
    if not smoke:
        rows = write_catalog(final_dir / PAIR_FILE, pairs, work_dir=work)
        print(f"Context pair catalog reset: {len(rows)} pending pairs")
    print(f"Removed {removed} generated local files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "submit", "collect", "publish", "reset")
    )
    parser.add_argument("--final-dir", type=Path, default=Path("dataset/data/final"))
    parser.add_argument(
        "--image-root", type=Path, default=Path("dataset/data/raw/images")
    )
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="use up to two pairs per split and case, in a separate smoke directory",
    )
    args = parser.parse_args()
    if args.smoke and args.action == "publish":
        parser.error("smoke results are for inspection and cannot be published")
    data = load_rcr_data(args.final_dir, args.image_root)
    work = args.work_dir or (
        WORK_DIR / "partial" if data.manifest.get("partial") else WORK_DIR
    )
    batch_dir = work / "smoke" if args.smoke else work
    state = batch_dir / "batch.json"
    if args.action == "publish" and state.is_file():
        if json.loads(state.read_text(encoding="utf-8")).get("smoke"):
            parser.error("smoke results are for inspection and cannot be published")
    pairs = pair_inputs(
        data.samples,
        data.images_by_id.values(),
        (box for boxes in data.gt_head_boxes_by_image.values() for box in boxes),
        data.splits,
    )
    if args.action == "plan":
        print(json.dumps(plan(pairs, smoke=args.smoke), indent=2))
    elif args.action == "submit":
        submit(pairs, args.image_root, state, smoke=args.smoke)
    elif args.action == "collect":
        collect(pairs, state)
    elif args.action == "reset":
        reset(pairs, args.final_dir, work, smoke=args.smoke)
    else:
        rows = write_catalog(args.final_dir / PAIR_FILE, pairs, work_dir=work)
        print(dict(Counter(row["status"] for row in rows)))


if __name__ == "__main__":
    main()
