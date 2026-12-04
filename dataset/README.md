# RCR Dataset

The dataset supports retrieval from a reference image, Subject descriptions and
a requested change. A Subject may refer to one or several people.

## Case types

| Case | Description |
| --- | --- |
| `INDIVIDUAL` | One Subject with one identity |
| `GROUP` | One Subject with multiple identities |
| `DUAL` | Two Subjects with separate requested changes |
| `RELATIONAL` | Two Subjects connected by an ordered relation |

## Data layout

```text
dataset/data/raw/{annotations,metadata,images}/
dataset/data/work/{selection,review,positives}/
dataset/data/final/
```

Raw inputs include `annotations/export_stage2.jsonl`, `metadata/pair_data.json`,
`metadata/index.txt` and the local image tree. Preserve canonical source records.
Ordered pairs in `pair_data.json` define benchmark sample splits; `index.txt`
defines the indexed image gallery. Raw images are stored separately from Git.

Working data records selection, text review and Full Positive decisions.
Records use a stable `sample_id` throughout the pipeline.

## Final data

| File | Contents |
| --- | --- |
| `samples.jsonl` | Queries, Subjects, instructions and reviewed positives |
| `images.jsonl` | Canonical image registry |
| `gallery.jsonl` | Ordered image registry for shared features |
| `head_boxes.jsonl` | Ground truth head and identity annotations |
| `manifest.json` | Dataset version and counts |
| `splits/{train,val,test}.txt` | Sample IDs for each split |

Retrieval uses the query's image split and excludes the reference image.
The loader intersects reviewed positives with that gallery in memory.
See the [benchmark protocol](../docs/benchmark_protocol.md) for evaluation rules.

## Construction pipeline

Install the dataset environment and prepare text review tasks:

```bash
bash scripts/setup.bash dataset
bash scripts/data/prepare_review.bash
```

Complete text and Subject review using the
[annotation UI](../labelstudio/README.md), then prepare positive candidates:

```bash
bash scripts/data/prepare_positives.bash
```

Complete Full Positive decisions and stop the annotation UI. Set
`DATASET_VERSION` to the version for the export.

```bash
bash scripts/data/finalize.bash --version "${DATASET_VERSION:?Set the dataset version}"
```

`--allow-partial` writes an incomplete labeling export to `final_partial/`.
Preparation preserves existing decisions. Changed text or Subjects require
reinspection of affected positive labels. Stop the relevant UI before refreshing
or normalizing its files.

Optional CLIP ordering for new positive tasks uses the `dataset-clip` environment
and `prepare_positives.bash --clip-rerank`. Existing tasks retain their order.
Individual pipeline commands are available under `tools/data/`.

## Sample fields

| Field | Meaning |
| --- | --- |
| `sample_id`, `case_type` | Stable query identifier and case |
| `query_image_id`, `target_image_id` | Reference image and original seed target |
| `positive_image_ids` | Reviewed Full Positives, including the seed target |
| `subjects` | Subject slots and annotated identity membership |
| `final_desc`, `final_change`, `final_instruction` | Reviewed text and composed instruction |

Construction validates identifiers, split membership, seed preservation and
identity compatibility. Text quality and positive completeness are established
through human review. Use the [audit guide](../docs/full_positive_audit.md) for
integrity and review-coverage checks.

## DUAL and RELATIONAL context pairs

Finalize also writes `final/context_pairs.jsonl`. It lists one reference–seed
target pair per DUAL or RELATIONAL query across train, val and test. Each row
uses canonical IDs and a pair fingerprint that binds the original text and
Subject head annotations. Positive text comes from `samples.jsonl` by
`sample_id`. Context-pair data is read separately from the retrieval dataset.

To generate candidates from an existing final export, install the optional
Gemini dependency and set the `GEMINI_API_KEY` environment variable. The work
directory holds the resumable job and candidate records.

```bash
.venv-dataset/bin/python -m pip install -e '.[gemini]'
.venv-dataset/bin/python -m tools.data.gemini_context_pairs plan
.venv-dataset/bin/python -m tools.data.gemini_context_pairs submit
.venv-dataset/bin/python -m tools.data.gemini_context_pairs collect
```

To test the real API before the full batch, use the same commands with
`--smoke`:

```bash
.venv-dataset/bin/python -m tools.data.gemini_context_pairs plan --smoke
.venv-dataset/bin/python -m tools.data.gemini_context_pairs submit --smoke
.venv-dataset/bin/python -m tools.data.gemini_context_pairs collect --smoke
```

This uses the full batch model and two examples per split and case, up to
12 pairs. Inspect `dataset/data/work/context_pairs/smoke/candidates.jsonl`
before sending the full batch. The smoke job has its own state and billing.
Its results stay in the smoke directory. Omit `--smoke` for the full batch.

The plan needs only the canonical metadata. Submission needs the raw images.
Each request contains JPEG previews of the reference and target with annotated
S1/S2 head boxes, the canonical descriptions and action text, and the edit
prompt. The Gemini Batch job uses high image resolution and a capped response
including thinking. The planner uses Gemini 3.8 Flash if its estimated cost
fits the 6 USD budget and 3.5 Flash-Lite when needed. The estimate uses a
conservative text allowance and the published Batch token rates. `collect`
reports token usage when provided by Gemini. Run it again while the job is
pending. A saved batch reservation prevents submitting a duplicate job.

Gemini returns one rewritten condition or `SKIP`. The collector joins by
request key, normalizes the condition to the dataset format and saves raw
replies in `responses.jsonl`. It reports invalid output and API failures
separately from skips. Each request has up to 1,024 output tokens including
thinking.

Review candidates for **train, val and test** with
`.venv-dataset/bin/python -m labelstudio.context_pairs.app`. The [review UI](../labelstudio/README.md#context-pair-review)
shows the target and original condition, and allows corrections to the proposed
condition before acceptance. Each decision is saved in
`dataset/data/work/context_pairs/reviewed.jsonl` with `pair_id`,
`candidate_sha256` and `decision`. An accepted correction also stores
`negative_change`. Accept when the original condition holds and the rewrite is
false on the same target. Only accepted candidates are published as `verified`
negatives. The original condition still comes from `samples.jsonl`.

For a fresh run after a completed batch, use
`.venv-dataset/bin/python -m tools.data.gemini_context_pairs reset`. This removes the local
batch metadata, replies, candidates and review decisions and resets the
context-pair catalog to pending. The original benchmark data is preserved.
The default reset includes prior `smoke/` and `v2/` outputs. With
`--smoke`, reset clears just the selected smoke job's local files.

Run finalize as usual, or refresh just the context-pair file:

```bash
.venv-dataset/bin/python -m tools.data.gemini_context_pairs publish
```

For another canonical export, pass `--final-dir` and `--image-root` as needed.
Use a separate `--work-dir` for an independent generation. The default finalize
step reads the default work directory, with a separate `partial` directory for
partial exports.

[Gemini Batch API](https://ai.google.dev/gemini-api/docs/batch-api) ·
[Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)
