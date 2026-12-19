# Annotation UIs

The local interfaces support text/Subject review, Full Positive selection,
Binding-negative selection and context-pair review. They use JSONL files under
`dataset/data/work/`.
Install the dataset environment with `bash scripts/setup.bash dataset`.

## Text and Subject review

Prepare tasks and launch the interface.

```bash
bash scripts/data/prepare_review.bash
.venv-dataset/bin/python -m labelstudio.review.app
```

Open the URL printed by the app. Review the text and Subject assignments, then save
completed tasks. Subject boxes are fixed metadata. Saved tasks remain available
for later edits.

## Full Positive selection

After text review, prepare candidates and launch the interface.

```bash
bash scripts/data/prepare_positives.bash
.venv-dataset/bin/python -m labelstudio.positives.app
```

Open the URL printed by the app. Select images that satisfy the complete query.
Candidates are identity-compatible images in the query's split. The original
seed target stays selected. Save the task to persist decisions. You can reopen
completed tasks.

Optional `--clip-rerank` during preparation orders new tasks using CLIP. See the
[dataset guide](../dataset/README.md) for environment setup and finalization.

## Binding-negative selection

After Full Positive selection, launch the interface.

```bash
.venv-dataset/bin/python -m labelstudio.binding_negatives.app
```

Open `http://127.0.0.1:8093`. A Binding negative has every required identity and
every requested state, action or relation, but at least one condition is not
satisfied by the specified Subject. Only VAL and TEST queries are annotated;
TRAIN tasks are not shown. Tasks reuse the Full Positive catalog without the
saved Full Positives, so candidates keep the catalog order and high CLIP scores
stay on top. Tasks without a positive decision or without non-positive
candidates are skipped. Nothing is selected by default; saving an
empty selection records a reviewed task without Binding negatives.

The app refuses to start when a saved Binding negative has since become a Full
Positive or its task left the queue. Resolve such labels before annotating.

Stop the app when annotation is complete and publish the reviewed tasks.

```bash
.venv-dataset/bin/python -m labelstudio.binding_negatives.app publish
```

Publishing checks every decision against the catalog, the saved Full Positives
and `final/` (VAL or TEST query; same text, Subjects, query, seed and Full
Positives; query split; every required identity). It then replaces `final/binding_negatives.jsonl` in one
write, or writes nothing when a check fails. Run it again after later edits.
Other `final/` files, including `manifest.json`, are unchanged.

## Context-pair review

After Gemini `collect`, start the review UI from the repository root.

```bash
.venv-dataset/bin/python -m labelstudio.context_pairs.app
```

Open `http://127.0.0.1:8092`. The UI shows the target image with fixed S1/S2
boxes, the original condition and an editable Gemini proposal. Filter the
queue by split, case or decision. Review all three splits. Choose **Accept &
save** when the original condition is true and the proposed condition is
clearly false on this target. Edit the proposal first when needed. **Reject**
records an unusable pair. Both actions save immediately. Skips and generation
errors are outside the review queue.

Stop the app when review is complete and run
`.venv-dataset/bin/python -m tools.data.gemini_context_pairs publish`. Accepted edits are kept
in `reviewed.jsonl` and published to `final/context_pairs.jsonl`. The original
condition and Gemini candidate files remain separate.

All apps accept `--host` and `--port`. The Binding-negative app also accepts
`--input`, `--positives`, `--output`, `--image-root` and `--final-dir`. The context-pair app also accepts
`--final-dir`, `--image-root` and `--work-dir` for the same export and working
directory used by `collect` and `publish`.

## Saved data

| Interface | Task catalog | Decisions |
| --- | --- | --- |
| Review | `review/review_input.jsonl` | `review/reviewed.jsonl` |
| Positives | `positives/positive_set_input.jsonl` | `positives/positive_sets.jsonl` |
| Binding negatives | `positives/positive_set_input.jsonl` minus `positives/positive_sets.jsonl` | `binding_negatives/binding_negatives.jsonl` |
| Context pairs | `context_pairs/candidates.jsonl` | `context_pairs/reviewed.jsonl` |

Paths are relative to `dataset/data/work/`. Preparation refreshes task catalogs
while retaining completed decisions. Review edits may require rechecking affected
positive labels. Stop the relevant UI before refreshing or finalizing files.

For a separate review queue, the positive UI accepts `--input`, `--output` and
`--image-root`. Keep audit outputs separate until reviewed decisions are
reconciled with canonical data. See the [audit guide](../docs/full_positive_audit.md).
