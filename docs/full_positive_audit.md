# Full Positive audit

The audit checks annotation integrity, identity compatibility and review coverage
within each query's gallery. It produces diagnostic reports and optional manual
review tasks.

## Run the audit

Use the dataset environment. Set `FINAL_DIR` to the dataset export and
`IMAGE_ROOT` to its raw images. Choose paths for the JSON report and optional
review queue using `AUDIT_REPORT` and `REVIEW_QUEUE`.

```bash
.venv-dataset/bin/python tools/data/audit.py \
  --final-dir "$FINAL_DIR" --image-root "$IMAGE_ROOT" \
  --output "$AUDIT_REPORT" --review-queue "$REVIEW_QUEUE"
```

Supply `--positive-catalog` and `--positive-decisions` to check the original
review evidence. `--strict` returns a failing status when unresolved findings
remain, after saving the report.

## Interpret findings

The report covers invalid annotations, query conflicts, out-of-split labels
and review scope.

| Scope | Meaning |
| --- | --- |
| `unknown` | Required review evidence is absent |
| `stale` | Review evidence differs from current data |
| `partial_catalog` | The catalog covers part of the eligible candidate set |
| `complete_catalog` | Matching review evidence covers all eligible candidates |

Review coverage does not establish semantic correctness. ID-compatible images
outside the Full Positive set still require human judgment.

## Manual review

Set `REVIEW_DECISIONS` to a separate output file and open the generated queue.

```bash
.venv-dataset/bin/python -m labelstudio.positives.app \
  --input "$REVIEW_QUEUE" --output "$REVIEW_DECISIONS" --image-root "$IMAGE_ROOT"
```

Reconcile accepted decisions with canonical work files before rebuilding the
dataset. The audit leaves canonical labels unchanged. New annotations require
fresh evaluation and validation selection under the
[benchmark protocol](benchmark_protocol.md).

For GT-to-detection coverage, pass the directory from `data.detection_cache`
with `--detection-cache` and the experiment YAML with `--config`. The audit
then uses that run's `supervision.head_iou` and `supervision.unmatched_score_offset`.
