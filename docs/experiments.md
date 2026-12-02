# Evaluation and reports

Follow the [run guide](proposed_runs.md) and
[benchmark protocol](benchmark_protocol.md) when producing results.

## Selected validation and test

Training exports the selected validation result. Set `RUN_DIR` to the
training run's `output.dir`. Use its selection to run test and export both reports.

```bash
.venv-proposed/bin/python tools/report.py --split val --run "proposed=$RUN_DIR/selected/val"
.venv-proposed/bin/python -m tools.run run --config "$RUN_DIR/selected.yaml" --split test
.venv-proposed/bin/python tools/report.py --split test --run "proposed=$RUN_DIR/selected/test"
```

Pass the directory containing the saved metrics and run metadata to
`--run proposed=DIRECTORY`. For a different export root, pass `--output-dir`.

## Saved-ranking evaluation

Evaluate an existing ranking with its matching configuration and split.
Set `RESULT_CONFIG` to the YAML used to create it and `SPLIT` to its split.

```bash
.venv-proposed/bin/python -m tools.run evaluate --config "$RESULT_CONFIG" --split "$SPLIT"
```

Evaluation checks the saved split and binds regenerated metrics to run metadata.
Reporting reads these saved results.

## Exported tables

Reports are written under the report output directory in a subdirectory for
each split.

| Files | Contents |
| --- | --- |
| `overall.csv`, `overall.md`, `overall.tex` | Overall benchmark metrics |
| `by_case.csv`, `by_case.md`, `by_case.tex` | Metrics grouped by query case |

CSV uses fractions. Markdown and LaTeX use percentages. `--formats` and
`--decimals` control presentation. Reports validate saved-run consistency before
replacing the active exports.

Keep the effective configuration, selected checkpoint and run metadata with
reported results. Use validation for model selection and test for final results.
