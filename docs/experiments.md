# Evaluation and reports

Follow the [run guide](whoweave_runs.md) and
[benchmark protocol](benchmark_protocol.md) when producing results.

## WhoWeave results

Use the single driver after fitting with `bash scripts/whoweave.bash train`:

```bash
bash scripts/whoweave.bash val
bash scripts/whoweave.bash ablation all
# After separate final TEST permission and all-method lock only:
# ALLOW_TEST=1 bash scripts/whoweave.bash test
```

Stage-2 aggregation and manifests are specified in the
[results guide](whoweave_results.md). Historical measurements remain
in [experiments](../results/experiments/README.md).

## Saved coarse ranking reports

`tools/report.py` validates saved coarse evaluator results and exports paper
tables. It does not run inference or evaluate stage-2 artifact files. Set
`RUN_DIR` to the coarse run's output directory:

```bash
.venv-whoweave/bin/python tools/report.py --split val --run "whoweave=$RUN_DIR/selected/val"
```

For an already evaluated locked TEST coarse ranking, the same read-only report
command accepts `--split test --run "whoweave=$RUN_DIR/selected/test"`.
Pass the directory containing `metrics.json` and `run.json` to
`--run whoweave=DIRECTORY`. For another export root, pass `--output-dir`.

## Saved-ranking evaluation

Evaluate an existing TRAIN/VAL ranking with its matching configuration and split.
TEST execution is confined to the locked driver; reporting existing TEST metrics
remains a read-only export.
Set `RESULT_CONFIG` to the YAML used to create it and `SPLIT` to its split.

```bash
.venv-whoweave/bin/python -m tools.run evaluate-coarse --config "$RESULT_CONFIG" --split "$SPLIT"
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
