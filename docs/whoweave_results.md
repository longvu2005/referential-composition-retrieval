# Saved results and table exports

Current official results live under `results/official/whoweave-v2/`:
`<split>/seed-<s>/` for main and `ablations/<key>/<split>/seed-<s>/` for each arm.
Each immutable cohort contains `metrics.json`, `per-query.npz`, `manifest.json`.
The manifest binds source/config/runtime, split/data/gallery, membership, evidence,
selected checkpoints and upstream SHA closure. Modified/incomplete cohorts are
rejected. Historical results cannot be promoted by renaming or editing hashes.

`rerank/evaluate.py:evaluate_reranker` writes unrounded per-query AP, ID-filtered
AP, ID success, original shortlist recall/success and the ID-negative subset
indicator. Base and initial rankings have separate references. Initial retrieval
and base inherit fitted upstream models and therefore have three genuine seed
rows; they are not deterministic baselines. The initial row reuses S_init order
on head and tail. Its identity/recall metrics are never copied from final scores.

`rerank/results.py:aggregate_results` exports main/variant seed rows, mean ± sample
SD (ddof=1), paired deltas and summary Markdown/CSV/JSON. Per-query seed AP is
aligned before seed averaging and album bootstrap. JSON records full precision,
cluster count, valid/invalid draws for every type and Macro; CSV includes
accounting and delta direction; Markdown states Macro exclusions. See the
[statistical protocol](benchmark_protocol.md). A subset count is a query count,
not a percentage. Undefined subset metrics remain absent.

Rebuild only from permitted saved VAL bundles, without inference or tracking:

```bash
PYTHONPATH=src:. python tools/reproduce.py tables \
  --root results/official/whoweave-v2 --output reproduction/val-tables-new
```

The source cohorts are read-only; tables are written to a fresh reproduction
directory. This command does not read saved TEST arrays. The older coarse
`tools/report.py --split val ...` exporter validates `run.json`/`metrics.json`
binding and exports CSV/Markdown/LaTeX; it only supports the method actually
registered there (`whoweave`), not an imaginary external baseline suite.

To reproduce a table row, retain its manifest, selected-checkpoint SHA, method
key, seed and source snapshot, then use the commands in
[the run guide](whoweave_runs.md). To recompute metrics from saved coarse rankings
against allowed labels, use [prediction re-evaluation](whoweave_reproduction.md).
Real official rows and comparative scientific conclusions remain pending fresh
three-seed TRAIN/VAL. Synthetic smoke numbers are not benchmark measurements.
