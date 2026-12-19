# Saved results and table exports

The published `results/official/whoweave-main/` predates the validated architecture
(F1, frozen position pair branch, swap loss and post-hoc role term). It must be
regenerated in a fresh campaign; the published files have not been edited.

New main evaluations publish under the configured `<results_root>`:
`<split>/seed-<s>/` for main and `ablations/<key>/<split>/seed-<s>/` for each arm.
Each immutable cohort contains `metrics.json`, `per-query.npz`, `manifest.json`.
The manifest binds source/config/runtime, split/data/gallery, membership, evidence,
selected checkpoints and upstream SHA closure. Modified/incomplete cohorts are
rejected.

`rerank/evaluate.py:evaluate_reranker` writes unrounded per-query AP, ID-filtered
AP, ID success, original shortlist recall/success and the ID-negative subset
indicator. Initial retrieval inherits fitted upstream models and has one
reference row per actual seed. It reuses the S_init order
on head and tail. Its identity/recall metrics are never copied from final scores.

Publishing one evaluation never aggregates partial cohorts. Use
`seeds-report` for completed main seeds. The [study queue](sigir_matrix.md)
writes separate diagnostic bundles and calls `tools/sigir_report.py` for
interim VAL, complete VAL and locked TEST reports. Its main and appendix
tables include the query mean over DUAL and RELATIONAL, paired seed signs
and registered contrasts. An arm manifest must include the matching
extension digest. Main bundles retain their original provenance.

`rerank/results.py:aggregate_results` exports main/variant seed rows, mean ± sample
SD (ddof=1), paired deltas and summary Markdown/CSV/JSON. Per-query seed AP is
aligned before seed averaging and album bootstrap. JSON records full precision,
cluster count, valid/invalid draws for every type and Macro; CSV includes
accounting and delta direction; Markdown states Macro exclusions. See the
[statistical protocol](benchmark_protocol.md). A subset count is a query count,
not a percentage. Undefined subset metrics remain absent.

To reproduce a table row, retain its manifest, selected-checkpoint SHA, method
key, seed and source snapshot, then use the commands in
[the run guide](whoweave_runs.md). The published campaign is in
`results/official/whoweave-main/`.

Main VAL `metrics.json` additionally includes `condition_swaps`: per-pair T/M
scores and margins, exclusion records, and role-only/edited summaries by case
and predicted-member coverage. `role_accuracy` uses half credit for ties at
1e-6; bootstrap intervals use connected album clusters. TEST never opens pairs.
`bash scripts/whoweave.bash seeds-report` rebuilds the main-only VAL/TEST summary.
