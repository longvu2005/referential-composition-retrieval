# WhoWeave results

Final unified-run measurements are pending. No historical measurements are
promoted into this tree; those remain in [experiments](../experiments/README.md).

## Evaluation protocol

Fit/calibrate on TRAIN, select on VAL, lock the scoring configuration, then evaluate TEST.
TEST uses separately stored public memberships from locked selected models.
Only `ALLOW_TEST=1 bash scripts/whoweave.bash test` (or ablation) authorizes it.

Each pipeline seed in **pipeline.seeds = [0,7,21]** uses its own selected
grounding, coarse, TRAIN scene basis and reranker. No upstream models are
averaged. Report individual seeds and **Mean ± sample Std, ddof=1, n=3** on VAL
and TEST. Summaries use unrounded per-query values.

## Layout

```text
results/whoweave/
  README.md
  summary.md                      # human-readable tables, percentage points
  summary.csv                     # one metric/statistic per row
  summary.json                    # numeric means, sample std, n, per-seed rows, CIs
  val/seed-0/{metrics.json,per-query.npz,manifest.json}
  val/seed-7/...
  val/seed-21/...
  test/seed-<s>/...
  ablations/<name>/<split>/seed-<s>/...
```

Each evaluation writes all configured fit seeds and automatically aggregates
all complete cohorts in this tree. There is no fifth driver command. Evaluate
the main split before its ablations: each ablation needs that main reference.
The per-pipeline `<split>-metrics.json` / `<split>-per-query.npz` remain in
`rerank.output_dir`, now accompanied by `<split>-manifest.json` and protected
against replacement too. They use the same canonical metric and array fields as the per-seed bundles.

Per-seed JSON contains same-seed metrics, selection table and selected-checkpoint diagnostics.
NPZ contains `full_ap`, `id_filtered_full_ap`, `full_r1`, `id_r1`, scalar `split`, and
`sample_ids`, `case_types`, `album_components` arrays [Q]. It also stores `base_<metric>` and
`reassigned_<metric>` / `view_swap_<metric>` arrays for enabled diagnostics. All query
arrays are aligned by unique sample IDs; pairing requires identical cases and
album components. No predictions or learned scores are averaged across seeds.

## Manifest and refusal rules

Each seed manifest records the full effective config digest, comparison config
digest, samples.jsonl MD5 and SHA-256, membership SHA-256, coarse checkpoint SHAs,
reranker checkpoint SHA, split evidence fingerprints, source digest, seed lists,
determinism flag, torch/CUDA/GPU and numerical runtime, original UTC creation
time, and metrics/NPZ SHA-256. TEST additionally records `ALLOW_TEST=1` and the
`test` or `ablation` driver workflow. The driver supplies this record through
its process environment; setting YAML permission flags alone is insufficient.

Within a cohort, comparison config/data/source/runtime and seed lists agree.
Membership/coarse/evidence hashes differ per seed and must match the paired
same-seed main/ablation and VAL/TEST pipeline. Every configured pipeline seed must occur exactly once; incomplete,
duplicated, tampered or unmanifested bundles refuse aggregation. Across splits
and ablations, comparison configuration ignores only workflow controls (split,
TEST permission, output/logging paths/names, checkpoint selection paths and
ablation name). Training and model settings stay pinned. Data, membership,
coarse checkpoints, source and expected fit seeds must match. Paired ablations
also require matching shared evidence fingerprints; context files absent by
design in a replacement, such as without-apsi, need not exist for it.

Existing bundles are immutable. An identical retry reuses the original UTC time
and verifies file hashes; a different manifest or different result refuses.
Preserve earlier bundles and choose fresh paths/checkout for a different coarse.scoring.
Summary files are derived views and are replaced only after validation succeeds.
No legacy result is silently imported or overwritten.

## Tables and paired comparisons

Tables include Full-mAP, Macro Full-mAP, Individual Full-mAP, Group Full-mAP,
Dual Full-mAP, Relational Full-mAP, ID-filtered Full-mAP and ID-R@1 for each
fit seed and their Mean ± Std, plus the Correspondence base reference. Missing cases are
shown as `—`. Diagnostics show **WhoWeave − condition reassignment** and **WhoWeave − Subject-view swap**.
Each ablation has Mean ± Std and **Δ = ablation − main**, with per-query AP
averaged over fit seeds before a paired album bootstrap. The 95% percentile CI
resamples connected album components, preserving all queries in each sampled
component: **8,000 draws, NumPy seed 94**. Full and each available case have a CI.
Three decimal places are controlled by `METRIC_DECIMALS` in
`src/rcr/whoweave/rerank/metrics.py`; JSON retains unrounded seed statistics.

[Method](../../docs/whoweave_method.md) · [Run guide](../../docs/whoweave_runs.md) ·
[Configuration](../../configs/whoweave.yaml)

Format `whoweave-evaluation-3` includes resolved config and complete selection
tables for grounding, coarse and reranker. Summary JSON retains these records
and selected checkpoint SHAs per seed. S_base is reported per seed and as
Mean ± sample Std; paired ablations include Δ for each matching seed.
