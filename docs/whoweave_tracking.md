# WhoWeave tracking

Tracking is runtime-only. `configs/runtime/local.yaml` declares exactly
`wandb.{enabled,project,group,mode,log_every_steps}`; unknown keys are refused.
The group is `whoweave-main`. Modes are `auto`, `online`, `offline`, `disabled`.
Tracking overrides never change the scientific config digest. The resolved
config/digest, seed, phase, source digest and upstream provenance are recorded
separately. The environment lock pins the W&B package version.

Defaults are `enabled: false`, `mode: disabled`, even with credentials.
Only an explicit runtime override may enable `auto` or `online`; `auto` then
chooses online when credentials are present and offline otherwise. Scientific
and review-bundle defaults never send. Local journals remain available.

## Runs and metrics

All runs share `whoweave-main`. Ablations keep this group and add
`ablation=<name>` as a tag and config field, making comparisons across the same
seed straightforward. They have their own reranker output and tracking journal.

| Name | job_type / phase | Recorded values |
| --- | --- | --- |
| `seed-S/grounding` | `grounding` | `full/*` and `fold-K/*`: actual total loss, membership CE, count NLL, within-set contrast; full-model VAL aligned-Subject mean F1 and eligible/total query counts; full-model selection only; OOF report, fold and input hashes |
| `seed-S/coarse` | `coarse` | Identity loss and body/head contrastive terms; all existing milestone VAL overall/case metrics and ID-filtered Full-mAP; CandidateRecall@K and K for selection, with Full-mAP diagnostic only |
| `seed-S/evidence` | `evidence` | scene-basis time, image count, rank and retained energy; pretrained constants and artifact sizes/SHAs |
| `seed-S/rerank[/ABLATION]` | `rerank` | Listwise/total loss; APSI crop and scene shares, kappa/text scale; TRAIN normalization time, counts, moment summaries and SHA; all milestone VAL metrics; unrounded mean of Full/Macro Full-mAP selection value |
| `evaluation/val`, `evaluation/test` | `evaluation` | Saved aggregator rows: per-seed metrics, Mean and sample Std (`ddof=1`, n=3), S_init references and ablation rows; summary SHA, manifest hashes and selection records |

The evidence run reports fit times, sizes and hashes per seed. Normalization belongs to rerank. There are no extra
runs for each statistic or grounding fold. Fold namespaces keep OOF learning
curves distinct while retaining the full-TRAIN selection decision in one run.

Neural phases also record LR for **every** optimizer group, gradient norm,
training/validation seconds, CUDA allocated/reserved/peak bytes and utilization
when Torch/NVML supports it. CPU or missing telemetry providers simply omit GPU
values. Neural fitting curves use
`epoch` (grounding has `full/epoch` and `fold-K/epoch`); diagnostics use independent
`step/update` or `step/fold-K/update` axes and `wandb.log_every_steps`.

Retrieval VAL metrics include Full-mAP, Macro Full-mAP, INDIVIDUAL/GROUP/DUAL/
RELATIONAL Full-mAP, ID-mAP, ID-filtered Full-mAP, and Full/ID R@1/5/10. Coarse
also records its existing candidate recall/success metrics and case diagnostics.
R@K means at least one positive in the top K, as in the evaluator. Grounding
only has membership validation; retrieval metrics require the downstream model.
Grounding and coarse metrics retain their evaluator's fractions; reranker and
aggregated metrics retain percentage points. Logging adds no validation, model forward or optimizer step. ID diagnostics
reduce the rankings already evaluated.

Selections record `best_epoch`, best checkpoint path/SHA and `selection_table`
(a W&B Table, with snapshot paths/SHAs). Provenance includes config/source,
dataset/splits/folds, frozen inputs, fitted phases, memberships and upstream
checkpoint/evidence hashes. Tables and summaries also remain in the local journal.

## Local truth and resume

Grounding, coarse, evidence and reranker phases write `tracking/{state.json,config.json,scalars.jsonl,scalars.csv}`
under its run directory, even with W&B disabled or missing. CSV is a long-form
projection (`event,metric,value`) and is repaired from JSONL at startup. Immutable
result bundles and aggregator `summary.{json,csv,md}` remain the result source of
truth. Evaluation tracking reads `summary.json` after aggregation; it does not
calculate metrics or seed statistics again.

The journal persists the run ID, delivered-event cursor and per-namespace epoch/
step cursors. Neural checkpoints and coarse progress
retain the same registration. Restarts pass the original ID and `resume="must"`;
changing the project/identity or losing the original journal is refused. Grounding
and reranker still replay a partial epoch from its saved optimizer boundary;
journal event keys skip already-recorded steps/epochs during that replay.

W&B offline mode ignores native resume. The adapter therefore writes a distinct
SDK segment under `tracking/segments/N/`, retaining the **same ID** and monotonically
increasing SDK steps across segments. Keep the complete journal and all segments.
For offline fallback, sync segments in numeric N order, one command at a time:

```bash
wandb sync /path/to/phase/tracking/segments/0/wandb/offline-run-TIMESTAMP-ID
wandb sync /path/to/phase/tracking/segments/1/wandb/offline-run-TIMESTAMP-ID
```

Use the pinned SDK's `wandb sync --help`; its
[v0.31.3 CLI](https://github.com/wandb/wandb/blob/v0.31.3/wandb/cli/cli.py)
does not expose an `--append` option. Sync earlier offline segments before
resuming the same ID online. The pinned sync implementation also includes the
[resumed-history preservation fix](https://github.com/wandb/wandb/pull/12668).
No SDK/cloud delivery is claimed as a transaction with the optimizer checkpoint:
the durable local journal is authoritative after a process or network failure.
SDK failures retain local values and emit only a fixed credential-free warning.

## Isolation and verification

Every SDK import/init/define/log/Table/config/summary/finish call saves/restores
Python, NumPy, Torch CPU and already-initialized CUDA RNG states, including on SDK
exceptions. Automatic SDK system sampling, console capture and code capture are
disabled; telemetry is collected explicitly. No `watch`, model hooks, scheduler,
model-mode changes or credential writes are used. Tracking does not initialize
CUDA just to capture RNG state. Explicit sampler generators are never handed to
the logger.

Tests use only temporary directories and a stub that intentionally draws from
Python/NumPy/Torch RNGs in every SDK operation. They compare tiny-model weights,
optimizer state, losses, metrics and final RNGs bit-exactly with tracking disabled,
and exercise actual grounding/reranker fits, coarse batch resume and fitted evidence events. Native GPU telemetry and cloud delivery need independent host verification.


The Subject reader saves per-fold `history.json` with train/held-out role loss,
accuracy, gradients, attention-difference summaries and peak bytes, plus every
epoch's small weights and the resumable optimizer/RNG state. Its fitted-phase
provenance appears in the evidence journal. Reader optimization and E selection
use TRAIN only; reranker validation never runs reader fitting.
