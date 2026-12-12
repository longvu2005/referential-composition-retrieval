# WhoWeave tracking

Tracking is runtime-only. `configs/runtime/local.yaml` declares exactly
`wandb.{enabled,project,group,mode,log_every_steps}`; unknown keys are refused.
The group is `whoweave-main`. Modes are `auto`, `online`, `offline`, `disabled`.
Tracking overrides never change the scientific config digest. The resolved
config/digest, seed, phase, source digest and upstream provenance are recorded
separately. The pinned W&B package version is unchanged.

`auto` checks credential presence in the environment or netrc for the configured
W&B host, without displaying, storing or returning credentials. It uses online
when credentials are present, offline otherwise. This check runs on the machine
that executes a phase; it does not log in or contact another machine. No server
authentication was inspected during this local implementation. The local ops
template `/Volumes/T9/whoweave-gpu5-setup/server.env` should use `wandb.mode=auto`.
Its external edit was blocked by the sandbox approval system (`approval request
failed`); the template still contains `offline`. The exact one-line patch is
`/private/tmp/claude-501/s/225354281020/scratchpad/whoweave-server-env-auto.patch`.
Deployment and training remain separate approval steps.

## Runs and metrics

All runs share `whoweave-main`. Ablations keep this group and add
`ablation=<name>` as a tag and config field, making comparisons across the same
seed straightforward. They have their own reranker output and tracking journal.

| Name | job_type / phase | Recorded values |
| --- | --- | --- |
| `seed-S/grounding` | `grounding` | `full/*` and `fold-K/*`: actual total loss, membership CE, count NLL, within-set contrast; full-model VAL membership macro-F1 and eligible/total query counts; full-model selection only; OOF report, fold and input hashes |
| `seed-S/coarse` | `coarse` | Identity loss and body/head contrastive terms; TRAIN calibration time, sample sizes and fitted statistic summaries; all existing milestone VAL overall/case metrics and ID-filtered Full-mAP; CandidateRecall@500 and Full-mAP selection values |
| `seed-S/evidence` | `evidence` | Ownership updates: actual total, listwise, binding and weighted binding loss; preparation/fit/update time, group/row/text counts; fitted ownership/head/scale summaries; scene-basis time, image count, rank and retained energy; pretrained constants and artifact sizes/SHAs |
| `seed-S/rerank[/ABLATION]` | `rerank` | Listwise/total loss; APSI crop and scene shares, kappa/text scale; TRAIN normalization time, counts, moment summaries and SHA; all milestone VAL metrics; unrounded mean of Full/Macro Full-mAP selection value |
| `evaluation/val`, `evaluation/test` | `evaluation` | Saved aggregator rows: per-seed metrics, Mean and sample Std (`ddof=1`, n=3), base references and ablation rows; summary SHA, manifest hashes and selection records |

The evidence run combines ownership optimization and the associated closed-form
fits so that sizes, timings and hashes have one useful seed-level home. Calibration
statistics belong to coarse; normalization belongs to rerank. There are no extra
runs for each statistic or grounding fold. Fold namespaces keep OOF learning
curves distinct while retaining the full-TRAIN selection decision in one run.

Neural phases also record LR for **every** optimizer group, gradient norm,
training/validation seconds, CUDA allocated/reserved/peak bytes and utilization
when Torch/NVML supports it. CPU or missing telemetry providers simply omit GPU
values. Ownership has an `update` axis because its existing budget is in updates;
no artificial epochs or changed budget are introduced. Other fitting curves use
`epoch` (grounding has `full/epoch` and `fold-K/epoch`); diagnostics use independent
`step/update` or `step/fold-K/update` axes and `wandb.log_every_steps`.

Retrieval VAL metrics include Full-mAP, Macro Full-mAP, INDIVIDUAL/GROUP/DUAL/
RELATIONAL Full-mAP, ID-mAP, ID-filtered Full-mAP, and Full/ID R@1/5/10. Coarse
also records its existing candidate recall/success metrics and case diagnostics.
R@K means at least one positive in the top K, as in the evaluator. Grounding
only has membership validation; retrieval metrics require the downstream model.
Grounding and coarse metrics retain their evaluator's fractions; reranker and
aggregated metrics retain percentage points. No extra validation, binding probes,
checkpoint milestones, model forwards, selection rules or optimizer steps are
added. New ID diagnostics are reductions over the rankings already evaluated.

Selections record `best_epoch`, best checkpoint path/SHA and `selection_table`
(a W&B Table, with snapshot paths/SHAs). Provenance includes config/source,
dataset/splits/folds, frozen inputs, fitted phases, memberships and upstream
checkpoint/evidence hashes. Tables and summaries also remain in the local journal.

## Local truth and resume

Every phase writes `tracking/{state.json,config.json,scalars.jsonl,scalars.csv}`
under its run directory, even with W&B disabled or missing. CSV is a long-form
projection (`event,metric,value`) and is repaired from JSONL at startup. Immutable
result bundles and aggregator `summary.{json,csv,md}` remain the result source of
truth. Evaluation tracking reads `summary.json` after aggregation; it does not
calculate metrics or seed statistics again.

The journal persists the run ID, delivered-event cursor and per-namespace epoch/
step cursors. Neural checkpoints/coarse progress and ownership update checkpoints
retain the same registration. Restarts pass the original ID and `resume="must"`;
changing the project/identity or losing the original journal is refused. Grounding
and reranker still replay a partial epoch from its saved optimizer boundary;
journal event keys skip already-recorded steps/epochs during that replay. Ownership
now retains its optimizer, sampler and all RNG states at update boundaries.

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
does not expose the old `--append` option. Sync earlier offline segments before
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
and exercise actual grounding/reranker fits, coarse batch resume and ownership
update resume. Native GPU telemetry and cloud delivery need the separately approved
host execution; no official feature build or training was started here.

## Implementation inventory

```text
configs/runtime/local.yaml
docs/whoweave_config_inventory.md
docs/whoweave_runs.md
docs/whoweave_tracking.md
src/rcr/common/config.py
src/rcr/common/config_schema.json
src/rcr/common/tracking.py
src/rcr/evaluation/evaluate.py
src/rcr/whoweave/coarse/identity.py
src/rcr/whoweave/coarse/selection.py
src/rcr/whoweave/coarse/train.py
src/rcr/whoweave/coarse/training_run.py
src/rcr/whoweave/evidence/ownership.py
src/rcr/whoweave/evidence/scene_tokens.py
src/rcr/whoweave/fitted.py
src/rcr/whoweave/grounding/model.py
src/rcr/whoweave/grounding/train.py
src/rcr/whoweave/rerank/evaluate.py
src/rcr/whoweave/rerank/metrics.py
src/rcr/whoweave/rerank/results.py
src/rcr/whoweave/rerank/train.py
tests/conftest.py
tests/test_coarse.py
tests/test_tracking.py
tests/test_whoweave.py
```

The prepared external local ops patch changes only `wandb.mode=offline` to
`wandb.mode=auto` in `/Volumes/T9/whoweave-gpu5-setup/server.env`; applying it remains
blocked by the failed sandbox approval request. Scientific YAML,
package pins, golden fixture bytes/tolerances and the frozen data area are not
edited by this task. The test fixture change in `test_whoweave.py` only redirects
its runtime output root to temporary storage. A suite-wide guard refuses tracking
writes outside each test's temporary directory, and the SDK is stubbed by default.

## Verification (2026-12-12)

- Requested Mac torch **2.5.1** interpreter, TMPDIR/PYTHONPATH and pytest flags:
  **254 passed, 3 skipped in 138.44 s**. An explicit `--basetemp` under the supplied
  TMPDIR keeps this task's artifacts identifiable for cleanup. Skips are two
  missing-transformers workflows and the existing opt-in CUDA test.
- Golden fixture hashes and byte-exact default/ablation comparisons pass unchanged.
  Tracking tests cover disabled/offline-stub trajectory equality, actual grounding
  and reranker loss/metric logging, coarse and ownership resume, torn journal/CSV
  recovery, retained IDs, duplicate suppression, safe authentication presence checks,
  local logging after SDK failure, and completed-checkpoint selection recovery with
  validation forbidden. The synthetic three-seed flow also passes.
- Ruff lint passes; formatting: **115 files**; driver shell syntax passes;
  root plus all subcommands: **16/16 CLI help checks**.
- No official feature construction, training, server connection, credential write
  or package-version change. Native cloud transport and GPU telemetry/replay were
  not exercised. All tracking tests use a stub and temporary output directories.
