# Running the ablation study

Use [the registration](../configs/sigir_matrix.json) for method order, table
placement, labels, grounding variants, diagnostics and planned comparisons.
The [control guide](whoweave_controls.md) defines each intervention.

## Prerequisites

Run in a fresh source tree with the completed main campaign's original runtime
YAML, environment and absolute asset paths. Leave both output roots unchanged.
All three main seeds must already have selected pipelines, seed manifests,
immutable VAL and TEST results, and TEST evidence. Never run a seed or prepare
features to satisfy an ablation prerequisite. The queue refuses incomplete
inputs. Dry runs print the command plan without validating live artifacts.

`configs/main_source.json` records the frozen source tree. The provenance
check compares the protected paths and bytes against that inventory. A mismatch
returns the ordinary full-tree source digest and fails campaign verification.
A separate extension digest covers every allowed extension file, including
the registration and source inventory. It binds arm fits, published arm
bundles, diagnostics, the queue and the official lock. A changed extension
cannot resume an existing fit.

## Commands

From the deployed root with the original Python environment active, set
`RUNTIME_CONFIG` to the original absolute runtime YAML path.

```bash
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
python tools/sigir.py --runtime "$RUNTIME_CONFIG" --include-locked-test
python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute
# After explicit authorization for the locked TEST stage
ALLOW_TEST=1 python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute --include-locked-test
```

One worker acquires the queue lock. Each seed in order (0, 7, 21) completes
23 reranker fits and VAL evaluations, five grounding fits, standalone grounding
evaluation and an interim VAL report. The worker then runs selected-checkpoint
VAL diagnostics, the three-seed report and the matrix lock. The driver checks
the lock before the single TEST stage. It reuses main results and evidence,
scores the standalone grounders and reranker arms and publishes permitted
diagnostics separately. The TEST report reads the saved bundles. No paper
step updates a main checkpoint, membership, feature cache or result bundle.

Repeat the same execution command to resume. Check
`<output_root>/ablation-queue/{registered.json,status.json}`, stage logs,
completion records and `exposure.jsonl`. Read the existing
[exposure history](whoweave_test_history.md) before interpreting TEST results.

## Tables

After a seed finishes, reproduce its interim table with

```bash
python tools/sigir_report.py --config configs/whoweave.yaml --runtime "$RUNTIME_CONFIG" --split val --seed 0
```

Omit `--seed` for the complete three-seed table after diagnostics. Exports
under `<results_root>` use `paper-val-seed-S`, `paper-val` or `paper-test`
with Markdown, JSON and CSV extensions. Only the report stages aggregate
cohorts. Incomplete unrelated cohorts cannot block single-seed publication.


The validated-main controls are L1 (zero beta), H15 (joint beta), H18 (swap-only
beta gradient), H16 (own-view role term), appendix C2 (restored APSI position bias), L3 (no
swap loss), L5a (no pair branch), L5b (unary position), L5c (sentence-free
position), F1 (non-TRAIN full-refit views) and A4 (in-sample TRAIN refit views).
`without-position-bias` (formerly `without-position-logits`) is replaced by
`with-position-bias`, preserving C2 as an appendix restoration. Main now uses
text-only APSI and scalar beta on the mean of separately scaled role channels.
W-context ties apply to main and C1; C2 is a descriptive comparison. A4 no longer uses a fold mean on TRAIN.
The queue's reranker command prepares only the required local fitted replacement,
then runs the normal moments, 20-epoch reranker and role publication sequence.
The A1/B1/B3 interaction remains a comparison of the replaced components with
pair and role paths retained. Old whole-score M tie expectations were removed.

This source requires a fresh main campaign: historical `results/official/whoweave-main/`
predates the validated architecture. Keep roots/runtime fixed within the new
campaign; do not mix old results or resume old checkpoints under this inventory.
