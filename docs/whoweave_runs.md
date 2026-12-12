# Training and running WhoWeave

Use the canonical [config](../configs/whoweave.yaml) and one driver:

```bash
bash scripts/whoweave.bash train
bash scripts/whoweave.bash val
ALLOW_TEST=1 bash scripts/whoweave.bash test
bash scripts/whoweave.bash ablation <name|all>
```

`PYTHON` defaults to `.venv-whoweave/bin/python`; `CONFIG` defaults to
`configs/whoweave.yaml`. `RUNTIME_CONFIG` defaults to `configs/runtime/local.yaml`. It may point to an
external host override YAML; no server-specific config belongs in this repo.
`EXTRA` supplies whitespace-separated dotted overrides,
for example `EXTRA="wandb.mode=auto"`. [Tracking](whoweave_tracking.md) defaults to
online when credential presence is detected, offline otherwise, in group
`whoweave-main`. Local JSONL/CSV remain active in either mode or when disabled.
`pipeline.seeds: [0,7,21]` is the only
seed list. `pipeline.seed` is the execution selector, set through CLI `--seed s`.
The driver resolves all learned paths together under `pipeline.output_root`:

```text
runs/whoweave/seed-<s>/
  grounding/{full,fold-0,...,fold-4}/
  grounding/{reference-grounder.pt,reference-memberships.pt,selection.json,folds.json}
  coarse/{last.pt,best.pt,epoch-*.pt,selected.yaml,selection.json}
  evidence/{candidate-banks,condition-views.pt,scene-tokens.pt,...}
  rerank/main/{last.pt,seed-<s>.pt,epoch-*.pt,selection.json}
  rerank/<ablation>/...
  pipeline-lock.json
```

`train` prepares the pinned assets and shared frozen features, then completes
seed s's grounding → coarse → explicit TRAIN evidence fits → TRAIN/VAL evidence → reranker before moving to
the next seed. **Do not invoke train until feature building and training have
been approved.** This implementation task only ran synthetic CPU checks.

Grounding trains all five folds and full TRAIN for 15 epochs. Full-TRAIN VAL
selection at epochs 5/10/15 chooses the OOF epoch. Coarse trains 10 nominal
sampling epochs (440 updates), calibrates on TRAIN and validates at 3/7/10.
Reranker trains 20 epochs and selects on VAL at 5/10/15/20. See the
[method](whoweave_method.md) for exact metrics, tie rules and conversion.
No stage uses early stopping. No optimizer has a scheduler or warmup.

The neural checkpoints retain model/optimizer states, explicit null scheduler
and AMP scaler states (AMP scaling is unused), all RNG states and progress,
source/config/runtime signatures and upstream identities. Grounding and
reranker resume at completed epoch boundaries; an interrupted partial epoch is
replayed from its saved boundary. Coarse resumes at saved batch boundaries,
including sampler state and planned batches. The driver resumes compatible
completed or partial stages and refuses changed inputs. Do not overwrite output
paths. Checkpoints from previous artifact formats require retraining.

Individual stage examples:

```bash
$PY tools/run.py train-grounding --config "$CONFIG" --seed 0
$PY tools/run.py train-coarse --config "$CONFIG" --seed 0 --resume
$PY tools/run.py fit-evidence --config "$CONFIG" --seed 0
$PY tools/run.py build-evidence --config "$CONFIG" --seed 0
$PY tools/run.py train-reranker --config "$CONFIG" --seed 0
```

`val` evaluates each selected checkpoint with its own seed evidence and publishes
immutable results. `test` first checks that all three pipeline locks still match,
then predicts public TEST memberships without labels, extends TEST evidence with
the locked TRAIN basis, and evaluates selected models. No training or selection
happens in this flow. TEST labels enter only bank/evaluation metadata.
`ablation` retrains each of the 11 replacements for all three seeds using the
locked same-seed upstream evidence and the same 20-epoch selection protocol.
All 11 require training. Evaluate the main split first for paired deltas.

Evidence builders verify provenance and hashes before reuse and skip completed
parts/splits. Per-seed evidence is built serially; only one large scene-unit
memmap exists at a time. TEST does not replace retained TRAIN values. Keep
selection records, selected checkpoints, pipeline locks and last.pt for resume.
No snapshots are automatically pruned; see the static audit for safe archival
choices and disk estimates.

Prepared scene-image export and missing-image listing remain available through
`export-scene-inputs` and `build-evidence --part scene-tokens --list-missing-images`.
Pass `--seed s` so both use the same pipeline inventory. Prepared JPEGs must use
the configured 256-pixel letterbox and JPEG quality 95. Export and original-image
encoding are bit-identical only with the same Pillow/libjpeg decode runtime.

Run CPU tests and lint as listed in AGENTS.md. The immutable torch 2.5.1 golden
fixtures retain the historical two-bank mathematical regression in a test-only
adapter; production code only consumes one matching pipeline. No fixture bytes
or tolerances changed. Exact resume is tested on CPU with dropout and shuffling;
GPU determinism must still be verified on the pinned official runtime.

See [the static audit](whoweave_pipeline_audit.md) for leakage, hashes, validation
cost, disk usage, verification and remaining reproducibility limits.


Scientific configuration and runtime precedence: strict `configs/whoweave.yaml`
→ `configs/runtime/local.yaml` → optional `--runtime FILE` (driver:
`RUNTIME_CONFIG=FILE`) → dotted `--set` (`EXTRA`) → CLI seed/split selectors.
Runtime patches can only contain registered runtime fields. Effective internal
snapshots carry `_resolved: true` and are validated too; they are generated
records, not another scientific default source. Use the architecture declarations
for shared dimensions; all seed artifacts are derived in `seed_config`.

The scientific digest excludes runtime/derived fields. Provenance records the
full resolved config and runtime override values separately. Numerical runtime
is still bound independently: moving an image directory does not change the
scientific digest; changing CUDA, decoder or batch arithmetic is not claimed
numerically neutral. All encoding/retrieval/projection/normalization batch sizes
remain scientific. W&B settings and thread/device/path controls are runtime.

The populated official environment lock records both local source-file SHA-256s
from the owner-provided verified 2026-12-12 host snapshots. Production commands
refuse a null or mismatched lock; CPU tests explicitly monkeypatch the host check
for synthetic configurations. No test environment variable enables production
execution. Git provenance uses posix_spawn-compatible read-only subprocesses on
macOS/Linux and does not need an Objective-C fork-safety environment override.

See the [config audit](whoweave_pipeline_audit.md#canonical-config-and-fitted-phase-audit-2026-12-12)
and [163-row inventory](whoweave_config_inventory.md). Resolve its Owner decisions
needed before declaring the experiments locked. No official training was run.
