# Training and running WhoWeave

Use the canonical [config](../configs/whoweave.yaml) and one driver:

```bash
bash scripts/whoweave.bash train
bash scripts/whoweave.bash val
bash scripts/whoweave.bash ablation <name|all|priority>
bash scripts/whoweave.bash grounding-ablation <name|all>
bash scripts/whoweave.bash lock
# Only after explicit authorization for the locked final evaluation:
ALLOW_TEST=1 bash scripts/whoweave.bash test
```

`PYTHON` defaults to `.venv-whoweave/bin/python`; `CONFIG` defaults to
`configs/whoweave.yaml`. `RUNTIME_CONFIG` defaults to `configs/runtime/local.yaml`. It may point to an
external host override YAML; no server-specific config belongs in this repo.
`EXTRA` supplies whitespace-separated dotted overrides,
for example `EXTRA="wandb.enabled=true wandb.mode=online"` only after an explicit
runtime opt-in. [Tracking](whoweave_tracking.md) defaults to disabled even with credentials. Local JSONL/CSV remain active in either mode or when disabled.
`pipeline.seeds: [0,7,21]` is the only
seed list. `pipeline.seed` is the execution selector, set through CLI `--seed s`.
The driver resolves all learned paths together under `pipeline.output_root`:

```text
runs/official/whoweave-sentence-v1/seed-<s>/
  grounding/{full,fold-0,...,fold-4}/
  grounding/{reference-grounder.pt,reference-memberships.pt,selection.json,folds.json}
  coarse/{last.pt,best.pt,epoch-*.pt,selected.yaml,selection.json}
  evidence/{candidate-banks,condition-sentences.pt,condition-sentence-index.json,scene-tokens.pt,...}
  rerank/main/{last.pt,seed-<s>.pt,epoch-*.pt,selection.json}
  rerank/<ablation>/...
  pipeline-lock.json
```

`train` prepares the pinned assets and shared frozen features, then completes
seed s's grounding → coarse → explicit TRAIN evidence fits → TRAIN/VAL evidence → reranker before moving to
the next seed. **Do not invoke train until feature building and training have
been approved.**

Grounding trains all five folds and full TRAIN for 15 epochs. Full-TRAIN VAL
selection at epochs 5/10/15 chooses the OOF epoch. Coarse trains 10 nominal
sampling epochs (440 updates at the audited identity counts) and selects the highest VAL CandidateRecall@K at 3/7/10, breaking ties by earliest epoch.
Reranker trains 20 epochs and selects on VAL at 5/10/15/20. See the
[method](whoweave_method.md) for exact metrics, tie rules and conversion.
No stage uses early stopping. No optimizer has a scheduler or warmup.

For a single seed with compatible frozen features, grounding, and a newly
VAL-selected coarse checkpoint in a fresh runtime root, run the stages below
from the repository root. Set `RUNTIME_CONFIG` to your runtime YAML override with fresh output paths.

```bash
run_stage() {
  PYTHONPATH=src:. .venv-whoweave/bin/python tools/run.py "$1" \
    --config configs/whoweave.yaml --runtime "$RUNTIME_CONFIG" --seed 0 "${@:2}"
}
run_stage fit-evidence
run_stage build-evidence --part all --set 'evidence.splits=[train,val]'
run_stage train-reranker --set ablation=null
```

`fit-evidence` builds the TRAIN bank, encodes shared sentences and fits U.
`build-evidence` retains compatible splits and completes TRAIN/VAL.
For the bank alone use `run_stage build-evidence --part candidate-bank` after
the identity phase exists. `train-reranker` fits or verifies TRAIN normalization
before optimization. New artifacts bind the selected coarse SHA and current
source/config. Never relabel a previous `selected.yaml` or overwrite old runs.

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
immutable results. After all required ablations complete TRAIN/VAL, `lock` binds
main and every registered non-exploratory variant for all three seeds. `test`
checks the complete official manifest, extends public frozen features, predicts
TEST membership, builds separate label-free TEST evidence and evaluates every
locked method. TEST labels are decoded only by the evaluator after scoring and
a fresh manifest check. No training, normalization or selection occurs here.
See [Python guards and data boundaries](whoweave_test_boundary.md) and
[prior TEST exposure](whoweave_test_history.md).
`ablation` retrains each of the 15 registered replacements for all three seeds
with the same 20-epoch selection protocol. Reranker-only arms share same-seed
upstream inputs, shared sentences and U. Evaluate the main split first for paired deltas.

Evidence builders verify provenance and hashes before reuse and skip completed
parts/splits. Per-seed evidence is built serially; only one large scene-unit
memmap exists at a time. TEST evidence uses separate paths and does not rewrite TRAIN/VAL files. Keep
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
and [configuration inventory](whoweave_config_inventory.md). Resolve its Owner decisions
needed before declaring the experiments locked. No official training was run.

Control scopes and VAL-only probes are documented in [B/C controls](whoweave_bc_controls.md). Historical VAL runs have separate provenance.

For synthetic reproduction, offline installation, saved table rebuilding and
prediction re-evaluation, see [reproduction](whoweave_reproduction.md).
These write separate reproduction outputs and never start a real TEST run.
