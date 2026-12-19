# Training and running WhoWeave

Configure `configs/whoweave.yaml` and a runtime YAML, then use the driver:

```bash
ALLOW_TEST=1 bash scripts/whoweave.bash seed 0
ALLOW_TEST=1 bash scripts/whoweave.bash seed 7
ALLOW_TEST=1 bash scripts/whoweave.bash seed 21
bash scripts/whoweave.bash seeds-report
```

`seed` runs one complete main-only chain: frozen feature verification/build,
grounding, coarse, fitted evidence, TRAIN/VAL evidence, Subject reader, position reader, reranker, role-term calibration,
VAL, main-only seed lock, then TEST. It never fits ablations. Before the first
seed, `register-seed` pins the campaign source, scientific config and runtime.
Every seed/resume must match it. All seeds use the configured `[0,7,21]` list;
execution order does not change folding or initialization. `ALLOW_TEST=1` is
required for the TEST part; without it the seed stops after TRAIN/VAL locking.
The driver sets the TEST gate only after that lock. A verified lock precedes
public TEST feature/evidence construction and evaluator label access. No fit or
selection operation is allowed while the TEST gate is active.

`PYTHON` defaults to `.venv-whoweave/bin/python`; `CONFIG` to
`configs/whoweave.yaml`; `RUNTIME_CONFIG` to `configs/runtime/local.yaml`.
`EXTRA` contains whitespace-separated dotted overrides. Keep scientific settings
fixed across all three seeds. Runtime paths select the data/assets and output
disk; `pipeline.output_root` and `pipeline.results_root` can point to another
volume. Locked official roots retain the `official` namespace and must be
separate rather than nested. Plan approximately 2.7 GB per seed plus shared caches and reader epoch
snapshots (about 30 MB per seed at rank 32); actual disk usage depends on inputs.

Set the four `data.*_cache` paths to existing frozen feature directories and
`runtime.shared_features_read_only: true` to verify coverage and reuse them
without writes. Set `supervision.cache_path` to the complete existing TRAIN
alignment when using this mode. Incomplete/mismatched inputs fail closed.
Missing public TEST features are built in a separate output-root directory after
the lock, leaving source caches read-only. HF assets use `runtime.hf_home` and
the pinned revisions. Check environment compatibility before running.

```text
<output_root>/
  campaign.json
  main-manifest-seed-<s>.json
  seed-<s>/
    grounding/{full,fold-0,...,fold-4}/
    grounding/{reference-grounder.pt,reference-memberships.pt,selection.json,folds.json}
    coarse/{last.pt,best.pt,epoch-*.pt,selected.yaml,selection.json}
    evidence/{candidate-banks,condition-sentences.pt,scene-tokens.pt,...}
    role-reader/{inner-0,...,inner-4}/
    role-reader/selection.json
    fitted/{grounding,identity,pretrained,scene-basis,role-reader,position-reader}.{pt,json}
    rerank/main/{normalization.pt,normalization.json,role-term.pt,role-term.json,last.pt,seed-<s>.pt,selection.json,...}
    pipeline-lock.json
```

Both grounder and reader use `common/crossfit.py:crossfit_folds`: five connected
components partitions over Subject identities and reference/all-positive albums,
with image disjointness asserted. Components are greedily balanced by query
count, independent of the seed. TRAIN gallery partitioning and album bootstrap
are separate and unchanged.

Grounding completes 15 epochs and selects 5/10/15 on VAL aligned-subject mean F1;
its fold models predict at that selected epoch. Coarse completes 10 sampling
epochs and selects 3/7/10 by VAL CandidateRecall@K. The reader completes 30 epochs
per fold and saves each epoch's small weights and held-out TRAIN role loss.
One common E minimizes pair-weighted mean held-out loss, earliest tie. Those
exact epoch-E weights supply OOF TRAIN views; VAL/TEST use the arithmetic mean
of the five selected role readers (F1). The position reader separately fits five
40-epoch TRAIN folds and an E-epoch full-TRAIN inference state. No VAL label enters E or the views. Reranker moments use TRAIN views;
its 20 epochs select 5/10/15/20 by unrounded mean(Full, Macro), earliest tie.
Completed position fits are reused; unpublished interrupted position fits restart. Other stages resume epoch snapshots; there is no early stopping, scheduler or warmup.

A direct single-seed sequence uses:

```bash
run_stage() {
  "$PYTHON" tools/run.py "$1" --config "$CONFIG" --runtime "$RUNTIME_CONFIG" --seed 0 "${@:2}"
}
run_stage train-grounding --set 'grounding.predict_splits=[val]'
run_stage train-coarse --resume
run_stage fit-evidence
run_stage build-evidence --set 'evidence.splits=[train,val]'
run_stage train-role-reader
run_stage train-position-reader
run_stage train-reranker --set ablation=null
run_stage train-role-term --set ablation=null
run_stage evaluate-reranker --split val --set ablation=null
```

## Extending a completed main campaign

Use [the ablation queue](sigir_matrix.md) with the original runtime file and
existing campaign paths. Each reranker reuses its seed's upstream artifacts.
Standalone grounding controls stop at grounding. Complete all VAL diagnostics
and the paper report before the matrix lock. A main-only seed lock cannot
authorize an arm. The TEST driver reuses existing main results and evidence.

```bash
python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute
# Only after separate TEST authorization
ALLOW_TEST=1 python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute --include-locked-test
```

To run arms on VAL only, `ablation <name|all>` and
`grounding-ablation <name|all>` remain available on the driver.

Published main results are `<results_root>/<val|test>/seed-<s>/` with immutable
`metrics.json`, `per-query.npz` and `manifest.json`. VAL metrics include T/M swap
records and accuracies by role-only/edited case, with missing-member coverage.
`seeds-report` requires all three main VAL and TEST bundles and rebuilds the
existing summary Markdown/CSV/JSON (mean ± sample SD, ddof=1), without requiring
ablation bundles. Configuration/source/cohort/checkpoint mismatches are refused.

The fixed-checkpoint pair probe is TRAIN/VAL only:

```bash
python tools/probes.py --config configs/whoweave.yaml --kind condition-swaps --split val --output /path/to/fresh/probes
```

Use `--split train` for TRAIN pairs. These probes never fit a model or open TEST.
See [the method](whoweave_method.md), [protocol](benchmark_protocol.md),
[TEST boundary](whoweave_test_boundary.md) and [results](whoweave_results.md) for their contracts.


Examples for the new registered controls (same completed main prerequisites):

```bash
bash scripts/whoweave.bash ablation without-role-term
bash scripts/whoweave.bash ablation swap-gradient-role-coefficient
bash scripts/whoweave.bash ablation with-position-bias
bash scripts/whoweave.bash ablation unary-position
bash scripts/whoweave.bash ablation refit-views
bash scripts/whoweave.bash ablation without-cross-fitting
bash scripts/whoweave.bash ablation all
```

`train-reranker --set ablation=<arm>` prepares a required local fitted replacement
before moments and training. Refit arms share one full-TRAIN role fit per seed;
position controls fit local five-fold artifacts. A direct
`run_stage train-position-reader --set ablation=sentence-free-position` may
prepare that local phase explicitly. Run `train-role-term` after each arm's
reranker, including zero/joint-beta arms (publication only for those coefficients).
No new TEST authorization path is introduced. The current published main results
predate this architecture and must be regenerated under the new source inventory.

The additional main fixture was generated with the local torch 2.5.1 base
environment, retaining the historical archive. To generate it in a fresh checkout
without an existing validated-main fixture, use the existing golden tooling:

```bash
PYTHONPATH=src:tests:. python -c 'from golden_runtime import generate_validated_main; generate_validated_main()'
```

It writes `tests/data/rerank_validated_main.{pt,runtime.json}` and refuses another
torch version. CPU regression tests check the fixture; exact-runtime replay is byte-identical,
with portable frozen-input checks under other runtimes.
