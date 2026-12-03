# Training and running the proposed model

## Training schedule

The proposed model uses native FAFA person tokens, per-crop categorical Subject ownership,
partial one-to-one Hungarian assignment, `subject_mean` FDA pooling and linear
B/C/H scoring. The same body/head identity metric serves coarse retrieval and
fine assignment. The CLIP base weights are frozen. Configure its text adapters
with `model.text_lora`. See the [method guide](proposed_method.md#features).

`train.epochs` sets the run length. With context enabled, the
`train.context_warmup_epochs` warmup trains grounding, identity, coarse ranking
and state with text adaptation. Warmup validation selects the matching base
with the context coefficient and crop acceptance threshold set to zero to
reproduce the warmup selection protocol. The first context epoch restores
that base when available, copies its binding for target-side reasoning and
freezes the matching and text modules. The remaining epochs train composition
and context. Validation selects the final checkpoint among those context epochs.
Context training, fine mining, and retrieval apply `retrieval.tau_bg` as the
crop acceptance threshold. The main config uses −2. Ownership weights use
the zero-background softmax from training.

`optimizer.text_lora_lr` sets the adapter learning rate and `optimizer.text_lr`
sets the text token projection learning rate. Both follow the model's cosine
schedule. Set `model.text_lora.enabled=false` to train with a frozen CLIP tower
and a trainable token projection.

## Configure paths and execution

Run commands from the repository root. Set `CONFIG` to the experiment YAML.
The repository provides [configs/proposed.yaml](../configs/proposed.yaml).

```bash
CONFIG=configs/proposed.yaml
```

| Setting | Purpose |
| --- | --- |
| `data.final_dir`, `data.image_root` | Final annotations and raw images |
| `data.detection_cache`, `data.scene_cache`, `data.fafa_image_cache`, `data.fafa_query_cache` | Independent feature directories |
| `person_encoder` | Isolated FAFA environment and extraction settings |
| `cache.supervision_cache` | Separate train annotation alignment |
| `runtime.device`, `runtime.deterministic`, `train.amp` | Device and numerical runtime |
| `output.dir` | Training and evaluation artifacts |

`--set key=value` overrides keys present in the YAML. Configure W&B logging in
`wandb.enabled` and `wandb.mode`. Set `RUN_DIR` to the effective `output.dir`
when using commands that read a run's artifacts. See
[GPU performance](gpu_performance.md) for batch sizes, prefetch, cache budgets
and profiling.

## Prepare environments and features

```bash
bash scripts/setup.bash proposed
bash scripts/setup.bash person-encoder
.venv-proposed/bin/python -m tools.run prepare --config "$CONFIG"
.venv-proposed/bin/python -m tools.run build-cache --config "$CONFIG"
```

On CUDA, use `CUDA_VISIBLE_DEVICES` to choose which GPUs the process sees.
The runtime configures the cuBLAS workspace when determinism is enabled.

Cache construction reuses compatible outputs. After query edits, refresh the
query cache when the image and detection inputs are still compatible.

```bash
.venv-proposed/bin/python -m tools.run build-cache \
  --config "$CONFIG" --cache-stage fafa-query
```

Context training and fine mining need train query features. Scheduled validation
needs validation query features. Training checks the joined cache indexes and
encoder provenance.
See the [cache guide](detection_cache.md) for independent builds.

## Train and select a checkpoint

```bash
.venv-proposed/bin/python -m tools.run train --config "$CONFIG"
```

Training writes directly to `output.dir`. Use a fresh output directory for a
new run. Validation runs every `evaluation.every_epochs`, at the end of warmup
and at the final epoch. It uses the coverage, context and fine/coarse grids in
`evaluation.calibration`, with the context coefficient set to zero during
warmup. The first candidate in grid order serves as the logged reference and
wins ties. Calibration publishes the selected coefficients for test in
`selected.yaml`. See the [benchmark protocol](benchmark_protocol.md#split-and-leakage-policy).

For a run with `evaluation.enabled` disabled, the saved `config.yaml` points
to `last.pt`. Retrieve validation scores from that configuration and use
[offline calibration](#saved-scores-offline-calibration-and-reports) to create
the `selected.yaml` needed for test.

```bash
.venv-proposed/bin/python -m tools.run retrieve \
  --config "$RUN_DIR/config.yaml" --split val
```

### Reuse a trained matching base

To compare target context blocks, start a new run from a v11 or v12 body/head
checkpoint. An earlier context epoch's `best.pt` also contains its frozen
matching base. Use the same visual caches and text backbone.

```bash
.venv-proposed/bin/python -m tools.run train --config configs/proposed.yaml \
  --warmup-base runs/proposed/best.pt --set output.dir=runs/target-binding
```

The new run imports grounding, visual/person projections, identity and global
state heads, the binding scale and the trained text encoder state. It starts at
`train.context_warmup_epochs + 1` on the configured schedule. The target binding
starts as a clone of the imported query binding. Composition, the target builder,
pair reasoning and optimizer start fresh. Mining and calibration use the current
configuration. Checkpoints and `runtime.json` record the source SHA-256.
Resume this new run with its own `last.pt`. Training without `--warmup-base`
continues to run the full warmup.

## Resume after interruption

Use the saved training configuration and the same output directory.

```bash
.venv-proposed/bin/python -m tools.run train --config "$RUN_DIR/config.yaml" --resume
```

`--resume` loads `output.dir/last.pt`. An explicit checkpoint argument must
point to that same file. Checkpoints commit optimizer and scaler state, consumed
sampling state, RNG, batch position and validation progress. The source,
numerical settings, dataset, caches and runtime must match the interrupted run.
`checkpointing.every_steps` sets the cadence in consumed batches and can change
on resume. See the [feature contracts](feature_contracts.md) for which historical
checkpoints can still be retrieved.

## Sampling and training diagnostics

Warmup samples Full Positives, random same-ID candidates up to
`train.sampling.identity_fraction`, annotated partial-ID candidates up to
`train.sampling.partial_id_quota`, and random remaining images. When the
context phase starts, the miner scores the eligible train images once with the
matching base. The canonical export's Full Positive review covers the same-ID
gallery of each query. Set `data.positive_catalog` when the review covered a
restricted candidate set. Training matches those catalog tasks to the final
queries and intersects their candidates with the same-ID pool.

`train.sampling.positives_per_query` caps the number of positives. During
context training the sampler draws one same-ID negative per positive with
coverage, allowing one redraw when the base ranks the initial negative below
that positive. Set `train.sampling.semantic_redraw=false` for the matched
uniform ablation. Both settings draw the same positives and rejection images
with the same seed. The context-only phase caps each row at two images per
configured positive and one extra image when rejection is active, bounded by
`train.candidates`. A negative drawn for multiple positives appears once in
the row. Random fillers give rows in the same batch a common width.

When `loss.context_rejection_weight` is positive, rejection starts during the
context phase after `train.sampling.warmup_epochs`. The sampler draws one
wrong-ID image per query from the saved coarse `train.sampling.rejection_top_m`
shortlist. `train.mining_batch_size` controls how many queries the miner
encodes at once. The sampler reuses `hard_negatives.json` throughout the
context phase. Keep this file with `last.pt` for resume. Its SHA-256 and the
consumed generator state are recorded in the checkpoint.

| Counter in `history.jsonl` | Meaning |
| --- | --- |
| `train_candidate_semantic_pairs` | Drawn Full Positive / same-ID negative pairs |
| `train_candidate_semantic_base_violations` | Drawn pairs in which the cached base scores the negative at least as high as the positive |
| `train_candidate_identity_hard` | Wrong-ID images drawn from the fixed coarse shortlist |
| `train_candidate_partial_id` | Partial-ID images sampled during base training |
| `train_fine_effective_pairs` | Drawn semantic pairs with positive live predicted coverage on both images |
| `train_fine_effective_queries`, `train_fine_effective_fraction` | Count and fraction of sampled query rows with at least one such pair |

Epoch totals include repeated query draws. Case-specific counters such as
`train_fine_effective_pairs_relational` use the same eligibility rule.

## Retrieve and evaluate

```bash
.venv-proposed/bin/python -m tools.run run \
  --config "$RUN_DIR/selected.yaml" --split val
.venv-proposed/bin/python -m tools.run run \
  --config "$RUN_DIR/selected.yaml" --split test
```

Test uses the validation-selected checkpoint and scoring contract. Changing data
or selected score settings invalidates the selection fingerprint and requires a
new validation selection.

## Saved scores, offline calibration and reports

Export saved metrics by passing the corresponding split and result directory.

```bash
.venv-proposed/bin/python tools/report.py --split val --run "proposed=$RUN_DIR/selected/val"
```

Set `rankings` in the calibration YAML to complete validation artifacts from
one checkpoint. Configure the coefficient grids, `selection_metric` and a
separate `output_dir` for the calibration results. In the commands below,
`CALIBRATION_DIR` is that `output_dir`.
`configs/calibration.yaml` is a template for this step.

```bash
CALIBRATION_CONFIG=configs/calibration.yaml
.venv-proposed/bin/python -m tools.run calibrate --config "$CALIBRATION_CONFIG"
.venv-proposed/bin/python -m tools.run run \
  --config "$CALIBRATION_DIR/selected.yaml" --split test
```

Offline calibration reuses saved B/C/H and the fixed coarse shortlist on CPU.
It verifies split, checkpoint, scoring and validation provenance and requires
official validation artifacts. Subsequent test retrieval needs the selected
checkpoint.

Replay compatible scores on CPU. Set `RANKINGS` to the saved `rankings.pt`
and `REPLAY_DIR` to a separate directory for the result.

```bash
.venv-proposed/bin/python -m rcr.proposed.replay \
  "$RANKINGS" --output-dir "$REPLAY_DIR"
```

For a context ablation, replay the same artifact with `--context-weight 0` and
a separate destination.

```bash
.venv-proposed/bin/python -m rcr.proposed.replay \
  "$RANKINGS" --context-weight 0 --output-dir "${REPLAY_DIR}-no-context"
```

Use the selected test ranking for the final paired comparison. Both scores use
the same checkpoint, shortlist, assignments, FDA binding and coverage.

Compatible schema-4 and schema-5 `subject_mean` artifacts retain their original
provenance and assignments in replay. Changing an assignment, query, gallery
or shortlist requires fresh retrieval. See the [reporting guide](experiments.md).

## Artifacts

- `config.yaml` contains the effective training configuration.
- `best.pt` contains the validation-selected model, text projection and adapter weights.
- `last.pt` records durable optimizer and training state for exact resume.
- `hard_negatives.json` holds the context phase's train scores and rejection pools.
- `selected.yaml` binds the checkpoint hash, validation fingerprint and score settings.
- `selected/val/` contains selected validation rankings and metrics.
- `history.jsonl` records committed epoch metrics.
- `training_status.json` records the phase, next batch and completion status.
- `runtime.json` and `training_data.json` record runtime and supervision provenance.

Training and retrieval do not write to `dataset/data`.

## Seeds and reproducibility

Compare independent runs on the same physical GPU, driver, Python environment,
source revision, finalized data and completed caches. Use the same
`train.seed`, batch sizes, AMP setting and CPU thread count, and enable
`runtime.deterministic`. Give each run a fresh output directory.

The resume regression uses a small native CLIP model with LoRA, dropout,
CUDA AMP and prefetch. It resumes an interrupted run in a new process with
another hash seed and runs with pytest and randomly initialized CLIP weights.

```bash
.venv-proposed/bin/python -m pytest -q \
  tests/test_training.py::test_resume_survives_a_new_process_and_hash_seed
```

For a full-pipeline comparison, use a `CONFIG` with validation enabled and set
`REPEAT_ROOT` to a fresh directory for both runs.

```bash
(
  set -euo pipefail
  for run in repeat-a repeat-b; do
    .venv-proposed/bin/python -m tools.run train --config "$CONFIG" \
      --set "output.dir=$REPEAT_ROOT/$run"
  done
  cmp "$REPEAT_ROOT/repeat-a/history.jsonl" "$REPEAT_ROOT/repeat-b/history.jsonl"
  .venv-proposed/bin/python - "$REPEAT_ROOT" <<'PYTHON'
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1])


def load_pair(filename):
    return [
        torch.load(root / run / filename, map_location="cpu", weights_only=True)
        for run in ("repeat-a", "repeat-b")
    ]


def weights(checkpoint):
    text = checkpoint["text_encoder"]
    return checkpoint["model"], text["projection"], text.get("lora", {}).get("weights", {})


for filename in ("last.pt", "best.pt"):
    left, right = load_pair(filename)
    torch.testing.assert_close(weights(left), weights(right), rtol=0, atol=0)
left, right = load_pair("selected/val/rankings.pt")
for key in ("sample_ids", "gallery_ids"):
    assert left[key] == right[key], key
for key, value in left.items():
    if isinstance(value, torch.Tensor):
        torch.testing.assert_close(value, right[key], rtol=0, atol=0, msg=key)
print("Model weights, text state, selected scores and rankings match exactly.")
PYTHON
)
```
