# Training and running the proposed model

## Training schedule

The proposed model uses native FAFA person tokens, `crop_log_softmax` ownership,
partial one-to-one Hungarian assignment, `subject_mean` FDA pooling and linear
B/C/H scoring. The same body/head identity metric serves coarse retrieval and
fine assignment. The CLIP base weights are frozen. LoRA adapts query and value
projections in the last two text blocks with rank 8 and alpha 16.

The default schedule is 25 epochs. Grounding, identity, coarse ranking and
state warm up with text adaptation for the first four epochs. Warmup validation selects the matching base with the context coefficient
fixed at zero. Epoch 5 restores that base, copies its binding for target-side
reasoning and freezes the matching and text modules. The remaining epochs train
composition and context. Validation selects the final checkpoint among these
context epochs.

The adapter group uses `optimizer.text_lora_lr=0.0001`. The text token projection
uses `optimizer.text_lr=0.00001`. Both follow the model's cosine schedule. Set
`model.text_lora.enabled=false` to run the frozen-text control.

## Configure paths and execution

Run commands from the repository root. Edit
[configs/proposed.yaml](../configs/proposed.yaml) for the current machine:

| Setting | Purpose |
| --- | --- |
| `data.final_dir`, `data.image_root` | Final annotations and raw images |
| `data.*_cache` | Independent detection, scene, person-image and query caches |
| `person_encoder` | Isolated FAFA environment and extraction settings |
| `cache.supervision_cache` | Separate train annotation alignment |
| `output.dir` | Training and evaluation artifacts |

`--set key=value` overrides existing configuration keys. W&B can run offline
with `--set wandb.mode=offline`, or be disabled with `--set wandb.enabled=false`.
See [GPU performance](gpu_performance.md) for prefetch, cache budgets, diagnostics
and profiling. Timing fields in ranking artifacts distinguish cache/coarse,
fine-scoring and CPU calibration work.

## Single-GPU preparation

```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON=python3.11 bash scripts/setup.bash proposed
PYTHON=python3.11 bash scripts/setup.bash person-encoder
.venv-proposed/bin/python -m tools.run prepare --config configs/proposed.yaml
.venv-proposed/bin/python -m tools.run build-cache --config configs/proposed.yaml
```

Keep `runtime.deterministic=true`. Exact resume also checks source files,
configuration, training/validation fingerprints, feature caches and runtime.
Reproducibility requires the same software, hardware and cache inputs; changes
to those inputs should start a new run.

Cache construction reuses compatible outputs. After changing query text or
finalizing new samples, refresh the query cache with:

```bash
.venv-proposed/bin/python -m tools.run build-cache \
  --config configs/proposed.yaml --cache-stage fafa-query
```

This resolves the `native FAFA query missing/stale` preflight failure when
the image/detection features remain compatible. Reuse image features when only
the query text changes. Context training and fine mining need train query
features, and scheduled validation needs validation query features. Training
checks the joined cache indexes and encoder provenance.
See the [cache guide](detection_cache.md) for independent builds.

## Train and select a checkpoint

```bash
.venv-proposed/bin/python -m tools.run train --config configs/proposed.yaml
```

Training writes directly to `output.dir`. Use a fresh output directory for a
new run. Validation runs every `evaluation.every_epochs`, at the end of warmup,
and at the final epoch. The supplied cadence is every two epochs. During warmup
validation searches 8 coverage and 7 fine/coarse weights with context fixed at
zero. During context training it also searches 10 context weights. The first
triple `(0.045, 0.02375, 0.10625)` is the logged reference for that phase. Ties retain
the first triple in configured order. The checkpoint score averages overall and
macro-case Full-mAP. Calibration shares the selected coefficients with test via
`best.pt`, `selection.json` and `selected.yaml`. Training and mining read their
coefficients from the training configuration.

Set `evaluation.enabled=false` to train without validation. The result is
`last.pt`. To evaluate it on test, first retrieve validation scores and run
calibration to produce a `selected.yaml`. Reusing a selected YAML for fresh
training clears its previous checkpoint and validation fingerprints.

## Resume after interruption

Use the saved training configuration and the same output directory.

```bash
.venv-proposed/bin/python -m tools.run train \
  --config runs/proposed/config.yaml --resume
```

`--resume` loads `output.dir/last.pt`. An explicit checkpoint argument must
point to that same file. Checkpoints commit optimizer and scaler state, consumed
sampling state, RNG, batch position and validation progress. The source,
numerical settings, dataset, caches and runtime must match the interrupted run.
`checkpointing.every_steps` defaults to 50 consumed batches and can change on
resume. See the [feature contracts](feature_contracts.md) for which historical
checkpoints can still be retrieved.

## Sampling and training diagnostics

Mining refreshes at epochs 7, 11, 15, 19 and 23. A positive
`loss.context_rejection_weight` enables context rejection from epoch 7. The
supplied setting is 0.0. The 32-candidate sampler keeps
Full Positives, same-ID semantic negatives, mined wrong-ID negatives, a partial-ID
top-up and random fallback. All candidates in one query row are unique.

`train.sampling.partial_id_quota=6` applies from epoch 1 to queries requiring
at least two distinct IDs, including one-Subject GROUP queries. It includes
partial-ID images already drawn by mining, prioritizes missing-one-ID examples,
and reserves absent-Subject and missing-member diversity. Images containing all
required IDs plus extra people remain identity positives.

Mining reserves `semantic_top_quota=2` top eligible same-ID negatives and
draws the remaining mined slots from the ranked window. The configured
`semantic_context_quota=2` can replace random mined slots using raw H.
When active, wrong-ID rejection mining uses `rejection_mining_context_weight=0.005`.
Training scores use `b_train=0.025` and validation calibrates its own coefficient.
Mid-epoch resume restores saved pools and consumed generator state without
refreshing the current epoch's pools. `hard_negatives.json` records the pools
and mining coefficient.

| Counter in `history.jsonl` | Meaning |
| --- | --- |
| `train_candidate_partial_id` | All selected partial-ID images, including mined and random draws |
| `train_candidate_rejection_context` | Actual selections from the wrong-ID context slot |
| `train_candidate_semantic_context` | Actual same-ID context replacements |
| `train_candidate_semantic_context_used` | Replacements participating in a verified or recovered semantic pair |
| `train_fine_active_fraction` | Fraction of sampled query rows with predicted-route verified pairs |
| `train_fine_recovered_pairs`, `train_fine_recovered_queries` | Additional comparisons and query rows supported by verified correspondence recovery |
| `train_fine_effective_pairs`, `train_fine_effective_fraction` | Union of predicted and recovered comparisons used for semantic training |

These are epoch totals/fractions over sampled rows, including repeated draws.
Recovered query rows may already have predicted-route pairs. Recovery can add
pairs at zero predicted coverage, so the effective count can exceed
`fine_unfiltered_pairs`, which requires positive predicted coverage. The `_dual`
and `_relational` suffixes and W&B `epoch/fine_*` counters follow the same rules.

To locate losses of supervision, compare unfiltered same-ID pairs, correctly
owned pairs, pairs with verified members, and pairs with equal verified member
sets. Multi-head query-crop and target-match counters measure ambiguous evidence;
they are not assignment error rates. Correspondence recovery keeps target NMS
and uses only surviving, conservatively aligned train detections.

## Retrieve and evaluate

```bash
.venv-proposed/bin/python -m tools.run run \
  --config runs/proposed/selected.yaml --split val
.venv-proposed/bin/python -m tools.run run \
  --config runs/proposed/selected.yaml --split test
```

Test uses the validation-selected checkpoint and scoring contract. Changing data
or selected score settings invalidates the selection fingerprint and requires a
new validation selection.

## Saved scores, offline calibration and reports

Export already evaluated validation results without running inference:

```bash
.venv-proposed/bin/python tools/report.py --split val
```

The offline calibration grid in
[configs/calibration.yaml](../configs/calibration.yaml) matches the supplied
training grid. Set its `rankings` entries to complete validation artifacts:

```bash
.venv-proposed/bin/python -m tools.run calibrate --config configs/calibration.yaml
.venv-proposed/bin/python -m tools.run run \
  --config runs/proposed-calibration/selected.yaml --split test
```

Offline calibration reuses saved B/C/H and the fixed coarse shortlist on CPU.
It verifies split, checkpoint, scoring and validation provenance; an artifact
marked as a score/owner ablation cannot become an official selection. The
selected checkpoint must still be available for subsequent test retrieval.

Replay compatible saved coefficients without weights or feature caches:

```bash
.venv-proposed/bin/python -m rcr.proposed.replay \
  runs/proposed/selected/val/rankings.pt --output-dir runs/replayed/val
```

To measure the context contribution, keep the selected coverage and coarse
coefficients and replay the same split with a zero context coefficient:

```bash
.venv-proposed/bin/python -m rcr.proposed.replay \
  runs/proposed/selected/val/rankings.pt --context-weight 0 --output-dir runs/replayed/val-no-context
```

Use the selected test ranking for the final paired comparison. Both scores use
the same checkpoint, shortlist, assignments, FDA binding and coverage.

Compatible schema-4 and schema-5 `subject_mean` artifacts retain their original
provenance and assignments in replay. Changing an assignment, query, gallery
or shortlist requires fresh retrieval. See the [reporting guide](experiments.md).

## Artifacts

- `config.yaml` contains the effective training configuration.
- `best.pt` contains the validation-selected model, text projection and adapter weights.
- `last.pt` also records durable optimizer and training state for exact resume.
- `selected.yaml` binds the checkpoint hash, validation fingerprint and score settings.
- `selected/val/` contains selected validation rankings and metrics.
- `history.jsonl` records committed epoch metrics.
- `training_status.json` records the phase, next batch and completion status.
- `runtime.json` and `training_data.json` record runtime and supervision provenance.

Training and retrieval do not write to `dataset/data`.

## Seeds and reproducibility

Compare independent runs on the same physical GPU, driver, Python environment,
source revision, finalized data and completed caches. Keep seed, batch sizes,
AMP and CPU thread count fixed. Use a fresh output directory for each run.

The resume regression uses a small native CLIP model with LoRA, dropout,
CUDA AMP and prefetch. It resumes an interrupted run in a new process with
another hash seed and runs with pytest and randomly initialized CLIP weights.

```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv-proposed/bin/python -m pytest -q \
  'tests/test_training.py::test_resume_survives_a_new_process_and_hash_seed[cuda]'
```

To compare the full pipeline on prepared data, run the same settings twice.

```bash
(
set -e
for run in repeat-a repeat-b; do
  .venv-proposed/bin/python -m tools.run train --config configs/proposed.yaml \
    --set train.seed=0 runtime.deterministic=true wandb.enabled=false "output.dir=runs/$run"
done
cmp runs/repeat-a/history.jsonl runs/repeat-b/history.jsonl
.venv-proposed/bin/python - <<'PYTHON'
from pathlib import Path
import torch

def load_pair(filename):
    return [torch.load(Path("runs") / run / filename, map_location="cpu", weights_only=True)
            for run in ("repeat-a", "repeat-b")]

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
