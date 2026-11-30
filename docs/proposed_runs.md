# Training and running the proposed model

## One architecture, two training stages

The main architecture is `fafa-aligned-pair-cls-v7`. It uses native FAFA person
tokens, `crop_log_softmax` ownership, partial one-to-one Hungarian matching,
`subject_mean` FDA pooling and linear B/C/H scoring. Coarse identity and fine
matching have separate normalized linear heads with the same dimensions.

Fresh training uses two successive stages:

1. **Base:** the existing grounding, identity, coarse, state, semantic-context
   and hinge rejection objectives. Context starts after the configured warmup.
   The warmup binding is copied for independent reasoning at that boundary.
   Only checkpoints after context warmup can seed refinement.
   After each optimizer update the matching head is synchronized from the
   original identity head. This stage writes to `output.dir/base`.
2. **Matching:** initialize from the base stage's best post-warmup checkpoint.
   Freeze the entire baseline in evaluation mode; optimize only `matching_head`
   with a structured identity-or-null assignment margin. This stage writes the
   final artifacts directly to `output.dir`.

These are optimization stages of one model, not selectable model variants.
Normal retrieval always consumes the same v7 architecture. The default schedule
is 25 base epochs and 5 matching epochs; `train.matching_margin=0.1` and
`optimizer.matching_lr=0.0001` control the refinement objective and learning rate.

The base stage keeps `best.pt` as the global validation winner, including warmup
epochs. It separately saves `matching_seed.pt` for the best eligible post-warmup
epoch. These can be different checkpoints. This preserves the meaning of the
base result without freezing an untrained context branch for refinement.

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
the image/detection features remain compatible. A query-only change does not
require rebuilding image features. Base training needs train and validation
query features; matching optimization itself needs pooled person features and
geometry, while validation still needs query/scene/native features.
The joined cache indexes and encoder provenance are still checked in both
stages, including runs with validation disabled.
See the [cache guide](detection_cache.md) for independent builds.

## Initialize directly from the historical best weights

The historical source baseline is commit
`688096c8c71e6729e4756b19862161782816d297`, selected epoch 10. Its checkpoint hash is
`6ec361355bec358bc4e817ac5d96aa8c4cb10277c18511884326710752342fde`.
A source checkout does not recreate these trained weights. Keep `best.pt` and
its sibling `tokenizer/` directory together.

```bash
.venv-proposed/bin/python -m tools.run train \
  --config configs/proposed.yaml \
  --init-checkpoint runs/baseline/best.pt \
  --set output.dir=runs/proposed-matching
```

This command skips base training. It validates the v6/v7 checkpoint and feature
cache contract, loads model/text projection/LoRA/tokenizer state, and starts a
fresh matching optimizer and schedule. V6 migration adds a matching head copied
exactly from its identity head; v7 initialization preserves an already learned
matching head. An inference-only `best.pt` is an initialization source, not an
exact-resume checkpoint.

Fresh base training retains its original loss/mining score coefficients
`a=0.04`, `b=0.10`, `eta=0.15`. The source's `best_coverage_weight`,
`best_context_weight` and `best_fine_coarse_weight` define the initial refinement
scoring configuration when available. For the selected 688 checkpoint they are
0.06, 0.015 and 0.125. These values do not disable calibration.

The selection must belong to the initialized checkpoint's own epoch. When an
explicit `--init-checkpoint` points at an unselected `last.pt`, refinement uses
the source scoring configuration and recalibrates it; it does not attach an
earlier best epoch's coefficients to different weights. Reusing a selected YAML
as a training configuration also clears the old selection fingerprints before
creating the new run.

Both stages use `evaluation.calibration` unchanged. The supplied grid searches
8 coverage weights, 10 context weights and 7 fine/coarse weights: 560 triples.
The first triple `(0.045, 0.02375, 0.10625)` is the logged reference; ties retain
the first triple in configured order. Each validation selects by the mean of
overall and macro-case Full-mAP. Calibration does not change training/mining
coefficients or feed validation labels into the matching loss.

Matching first calibrates the zero-update checkpoint as epoch zero on current
validation labels and the same grid used for later epochs. Epoch zero remains
eligible for `best.pt`. The winning coefficients are saved together in
`best.pt`, `selection.json` and `selected.yaml`; test uses that frozen choice.
An old validation score is never reused after changing labels.

## Train the complete pipeline from scratch

```bash
.venv-proposed/bin/python -m tools.run train --config configs/proposed.yaml
```

No initial checkpoint is required. The public command completes the base stage,
then automatically performs matching refinement. With validation enabled, each
stage evaluates at `evaluation.every_epochs` and at its final epoch. Matching
also evaluates epoch zero. The supplied cadence is every two epochs.

For an explicitly unselected training run, `--set evaluation.enabled=false`
skips validation in both stages. Refinement starts from the completed base
`last.pt`, and the final output is matching `last.pt`. Such a run has no
validation-selected `best.pt` or `selected.yaml` and must be validated before
reporting a selected test result.

## Resume after interruption

Use the original public configuration and the same output directory:

```bash
.venv-proposed/bin/python -m tools.run train \
  --config configs/proposed.yaml \
  --resume --set output.dir=runs/proposed-matching
```

For a fresh two-stage run, `--resume` automatically finds `base/last.pt` until
matching starts, and then finds `last.pt` in the main output directory. Each
stage has its own optimizer state and epoch numbering. Do not pass
`--init-checkpoint` together with `--resume`.

Checkpoints commit consumed sampling-generator state, model/optimizer state,
RNG state, batch position and validation phase. A matching batch with no
trainable correspondence rows does not apply AdamW decay or momentum updates.
An epoch without any trainable matching rows fails with an explicit error.

Keep the total epoch counts, numerical configuration, dataset, caches, source
and runtime compatible with the saved run. A corrected implementation starts a
new run; it does not bypass source validation to resume optimizer state created
by older code. `best.pt` or `matching_seed.pt` may instead initialize a fresh
refinement run. `checkpointing.every_steps` controls durable batch snapshots;
the default is 50 consumed batches and this cadence can change on resume.

## Base sampling and training diagnostics

The supplied base schedule warms up grounding, identity, coarse, state and text
LoRA at epochs 1–4. Context starts at epoch 5. Mining refreshes at epochs
7, 11, 15, 19 and 23; rejection starts at epoch 7. The 32-candidate sampler keeps
Full Positives, same-ID semantic negatives, mined wrong-ID negatives, a partial-ID
top-up and random fallback. All candidates in one query row are unique.

`train.sampling.partial_id_quota=6` applies from epoch 1 to queries requiring
at least two distinct IDs, including one-Subject GROUP queries. It includes
partial-ID images already drawn by mining, prioritizes missing-one-ID examples,
and reserves absent-Subject and missing-member diversity. Images containing all
required IDs plus extra people remain identity positives.

Base mining reserves `semantic_top_quota=2` top eligible same-ID negatives and
draws the remaining mined slots from the ranked window. The configured
`semantic_context_quota=2` can replace random mined slots using raw H.
Wrong-ID rejection mining uses `rejection_mining_context_weight=0.005`; this is
separate from the loss coefficient `b_train=0.10` and validation's calibrated b.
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
  --config runs/proposed-matching/selected.yaml --split val
.venv-proposed/bin/python -m tools.run run \
  --config runs/proposed-matching/selected.yaml --split test
```

Test uses the validation-selected checkpoint and scoring contract. Changing data
or selected score settings invalidates the selection fingerprint and requires a
new validation selection. The training initialization path permits current data
with historical weights; exact resume intentionally does not permit data drift.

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

Compatible schema-4 `subject_mean` artifacts remain readable with their original
provenance. Replay retains their saved assignments; a changed matching head,
query, gallery or shortlist requires fresh retrieval. Historical checkpoint
owner/pooling settings are checked explicitly rather than mapped silently onto
the current architecture. See the [reporting guide](experiments.md).

## Matching supervision and diagnostics

Only train images can supply optimization labels. Full positives, same-ID
wrong-condition images, partial-ID images and wrong-ID images all contribute.
A same-identity crop remains a matching positive even when its action is wrong.

Refinement uses deterministic identity/partial-ID sampling. Only
`positives_per_query`, `identity_fraction` and `partial_id_quota` from
`train.sampling` are active in this stage; base semantic/rejection hard pools
are not used. Its `training_data.json` records the effective sampler. The
structured objective runs in FP32 around the hard assignment and null threshold.
Base AMP and base feature-prefetch settings retain their original behavior.

Target duplicate suppression is identical to deployed matching. Conservative
single-head anchors are used; multiple acceptable target crops form a set of
correct assignments. Confirmed identity absence is null. Identity presence with
no reliable surviving detection is unverified, not null. Unknown target crops
are excluded from the supervised assignment subproblem.

`history.jsonl` records matching loss, supervised/trainable row counts,
present-correct, present-false-null, absent-false-real, wrong-ID and exact-pair
counts, together with unknown/suppressed crop counts and validation retrieval
metrics. Correspondence counters describe the trusted training subproblem;
they are not a claim of full-gallery validation matching accuracy.

Fine scores B, C and H are recomputed from the same new assignment. Coarse
embeddings, coarse scores and the Top-M shortlist remain on the frozen original
head. A changed matcher can still affect final mAP through B/C/H; unchanged
coarse scores alone do not establish an improvement.

## Artifacts

- `config.yaml`: effective configuration for the current stage.
- `best.pt`: validation-selected model, including both heads and text state.
- `base/matching_seed.pt`: best post-warmup base checkpoint for refinement,
  separately tracked from the global `base/best.pt`.
- `last.pt`: durable exact-resume state for that stage.
- `selected.yaml`: checkpoint hash, validation fingerprint and score contract.
- `selected/val/`: selected validation rankings and metrics.
- `matching_baseline.json`: zero-update validation metrics before refinement.
- `history.jsonl`: committed epoch metrics.
- `training_status.json`: stage, phase, next batch and completion status.
- `runtime.json` and `training_data.json`: runtime and supervision provenance.

Training and retrieval do not write to `dataset/data`.

## Seeds and reproducibility

Compare independent runs on the same physical GPU, driver, Python environment,
source revision, finalized data and completed caches. Keep seed, batch sizes,
AMP and CPU thread count fixed. Use a fresh output directory for each run;
paths, W&B IDs and timings may differ. Exact repeatability is not promised
across hardware or dependency changes.

The small base-stage regression uses CLIP with LoRA, dropout, CUDA AMP and
prefetch, and resumes an interrupted run in a new process with another hash
seed. It needs pytest but no pretrained model downloads:

```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv-proposed/bin/python -m pytest -q \
  'tests/test_training.py::test_resume_survives_a_new_process_and_hash_seed[cuda]'
```

The public two-stage and matching resume tests in `tests/test_training.py` also
check frozen baseline tensors, initialization, validation boundaries and
consumed-batch state. To compare the full pipeline on prepared data:

```bash
(
set -e
for run in repeat-a repeat-b; do
  .venv-proposed/bin/python -m tools.run train --config configs/proposed.yaml \
    --set train.seed=0 runtime.deterministic=true wandb.enabled=false "output.dir=runs/$run"
done
cmp runs/repeat-a/base/history.jsonl runs/repeat-b/base/history.jsonl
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

for filename in ("base/last.pt", "base/best.pt", "base/matching_seed.pt", "last.pt", "best.pt"):
    left, right = load_pair(filename)
    torch.testing.assert_close(weights(left), weights(right), rtol=0, atol=0)
left, right = load_pair("selected/val/rankings.pt")
for key in ("sample_ids", "gallery_ids"):
    assert left[key] == right[key], key
for key, value in left.items():
    if isinstance(value, torch.Tensor):
        torch.testing.assert_close(value, right[key], rtol=0, atol=0, msg=key)
print("Base, matching, text weights, selected scores and rankings match exactly.")
PYTHON
)
```
