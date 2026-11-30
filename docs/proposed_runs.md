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
2. **Matching:** initialize from the base stage's validation-selected checkpoint.
   Freeze the entire baseline in evaluation mode; optimize only `matching_head`
   with a structured identity-or-null assignment margin. This stage writes the
   final artifacts directly to `output.dir`.

These are optimization stages of one model, not selectable model variants.
Normal retrieval always consumes the same v7 architecture. The default schedule
is 25 base epochs and 5 matching epochs; `train.matching_margin=0.1` and
`optimizer.matching_lr=0.0001` control the refinement objective and learning rate.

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
`a=0.04`, `b=0.10`, `eta=0.15`. Its validation uses the single historical
selected tuple `(0.06, 0.015, 0.125)`; there is no multi-configuration sweep by
default. Refinement of an existing checkpoint always inherits its actual choice.

The source's `best_coverage_weight`, `best_context_weight` and
`best_fine_coarse_weight` are inherited. For the selected 688 checkpoint they are
0.06, 0.015 and 0.125. Refinement uses these fixed coefficients and the current
validation labels; it does not reuse an old validation score or search a new grid.
The zero-update checkpoint is evaluated as epoch zero and remains eligible for
`best.pt`, so a worse matcher is not silently substituted for the starting model.

## Train the complete pipeline from scratch

```bash
.venv-proposed/bin/python -m tools.run train --config configs/proposed.yaml
```

No initial checkpoint is required. The public command completes the base stage,
then automatically performs matching refinement. Base training must select a
checkpoint on validation before refinement begins.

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

## Matching supervision and diagnostics

Only train images can supply optimization labels. Full positives, same-ID
wrong-condition images, partial-ID images and wrong-ID images all contribute.
A same-identity crop remains a matching positive even when its action is wrong.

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
- `last.pt`: durable exact-resume state for that stage.
- `selected.yaml`: checkpoint hash, validation fingerprint and score contract.
- `selected/val/`: selected validation rankings and metrics.
- `matching_baseline.json`: zero-update validation metrics before refinement.
- `history.jsonl`: committed epoch metrics.
- `training_status.json`: stage, phase, next batch and completion status.
- `runtime.json` and `training_data.json`: runtime and supervision provenance.

Training and retrieval do not write to `dataset/data`.
