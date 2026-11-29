# Run guide

Run commands from the repository root using the environments described in the
[script reference](../scripts/README.md#environments).

## Configure paths

Edit [configs/proposed.yaml](../configs/proposed.yaml) for the current machine
and experiment:

| Setting | Purpose |
| --- | --- |
| `data.final_dir`, `data.image_root` | Benchmark annotations and raw images |
| `data.*_cache` | Detection, scene and person feature directories |
| `person_encoder` | Extraction environment and encoder configuration |
| `cache.supervision_file` | Separate train annotation alignment |
| `output.dir` | Run artifacts |

Model, loss, sampling, retrieval and runtime settings are defined in the same
file. `--set key=value` overrides existing configuration keys.
A YAML config (including `selected.yaml`) or a validation `rankings.pt` given to
calibration that still uses a renamed key (listed in `RENAMED_KEYS` in
`src/rcr/common/config.py`) is rejected, and the error names the new key.
Update the file, or retrieve and calibrate again.
See [GPU performance](gpu_performance.md) for prefetch, packed feature transfers,
gallery/text budgets, runtime diagnostics and CUDA profiling commands.
Fine evaluation also uses bounded `retrieval.prefetch_batches=1`; set it to
zero for a serial control. Evaluation logs stage times and writes
`timings_seconds` into ranking artifacts and run metadata, so cache/coarse work
can be distinguished from fine context scoring. Calibration reports its own
elapsed CPU time and retains the complete configured coefficient grid.

## Prepare assets and caches

```bash
.venv-proposed/bin/python tools/run.py prepare --config configs/proposed.yaml
.venv-proposed/bin/python tools/run.py build-cache --config configs/proposed.yaml
```

Cache construction reuses compatible outputs and resumes incomplete stages.
See the [cache guide](detection_cache.md) for independent builds. Training needs
query features for train and validation; retrieval needs the requested split.

## Train and select a checkpoint

```bash
.venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml
```

Use a fresh `output.dir` for each experiment. For example:

```bash
.venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml \
  --set train.seed=1 output.dir=runs/proposed-seed1
```

When enabled, validation runs at the `evaluation.every_epochs` interval during
warmup and joint training, and at the final epoch. Warmup validation records
the baseline with `b=0`. Joint validation can select `best.pt` under the
[benchmark protocol](benchmark_protocol.md). While context has received no
supervised update, retrieval skips its scorer and calibration fixes `b=0`.
The first validated checkpoint with context supervision takes priority over
a joint checkpoint that only scored the baseline. A context-off run selects
its best baseline checkpoint. The state scorer enters coarse ranking after its
projections have received a supervised optimizer step. Until then, mining and
validation use `coarse_beta=0`, and the selected config records the coefficient
used for that shortlist. Skipped AMP steps and zero model learning rates do
not count toward `state_supervised_pairs`. A grounding-only batch with zero
reference detections records zero loss and skips the optimizer step.
Offline replay recognizes older training selections that record the warmup epoch or a disabled context loss and rebuilds their
rankings from saved binding, coverage and coarse scores at `b=0`. For older
standalone exports without a training-selection epoch or an explicit context
flag, retrieve again from the checkpoint to establish its context availability.

The aligned person/pair CLS architecture is `fafa-aligned-pair-cls-v6`.
Start a fresh run to use this schedule. Grounding and context
reasoning share one binding for `train.context_warmup_epochs` epochs.
Before mining or training in the following epoch,
reasoning receives a copy of the warmed parameters and buffers. Grounding keeps
its AdamW state, while reasoning starts with fresh state. Zero warmup epochs
split the bindings before epoch 1. V5 pooled-person checkpoints and v4
shared-binding checkpoints still support retrieval. Resuming an older training
run requires its original implementation and optimizer state. All three
architectures use the same frozen feature caches.

With the supplied configuration, epochs 1–4 train the base and CLIP text
LoRA with context loss disabled. Validation runs at epochs 2 and 4. Epochs
5–6 add semantic context, and epoch 7 onward also enables mining and rejection
at weight `0.5`. Text LoRA updates the query and value projections of the last
two CLIP text blocks throughout the 25-epoch run. The adapter group uses
`optimizer.text_lora_lr=0.0001` and the same cosine schedule. The frozen CLIP
prefix and visual caches can be reused.
The semantic loss ranks verified same-ID pairs by their fine-score margin,
with binding and coverage detached. Training uses `a_train=0.04`,
`b_train=0.10` and `context_temperature=0.10`. The sampler uses two reserved
base negatives, a pool of 128 and up to two pair-mined replacements with raw-context fallback.

The supplied configuration enables `model.context_person_tokens` and
`loss.context_recover_members`. The first adds a zero-initialized residual
read of the existing native FAFA target tokens, conditioned on each composed
Subject. It leaves the scene at 49 patches and keeps identity matching and
native FDA unchanged. The second restores semantic comparisons only when
complete, unambiguous train detections support every required member in the
reference and both target images. It requires `context_verify_members=true`.
Each restored comparison recomputes all three fine components with its verified
correspondence. Pair mining uses the same assignment route for its base
margin. Rejection and retrieval use predicted correspondence.
Training rebuilds the annotation alignment in `cache.supervision_file`
when its format changes. Start a fresh run using the existing frozen
feature caches.

The first joint grid entry, `(a,b,eta)=(0.045,0.02375,0.10625)`, is the
reference measured on the previous pool-128 checkpoint at epoch 10.
Calibration compares 560 triples with supervised context and 56 with
`b=0` fixed. Each validation writes its selection file and
`selected.yaml` freezes the settings for `best.pt`.
The supplied RCR experiment retains the name `proposed`, uses
`loss.context_rejection_mode=hinge` and writes to `runs/proposed`.
Configurations missing this key resolve to `softplus`,
preserving the baseline objective. The mode changes only the rejection term;
candidate eligibility, quotas, mining schedule and calibration follow the same
process in both modes.

### Context token and correspondence ablation

Use the same dataset snapshot, seed, caches, runtime, sampling schedule and
validation calibration grid for all arms. These options change the model and
training loss; they are not retrieval-time score toggles.

| Arm | `model.context_person_tokens` | `loss.context_recover_members` |
| --- | --- | --- |
| Existing pooled-person control | `false` | `false` |
| Conditioned person tokens | `true` | `false` |
| Verified correspondence recovery | `false` | `true` |
| Both changes (supplied config) | `true` | `true` |

For example, run the control with:

```bash
.venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml \
  --set model.context_person_tokens=false loss.context_recover_members=false \
  output.dir=runs/proposed-control
```

The method and W&B name remain `proposed`; choose a fresh output directory for
each arm. The token reader adds two projection matrices. Its output starts at
zero; subsequent training can change context scores. Recovery adds a second
context pass for candidates in recovered pairs, so report measured training
time and peak memory alongside retrieval quality.

`train_fine_active_fraction` retains the predicted-route verification measure.
`train_fine_recovered_pairs` and `train_fine_recovered_queries` count additional
comparisons and query rows using recovery. `train_fine_effective_pairs` and
`train_fine_effective_fraction` report the union used by semantic training.
Recovered and effective fractions both divide by all sampled query rows;
a recovered query may already have predicted-route pairs. Counts include
repeated sampling draws. The `_dual` and `_relational` breakdowns and W&B
`epoch/fine_*` fields use the same definitions. Recovery can add pairs even
when predicted coverage is zero, so the effective count can exceed the existing
`fine_unfiltered_pairs`, whose definition requires positive predicted coverage.

### Subject member verification ablation

Run the two arms with the same seed, LoRA settings, warmup and mining schedule.
The verification setting changes the semantic loss pairs. The scorer and
rejection objective use the same settings in both arms.

```bash
.venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml \
  --set loss.context_verify_members=false loss.context_recover_members=false \
  output.dir=runs/proposed-mask-control
.venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml \
  --set loss.context_verify_members=true loss.context_recover_members=false \
  output.dir=runs/proposed-mask-verified
```

Joint epochs report `train_fine_full_pairs`, `train_fine_partial_pairs` and
`train_fine_active_fraction` for the verified comparisons in both arms.
The active fraction uses the number of sampled query rows as its denominator.
Case suffixes include `_dual` and `_relational`. W&B tracks the same counters
under `epoch/fine_*`.

Compare `fine_unfiltered_pairs` (same-ID with positive coverage) to
`fine_owner_pairs` (every selected crop is clean, unique and assigned to
its annotated Subject) and `fine_matched_pairs` (every non-null match is
clean and identity-correct, with at least one per Subject in each image).
The gap from those matched pairs to `fine_full_pairs + fine_partial_pairs`
comes from unequal verified sets. A full pair verifies every annotated member
on both images. The separate `fine_multi_head_query_crops` and
`fine_multi_head_target_matches` counters flag labeled crops with multiple
annotated heads inside the box. Compare them to the corresponding labeled-crop
and labeled-match counts.

### Rejection loss ablation

For a comparison of rejection modes, run both from the same source commit with
seed `0` and the same caches/runtime. These commands retain rejection weight `0.5`,
temperature `0.1`, `retrieval.context_weight=0.10`, partial-ID quota `6` and
mining context coefficient `0.005` from the supplied configuration.

Run each command in a separate clean workspace at that commit. Both keep the
experiment and W&B name `proposed` and use `runs/proposed` within their workspace.

```bash
.venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml \
  --set loss.context_rejection_mode=softplus train.seed=0
.venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml \
  --set loss.context_rejection_mode=hinge train.seed=0
```

Each workspace must have a fresh `runs/proposed`. Compare validation-selected
metrics and the rejection/semantic loss histories in each run; raw rejection magnitudes
have different meanings across the two objectives. The `0.005` coefficient is
used only to mine candidates; `0.10` is `b_train` in the loss. Validation still
calibrates `b` for inference. Changing the mode requires a new run; the existing
resume checks enforce the effective configuration and source contract.

`train.sampling.partial_id_quota=6` starts at epoch 1 for queries requiring at
least two distinct IDs, including one-Subject GROUP queries. Rows keep 32 unique
candidates: Full Positives, the existing same-ID semantic quota, mined wrong-ID
negatives, a partial-ID top-up, then random fallback. The target of six includes
partial-ID images already drawn by mining. The top-up prioritizes four images
missing one ID and reserves absent-Subject and missing-member representatives
within the remaining budget. With two singleton Subjects, it covers both
omissions; single-ID choices favor IDs missing less often in the current row.
Remaining diversity slots draw overlap groups with probability proportional
to `2^(r-1)`. Images
containing every requested ID plus extra people remain identity positives.

The supplied `loss.partial_matching_weight=0.1` uses the already sampled
partial-ID images for any query requiring at least two distinct identities
from epoch 1, at temperature 0.1. Setting the
weight to zero restores the original training objective. Epoch history records
`train_partial_matching` and counts `train_partial_matching_present_rows`,
`train_partial_matching_absent_rows`, and `train_partial_matching_unverified_present`.
The last count covers present IDs with a verified reference crop but no unique
verified target crop. Epoch counts include repeat draws during training.

With `checkpointing.keep_warmup_boundary=true`, the run also saves
`epoch_004.pt` and `epoch_005.pt` alongside the tokenizer when warm-up lasts
four epochs. For a matched baseline audit, use the same query set,
fixed shortlist, coverage and fine/coarse coefficients, identity threshold
0.20 and `b=0` for both snapshots. Recompute matching with each snapshot's
weights. On a supervised joint checkpoint, replay that same shortlist with
`b=0.02` to measure the added context contribution.

Mining refreshes at epochs 7, 11, 15, 19 and 23 in the supplied schedule. Base
semantic and wrong-ID pools use H=0 with population normalization over their
screened union. Raw-H mining starts at the first refresh after a supervised context update.
Verified base-margin pairs can be mined at the first joint refresh. With rejection active,
`train.sampling.rejection_mining_context_weight=0.005` also scores H on at most
`pool_size=128` screened wrong-ID images per query.
Population fusion on that same wrong-ID list is computed before filtering
`C>0`. Up to two images that improve rank and enter the H top ten form the
rejection context pool. Each row randomly draws one of them before two base
wrong-ID slots; unavailable slots return to the base pool, then random fallback.
Only actual mined wrong-ID selections enter the rejection mask. Extra partial-ID
and random selections retain their GT labels.

With the supplied 32-candidate configuration, a query with more than 13 eligible
same-ID negatives draws seven mined negatives when the pool is large enough.
`train.sampling.semantic_top_quota=2` reserves the first two eligible images
in the base ranking. The other five are sampled without replacement from ranks
3–14. Short ranked lists contribute as many images as available. The remaining
same-ID slots draw from the eligible identity pool. Queries with at most 13
eligible negatives already include them all.

With `train.sampling.relational_pair_mining=true`, each refresh records
`semantic_pairs[positive_id][negative_id]` for queries of all four types with room
for replacements. The value is the difference between the negative and
positive in `binding_scale * B + a_train * C`, the detached base of the
semantic objective. The miner uses predicted matches for verified pairs and
recomputes both scores with fixed annotations for recoverable pairs. Pairs enter
the pool when their margin on that route is nonnegative. Recovery can qualify
a zero-coverage prediction. Self images, other positives and disputed
negatives remain excluded.

The sampler considers the positives actually drawn for the row and orders new
images by their largest eligible margin (ties by image ID). It keeps every
already-drawn negative that forms a verified inversion with a drawn positive.
Among the remaining slots it replaces up to
`semantic_context_quota` unprotected mined slots. Vacant slots use the usual
raw-H draws from a window twice the replacement budget. Sampling consumes the
same random draws under either policy. Set `relational_pair_mining=false` for
the raw-H control; set `semantic_context_quota=0` to disable replacements.
Missing pair metadata also falls back to raw H when it is available. Before the
first supervised context update, unused slots keep their original base draws.

To compare both policies before training, run this command with a checkpoint,
its sibling tokenizer directory and the matching train feature caches:

```bash
python -m tools.run replay-mining --config configs/proposed.yaml --set \
  checkpoint=runs/proposed/best.pt output.dir=runs/pair-replay
```

Replay restores the training checkpoint’s scoring coefficients, including its
coverage weight. Batch sizes and the sampling policy come from the replay config.
`mining_replay.json` reports one paired draw per replaceable train query. Its summary includes
totals and `by_case` counts for all four query types, including zero counts.
`relational_queries` retains its original meaning (the RELATIONAL subset).
`raw_h_pairs` and `paired_pairs` count all verified inversions in the screened
pool present in each complete row, including negatives already selected by the
base sampler. Compare `raw_h_queries_with_pairs` and `paired_queries_with_pairs`
for query coverage. A flat comparison gives little evidence for spending a
training run on these slots. Validation retrieval metrics require a trained run.

During training, the existing metric names cover all four query types.
`train_candidate_relational_pairs` counts these refresh-time
inversions sampled across complete rows. `train_candidate_relational_pairs_used`
counts the specific pairs still admitted by the current semantic loss gate.
`train_candidate_semantic_context` counts all actual context replacements, and
`train_candidate_semantic_context_used` counts replacements used with at least
one positive. All four counters in `history.jsonl` are epoch totals.

Use a fresh output directory for this training experiment. Mid-epoch resume
restores hard pools, including the rejection context
pool, and committed RNG states without refreshing them. `hard_negatives.json`
records the mining coefficient separately from training/inference weights.
`history.jsonl` logs `train_candidate_partial_id` (all selected partial-ID images,
including mining and random draws) and `train_candidate_rejection_context`
(actual H-slot selections).

W&B tracking is configured by `wandb`; use `wandb.mode=offline` or
`wandb.enabled=false` when online tracking is unavailable.

## Resume training

Continue the same run using its saved effective configuration:

```bash
.venv-proposed/bin/python tools/run.py train --config runs/proposed/config.yaml --resume
```

An explicit path may follow `--resume`. Resume uses the full training state in
`last.pt`, including optimizer, random generators and sampling progress. Keep
the original run directory, numerical settings, total epoch count, source,
runtime, data and caches compatible with the saved state. `best.pt` is the
inference checkpoint.
The saved `binding_shared` flag restores the module sharing and optimizer
parameter order. Resume within joint training preserves the learned reasoning
weights. A resumed warmup run splits at the configured boundary.
`model.fine_matching.owner_mode` is part of the effective configuration for
resume.

## Seeds and reproducibility

For two independent runs, use the same physical GPU, driver, Python environment,
source revision, finalized data and completed cache directories. Keep the seed,
batch sizes, AMP setting and CPU thread count fixed. Give each run a fresh
`output.dir`. Compare model and LoRA tensors, validation scores, rankings and
`history.jsonl`. Run paths, W&B IDs and timings can differ.

`runtime.deterministic: true` selects strict PyTorch kernels. The detector, CLIP
scene encoder and isolated FAFA worker each start at seed zero, independently of
`train.seed` and the order in which cache stages run. The default Grounding DINO
weights and processor use the same pinned revision. Completed feature caches
remain readable. Finish pre-patch partial builds with their original code, or
start a new build in fresh directories. Exact training resume also requires the
original source and query cache.

The following regression runs a small CLIP model with LoRA, dropout, CUDA AMP
and prefetch. It compares two fresh training sessions and an interrupted session
resumed in a new process. All checkpoint tensors and selected validation score
tensors are compared with zero tolerance. It requires pytest and no model downloads.

```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv-proposed/bin/python -m pytest -q \
  'tests/test_training.py::test_resume_survives_a_new_process_and_hash_seed[cuda]'
```

For a comparison on the full dataset with the shipped schedule and prepared caches:

```bash
(
set -e
for run in repeat-a repeat-b; do
  .venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml \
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
print("Model weights, text weights, validation scores and rankings match exactly.")
PYTHON
)
```

## Inspect validation and optional calibration

Training writes the selected validation result automatically. Export it with:

```bash
.venv-proposed/bin/python tools/report.py --split val
```

Optional offline calibration searches saved validation scores:

```bash
.venv-proposed/bin/python tools/run.py calibrate --config configs/calibration.yaml
```

Configure validation artifacts in
[configs/calibration.yaml](../configs/calibration.yaml). Calibration reuses saved
scores on CPU and exports a selected configuration for test. The supplied
offline grid matches the training validation grid, including when the saved
artifact came from an older run. The default output is
`runs/proposed-calibration/selected.yaml`.

## Run test

```bash
.venv-proposed/bin/python tools/run.py run \
  --config runs/proposed/selected.yaml --split test
```

Test uses the validation-selected checkpoint and scoring settings. The runner
checks checkpoint, dataset and cache compatibility before retrieval.

## Compare Subject owner rules

`model.fine_matching.owner_mode` defaults to `raw_logit`, including for older
configs and inference checkpoints without this field. Run both modes on the
same validation checkpoint with its selected scoring coefficients.

```bash
for owner_mode in raw_logit crop_log_softmax; do
  diagnostic_dir="runs/owner-diagnostic-${owner_mode}"
  .venv-proposed/bin/python tools/run.py retrieve \
    --config runs/proposed/selected.yaml --split val \
    --diagnostic-owner-mode "$owner_mode" --set "output.dir=${diagnostic_dir}"
  .venv-proposed/bin/python tools/run.py evaluate \
    --config runs/proposed/selected.yaml --split val \
    --set "output.dir=${diagnostic_dir}"
done
```

The diagnostic recomputes fine evidence using the same checkpoint and coarse
shortlist. Compare by-case Full-mAP in `metrics.json`, especially DUAL and
RELATIONAL. A diagnostic using a mode different from the checkpoint is marked
as an ablation. Calibration uses artifacts from the checkpoint's trained mode.

To compare the effect on learning, train each mode with the same seed and
caches in its own run directory. Both runs use the method name `proposed`.

```bash
for owner_mode in raw_logit crop_log_softmax; do
  .venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml \
    --set "model.fine_matching.owner_mode=${owner_mode}" train.seed=0 \
    "output.dir=runs/proposed-owner-${owner_mode}"
done
```

`best.pt`, `last.pt`, `selected.yaml` and retrieval artifacts record the mode.
Use the selected configuration from the corresponding run for test.

## Reading outputs

Paths below are relative to the configured `output.dir`.

| Artifact | Contents |
| --- | --- |
| `config.yaml`, `runtime.json` | Effective settings and runtime metadata |
| `history.jsonl` | Training and validation history |
| `last.pt` | Full training state for resume |
| `best.pt`, `selected.yaml`, `selection.json` | Selected model and scoring settings |
| `evaluation/` | Scheduled validation summaries |
| `selected/val/`, `selected/test/` | Rankings, run metadata and evaluated metrics |

See the [reporting guide](experiments.md) for evaluation and table export.

## Score artifacts and CPU replay

`rankings.pt` contains rankings, shortlist evidence and provenance. Compatible
artifacts can be replayed without model weights or feature caches:

```bash
.venv-proposed/bin/python -m rcr.proposed.replay \
  runs/proposed/selected/val/rankings.pt --output-dir runs/replayed/val
```

Replay can vary supported score coefficients on the saved shortlist. Changes
to the model, matching, query inputs or shortlist require fresh retrieval.
Use validation to select coefficients under the benchmark protocol.
Retrieval stores raw `H` before its coefficient. Replay uses the fine evidence
already saved for that owner mode. Compatible artifacts from before the owner
setting use `raw_logit`.
