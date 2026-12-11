# Training and running the proposed model

Run commands from the repository root with the `proposed` environment. Set the
image, annotation, cache and output paths in the
[proposed config](../configs/proposed.yaml).

```bash
bash scripts/setup.bash proposed
PY=.venv-proposed/bin/python
CONFIG=configs/proposed.yaml
RUN=runs/proposed-full-train

$PY tools/run.py prepare --config "$CONFIG"           # BPJDet-S + SigLIP 2
$PY tools/run.py build-cache --config "$CONFIG"       # detections, crops, scene, text
$PY tools/run.py build-cache --config "$CONFIG" --cache-stage text
$PY tools/run.py train --config "$CONFIG"
```

`build-cache` stages are `detections`, `crops`, `scene` and `text`
([cache guide](detection_cache.md)). `cache.splits` selects the galleries the
crop and scene caches must cover; references of those splits also receive ROI
evidence for the fallback grounding. `cache.crop_sources` lists compatible
crop caches whose images are reused when
their image ID, detection boxes, head boxes, head mask and slot order match.

## Training

coarse uses the existing top-level `model`, `recipe`, `train`, `retrieval`,
`evaluation`, `checkpointing`, `checkpoint` and `output` sections. The same
file contains learned grounding and stage-2 settings; no second config is read.

`train` checks TRAIN cache coverage and VAL coverage when evaluation is
enabled. It fits SubjectGrounding, identity D and the residual selector from
newly initialized weights. Grounding and selector advance by epochs, and the
identity projection uses one block of optimizer steps. The terminal shows
batch loss and `history.jsonl` and `performance.json` record the epoch metrics
and timing.

The selector uses held-out TRAIN albums to choose the NULL offset. VAL runs
every `evaluation.every_epochs` selector epochs and at the final epoch, after
confidence, margin and A4 calibration on the full TRAIN split. The highest
VAL `checkpoint_score` selects `best.pt`, `selected.yaml`,
`selected/val/{rankings.pt,run.json,metrics.json}` and `validation.json`.
With evaluation disabled, the completed `last.pt` is the inference checkpoint.

`checkpointing.every_steps` controls snapshots in `last.pt`. Resume restores
the model, optimizer, batch order and random state, and verifies the source,
data, settings and completed stages in the same run directory. Use a fresh
output directory for a separate run.

```bash
$PY tools/run.py train --config "$CONFIG" \
  --set "output.dir=runs/proposed-full-train-$(date +%Y%m%d-%H%M%S)"
$PY tools/run.py train --config "$RUN/config.yaml" --resume
```

W&B uses the configured project and logs step loss and gradient norm every
`wandb.log_every_steps`, plus epoch and VAL metrics. Resume keeps the same run
ID. Set `wandb.mode=offline` for offline tracking or `wandb.enabled=false`
for local progress files.

`calibrate --set checkpoint=PATH output.dir=DIR` refits the TRAIN calibration
of an existing checkpoint without changing its weights.

## Retrieval and evaluation

```bash
$PY -m tools.run run --config "$RUN/selected.yaml" --split val
$PY -m tools.run run --config "$RUN/selected.yaml" --split test   # final locked run only
$PY -m tools.run evaluate --config "$RUN/selected.yaml" --split val
$PY tools/report.py --split val --run "proposed=$RUN/selected/val"
```

`retrieve` validates the checkpoint architecture (`siglip2-d-a4`), format,
content fingerprint, encoders, detector and feature policies against the
configuration and caches. TEST retrieval additionally requires the
validation-selected checkpoint SHA-256, VAL fingerprint and recipe recorded in
`selected.yaml`. Rankings use score schema 8 and contain every non-reference
gallery image exactly once, with the coarse tail preserved after the Top-K.

## Learned grounding and stage 2

Configure the shared dataset and gallery caches in `data`. Learned reference
membership uses `grounding`: fitting schedule, matching rank, text tokens,
album folds, prediction splits and output path. TRAIN predictions are out of
fold; VAL predictions use the full-TRAIN model.

```bash
$PY tools/run.py train-grounding --config "$CONFIG"
```

The default output is `runs/proposed/stage2/grounding/membership.pt`, beside
`membership-model.pt`, `membership-report.json`, description vectors and token
states. coarse `train.grounding` remains a separate coarse component.

The evidence builder creates the frozen stage-2 inputs configured in
`evidence`: Top-K banks and common
gallery metadata, body/head crops, Subject views and their index, scene patch
projections, geometry and sample metadata. Only the `image-context` ablation
loads whole-image scene vectors. Configure the coarse models with
`rerank.coarse_seeds` and `rerank.coarse_checkpoint` (`{seed}` is expanded).

The defaults use coarse seeds 0 and 21 at
`checkpoints/coarse/seed-{seed}/best.pt`. Train both before building evidence:

```bash
for seed in 0 21; do
  $PY tools/run.py train --config "$CONFIG" \
    --set "train.seed=$seed" "output.dir=checkpoints/coarse/seed-$seed"
done
$PY tools/run.py build-evidence --config "$CONFIG"
$PY tools/run.py train-rerank --config "$CONFIG"
$PY tools/run.py evaluate-rerank --config "$CONFIG" --split val
```

Stage-2 settings are `rerank.model`, `rerank.train`, `rerank.evaluate`,
`rerank.output_dir`, `rerank.run_name` and `rerank.run_group`. The existing
top-level `wandb` supplies enabled, project and mode; stage 2 uses its own run
name/group. Training writes `config.json` and `seed-<fit-seed>.pt` under
`runs/proposed/stage2/apsi/` by default. Existing checkpoints are skipped unless
`rerank.train.overwrite=true`.

Evaluation writes `<split>-metrics.json` and `<split>-per-query.npz`, including
Full mAP, Macro mAP, identity diagnostics, paired differences from coarse,
album bootstrap intervals and the moved/swapped binding checks. Use
`rerank.evaluate.reference=PATH` for a paired comparison with another run.
TEST requires the explicit override below after locking the recipe and
preparing TEST evidence:

```bash
$PY tools/run.py evaluate-rerank --config "$CONFIG" --split test \
  --set rerank.evaluate.allow_test=true
```

## Ablations and workflow stages

`ablation: null` selects the main model. Registered replacements are
`no-apsi`, `image-context`, `sentence-views`, `reader-rank0`, `pool-mean`,
`no-image-scores`, `binding-moved`, `scene-shuffled`, `apsi-channel`,
`no-position` and `person-term`. See the
[module descriptions](../src/rcr/proposed/ablation/README.md).

```bash
bash scripts/methods/proposed.bash val                 # coarse prepare, cache, train
bash scripts/methods/proposed.bash grounding
bash scripts/methods/proposed.bash rerank              # Main stage 2, VAL
bash scripts/methods/proposed.bash ablation no-apsi
bash scripts/methods/proposed.bash ablation all        # Main model and every ablation
```

Stage-2 workflow outputs go to `runs/proposed/stage2/<name>/`. Ablations use
the main model's VAL per-query file as a paired reference when it exists.
`CONFIG` selects a stage-2 config and `EXTRA` supplies space-separated dotted
overrides, for example `EXTRA="wandb.mode=offline rerank.train.epochs=1"`.
The existing `val` and `test` coarse workflows keep their behavior.

The unified synthetic flow suite is:

```bash
PYTHONPATH=src:. python3 -m pytest -q -p no:cacheprovider tests/test_proposed.py
```

Golden checks are bit-exact when torch matches the version in
`tests/data/rerank_golden.json` (CPU, Python 3.12.2 / torch 2.5.1). Other torch
versions use `torch.allclose(rtol=1e-5, atol=1e-6)` for FP32 rounding differences;
tests print the running and recorded versions. For the exact environment,
install `torch==2.5.1` and `torchvision==0.20.1` with the dev requirements in a
Python 3.12 environment. The proposed GPU dependencies have a separate Torch
requirement; use a separate environment for these CPU reference checks.

`build-evidence --part bank|views|patches|all` builds individual parts in
bank → views → patches order. `--split` overrides `evidence.splits`; APSI also
needs TRAIN calibration inputs. `--check DIR` compares fresh evidence against
an existing artifact directory; outputs must use separate paths. See the
[evidence guide](../src/rcr/proposed/evidence/README.md).

## Building the APSI cache on a host without originals

The GPU host may use prepared `<image_id>.jpg` files as the final APSI encoder
input. Set `evidence.apsi_cache.image_dir` to their directory. Each file must
already be `evidence.apsi_cache.image_size` square (locked value: 256), produced
by the original letterbox geometry and JPEG quality 95. This path checks size
and skips both letterboxing and JPEG re-encoding. With `image_dir: null`, the
original-image path from `data.image_root` is unchanged.

After retraining coarse, build the new banks first. On the GPU host, list
missing images without loading originals, models, or building any evidence:

```bash
$PY tools/run.py build-evidence --config "$CONFIG" --part patches --list-missing /srv/apsi-images
```

This prints the absent IDs and writes `/srv/apsi-images/missing.txt`. It checks
all Top-K candidates across configured seeds and built, permitted splits,
including retained TRAIN candidates needed for basis fitting. The default
requested splits are `evidence.splits`; use `--split` to override them.

Copy the new `evidence.bank_dir/common.pt` and `bank-<seed>.pt` files back to the
machine with originals. Point its YAML at those banks, its local
`evidence.final_dir` (for `images.jsonl`), and `data.image_root`. Export there:

```bash
$PY tools/run.py export-patch-images --config "$CONFIG" --split all --out /tmp/apsi-upload
```

Export uses `evidence.apsi_cache.image_size`, `.jpeg_quality` and
`evidence.threads` from YAML, writes `/tmp/apsi-upload/missing.txt` before any
JPEG, and needs no GPU or model weights. The locked quality is 95; a null
quality cannot be exported as equivalent JPEGs. `--split train|val|test` selects
one split; `all` selects every built, permitted split. TEST remains excluded
unless `evidence.allow_test` or `rerank.evaluate.allow_test` is true.

To export only files absent on the GPU host, add `--missing-in DIR`, where DIR
is a local snapshot of the GPU folder's filenames (empty `<image_id>.jpg`
markers suffice). Its inventory must reflect the GPU host, since a standalone
`missing.txt` is not an input to this option. Without this filter, export
produces all needed candidates; upload only the IDs in the GPU missing report
or upload the whole exported set. Upload the exported JPEGs into
`/srv/apsi-images`, then build on the GPU host:

```bash
$PY tools/run.py build-evidence --config "$CONFIG" --part patches --set evidence.apsi_cache.image_dir=/srv/apsi-images
```

TRAIN banks, subject views, and crop vectors must already exist for basis
fitting. A missing prepared image fails with the full list of missing IDs.
Export and in-memory processing yield identical encoder tensors when using
the same originals, YAML settings, and Pillow/libjpeg runtime.

For the final locked TEST run, predict TEST membership with
`grounding.predict_splits=[val,test]` and `evidence.allow_test=true`, then build TEST evidence with
`build-evidence --split test --set evidence.allow_test=true`. Keep TRAIN and
VAL artifacts. TEST banks require `selected.yaml` beside each coarse checkpoint,
binding its hash, recipe and VAL fingerprint to coarse VAL selection. TEST
evaluation requires `rerank.evaluate.allow_test=true`. `grounding.predict_splits`
must never include TRAIN, whose out-of-fold predictions are preserved.

Stage-2 training reads split-specific `bank-<seed>-train.pt` files, including
only their TRAIN label metadata. Rebuild banks with `build-evidence --part bank`
if split-specific files are missing. Checkpoints hash the TRAIN bank tensors,
used crop table and view rows, patch rows/basis/geometry, and identity
projections. Evaluation recomputes these hashes; adding VAL/TEST rows is allowed
when the used TRAIN values are unchanged. Per-query NPZ files include split,
sample IDs, cases and album components. Paired comparisons align sample IDs
and require matching split, query set, cases and components.
Checkpoints with the former size-only provenance must be recreated by training.

`evaluate-rerank --split train` refuses because TRAIN banks omit the coarse
tail and use partitioned galleries. Use VAL or explicitly permitted TEST for
complete-gallery metrics.

Run all public CPU tests with `python3 -m pytest -q -p no:cacheprovider`.
Coarse flows live in `tests/test_coarse.py`; data construction and review in
`tests/test_dataset.py`. Transformer-dependent tests skip if unavailable.
Grounding, evidence, reranking, patch export and ablations share
`tests/test_proposed.py`. The CUDA test requires `RCR_TEST_CUDA=1`.
