# Training and running the proposed model

Run commands from the repository root with the `proposed` environment. Set the
image, annotation, cache and output paths in the
[proposed config](../configs/proposed.yaml).

```bash
bash scripts/setup.bash proposed
PY=.venv-proposed/bin/python
CONFIG=configs/proposed.yaml
RUN=runs/proposed-$(date +%Y%m%d-%H%M%S)

$PY -m tools.run prepare --config "$CONFIG"           # BPJDet-S + SigLIP 2
$PY -m tools.run build-cache --config "$CONFIG"       # detections, crops, scene, text
$PY -m tools.run prepare-supervision --config "$CONFIG"
$PY -m tools.run train --config "$CONFIG" --set "output.dir=$RUN" "checkpoint=$RUN/best.pt"
$PY -m tools.run run --config "$RUN/selected.yaml" --split val
```

`build-cache` stages are `detections`, `crops`, `scene` and `text`
([cache guide](detection_cache.md)). `cache.splits` selects the galleries the
crop and scene caches must cover; references of those splits also receive ROI
evidence for the fallback grounding. `cache.crop_sources` lists compatible
crop caches (for example the verified pilot cache) whose images are reused when
their image ID, detection boxes, head boxes, head mask and slot order match.

## Training

`train` fits identity D, the residual selector and the TRAIN calibration, then
retrieves VAL with the locked recipe and writes `best.pt`, `selected.yaml`,
`selected/val/{rankings.pt,run.json,metrics.json}` and `validation.json`. The
fallback grounding weights come from `model.grounding_checkpoint` and are
verified against `model.grounding_checkpoint_sha256` (seed 0:
`runs/rcr-siglip2-pilot-20261205/current-seed0/best.pt`; seed 21:
`gate0-seed21/best.pt`; copy the file to `checkpoints/grounding/` for a
self-contained run). The recipe for `train.seed` is read from
`recipe.seeds`.

Completed stages are stored under `stages/` with a signature of the source,
TRAIN data, caches and settings. `train --resume` reuses matching stages and
rejects changed inputs.

`train --import-locked` builds the official checkpoint from the locked pilot
artifacts listed in `locked:` after checking every SHA-256 link (D lock →
projections and grounding checkpoint; selector fit → selectors; round-3 →
round-1 lock; synchronized lock → D lock):

```bash
for SEED in 0 21; do
  $PY -m tools.run train --import-locked --config "$CONFIG" \
    --set train.seed=$SEED "output.dir=runs/d-a4-locked/seed-$SEED"
done
```

`calibrate --set checkpoint=PATH output.dir=DIR` refits the TRAIN calibration
of an existing checkpoint without changing its weights.

## Retrieval and evaluation

```bash
$PY -m tools.run run --config "$RUN/selected.yaml" --split val
$PY -m tools.run run --config "$RUN/selected.yaml" --split test   # final locked run only
$PY -m tools.run evaluate --config "$RUN/selected.yaml" --split val
$PY -m rcr.proposed.replay "$RUN/selected/val/rankings.pt" --output-dir "$RUN/replay"
$PY tools/report.py --split val --run "proposed=$RUN/selected/val"
```

`retrieve` validates the checkpoint architecture (`siglip2-d-a4`), format,
content fingerprint, encoders, detector and feature policies against the
configuration and caches. TEST retrieval additionally requires the
validation-selected checkpoint SHA-256, VAL fingerprint and recipe recorded in
`selected.yaml`. Rankings use score schema 8 and contain every non-reference
gallery image exactly once. `rcr.proposed.replay` recomputes `S_D`, `R` and
`S_final` from the saved tensors and checks the order.

## Parity replay of the locked pilot

`scripts/experiments/d_a4_parity/replay.py` rebuilds D + A4 on the archived
DEV 128, CONFIRM 188 and VAL 325 cohorts through the production scorer with
fixed export, query IDs, gallery order, Top-500 and coarse D. See
[its README](../scripts/experiments/d_a4_parity/README.md).
