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
$PY tools/run.py train --config "$CONFIG"
```

`build-cache` stages are `detections`, `crops`, `scene` and `text`
([cache guide](detection_cache.md)). `cache.splits` selects the galleries the
crop and scene caches must cover; references of those splits also receive ROI
evidence for the fallback grounding. `cache.crop_sources` lists compatible
crop caches (for example the verified pilot cache) whose images are reused when
their image ID, detection boxes, head boxes, head mask and slot order match.

## Training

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
