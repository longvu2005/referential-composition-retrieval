# Training and running the proposed model

Run commands from the repository root with a supported Python 3.11 or 3.12
environment. Set the image, annotation, cache and output paths in the
[proposed config](../configs/proposed.yaml).

```bash
CONFIG=configs/proposed.yaml
bash scripts/setup.bash proposed
bash scripts/setup.bash person-encoder
.venv-proposed/bin/python -m tools.run prepare --config "$CONFIG"
.venv-proposed/bin/python -m tools.run build-cache --config "$CONFIG"
.venv-proposed/bin/python -m tools.run train --config "$CONFIG"
```

Use the configured CUDA device and frozen caches during train and retrieval.
The cache CLI supports independent `detections`, `scene`, `text`,
`fafa-image` and `fafa-query` builds. See [cache preparation](detection_cache.md).
Existing compatible detection and FAFA format-8 assets can be reused.

## Training stages

Stage A runs for `train.context_warmup_epochs`. It trains only grounding
and the shared ID head with their projections. Warm-up sampling draws Full
Positives, same-ID images, annotated partial-ID images and random images in
TRAIN. The identity crop sampler keeps its cross-image positive and hard crop
quotas.

Stage B freezes the entire matching base and uses it to shortlist and assign
people in TRAIN. `frozen_candidates.pt` stores fixed assignments, coverage and
coarse scores. `hard_negatives.json` records eligible reviewed semantic
candidates. The canonical export's review scope is its same-ID gallery. For a
narrower export set `data.positive_catalog` to the reviewed candidate catalog.
The miner excludes disputed candidates and uses only covered candidates
for the raw context objective. Verified TRAIN rows in
`final/context_pairs.jsonl` provide text contrasts. Their provenance binds
each rewrite to the exact public instruction, reference and target seed.

Grounding acceptance and the score coefficients are fitted from TRAIN. An
optional `train.calibration` grid supplies coverage and context coefficient
candidates. `context_scale.json` records the fitted TRAIN values. VAL runs at
the configured interval during Stage B and at the final epoch. Checkpoint
selection uses the mean of overall and macro-case Full-mAP.

```bash
RUN_DIR=runs/proposed
.venv-proposed/bin/python -m tools.run train --config "$RUN_DIR/config.yaml" --resume
```

Resume loads `last.pt` and verifies the source, numerical runtime, configuration,
training inputs and SHA-256 of the frozen assignments. To start a fresh Stage B
from weights of the same architecture, use `--warmup-base CHECKPOINT` with a
new output directory. The checkpoint must match the TRAIN data and feature
signatures.

## Retrieval and evaluation

```bash
.venv-proposed/bin/python -m tools.run run --config "$RUN_DIR/selected.yaml" --split val
.venv-proposed/bin/python -m tools.run run --config "$RUN_DIR/selected.yaml" --split test
```

The `run` command executes retrieval and evaluation in separate processes.
Use `evaluate` to score existing rankings without running retrieval. With
scheduled evaluation disabled, use the saved `config.yaml` and its `last.pt`
to retrieve VAL. The offline `calibrate` command selects among complete VAL
artifacts with the frozen TRAIN calibration. Set the artifact paths in
[calibration.yaml](../configs/calibration.yaml).

```bash
.venv-proposed/bin/python -m tools.run calibrate --config configs/calibration.yaml
.venv-proposed/bin/python -m rcr.proposed.replay "$RANKINGS" --output-dir "$REPLAY_DIR"
.venv-proposed/bin/python tools/report.py --split val --run "proposed=$RUN_DIR/selected/val"
```

`best.pt`, `selected.yaml` and `selected/val/` record validation selection.
`last.pt` is the resumable checkpoint. `history.jsonl` records loss and
pair counts. `performance.json` records per-epoch wall time and CUDA peak
allocation/reservation. Finalized data stays in its existing directories.
