# Referential Composition Retrieval

Research code and benchmark for **Referential Composition Retrieval (RCR)**.
A query combines a reference image, Subject descriptions and a requested change.
The method retrieves images that preserve the referenced identities and satisfy
that change.

The proposed RCR model injects aligned target evidence into individual person
tokens and reasons jointly with ordered Subject-pair tokens. One CLS readout
provides the context score; native FAFA binding and identity coverage complete
the fine score. Context reads the existing native person tokens using the
composed Subject condition. The CLIP scene stays at 49 patches. See the
[method and formulas](docs/proposed_method.md).

```text
dataset -> feature caches -> training -> retrieval -> evaluation
```

## Setup

Use Python 3.11 or 3.12. Install separate environments for the proposed method
and frozen person encoder:

```bash
PYTHON=python3.11 bash scripts/setup.bash proposed
PYTHON=python3.11 bash scripts/setup.bash person-encoder
```

Prepare the data using the [dataset guide](dataset/README.md). Set local data,
cache and output paths in [configs/proposed.yaml](configs/proposed.yaml).
Frozen encoder assets are configured in
[configs/person_encoder.yaml](configs/person_encoder.yaml).
Raw images and pretrained assets are stored separately from the repository.

## Run

The validation workflow prepares assets, builds or reuses caches, trains the
model and selects a checkpoint. Run test after validation selection completes:

```bash
bash scripts/methods/proposed.bash val
bash scripts/methods/proposed.bash test
```

Continue an interrupted training run with its saved configuration:

```bash
.venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml --resume
```

Outputs are written under `output.dir`. Fresh training first writes the base
stage to `output.dir/base`, then initializes matching refinement from its best
post-warmup `matching_seed.pt`. The base `best.pt` still records the best of all
evaluated epochs, including warmup. The final `best.pt` and `selected.yaml` live
directly in `output.dir`;
`last.pt` saves the current refinement optimizer, RNG and progress.

To start directly from an existing trained v6/v7 checkpoint, retain its sibling
`tokenizer` directory and use a new output directory:

```bash
.venv-proposed/bin/python tools/run.py train \
  --config configs/proposed.yaml \
  --init-checkpoint runs/baseline/best.pt \
  --set output.dir=runs/proposed-matching
```

There is one main architecture, `fafa-aligned-pair-cls-v7`: native person context
tokens, crop-normalized Subject ownership, `subject_mean` FAFA pooling, and an
independent fine matching head. The original identity head supplies coarse
retrieval. During base training the matching head follows the original head;
during refinement only the matching head learns, while all baseline modules
remain frozen in evaluation mode.

Refinement uses supervised one-to-one identity-or-null assignments with a
structured margin. Full positives and same-ID retrieval negatives both supply
correct identity correspondences. Only confirmed identity absence is a null
label; ambiguous crops and missing detections are excluded. Inference keeps one
Hungarian assignment shared by FAFA binding, coverage and context. Both stages
calibrate the complete configured coefficient grid on validation. Refinement
also calibrates its zero-update model, which remains eligible as the best
checkpoint. Test uses the winning checkpoint and coefficients unchanged.

Base training retains grounding, identity, coarse, state, semantic-context and
hinge rejection objectives. The unused direction-swap loss and alternate owner,
pooling, legacy model variants and rejection-loss branches are removed.
Compatible v6 weights can initialize refinement or be evaluated by copying their
identity head into the matching head without a training update. See the
[run guide](docs/proposed_runs.md) for complete commands and resume behavior.

## Documentation

| Guide | Contents |
| --- | --- |
| [Method](docs/proposed_method.md) | Model overview and training objectives |
| [Run guide](docs/proposed_runs.md) | Configuration, training, resume and retrieval |
| [GPU performance](docs/gpu_performance.md) | CPU/GPU transfers, synchronization, cache budgets and profiling |
| [Feature contracts](docs/feature_contracts.md) | Encoder, cache and checkpoint compatibility |
| [Cache guide](docs/detection_cache.md) | Cache preparation and reuse |
| [Benchmark protocol](docs/benchmark_protocol.md) | Galleries, positives, metrics and split usage |
| [Reports](docs/experiments.md) | Evaluation and result export |
| [Dataset](dataset/README.md) | Data layout and construction |
| [Annotation UIs](labelstudio/README.md) | Text review and positive selection |
| [Annotation audit](docs/full_positive_audit.md) | Integrity checks and review workflow |
| [Scripts](scripts/README.md) | Environments and command reference |

## Development

Core code lives in `src/rcr/`; command entry points are in `tools/`, workflow
scripts in `scripts/`, and tests in `tests/`.

```bash
bash scripts/setup.bash dev
.venv-dev/bin/python -m pytest -q
.venv-dev/bin/python -m ruff check src tools tests labelstudio
.venv-dev/bin/python -m ruff format --check src tools tests labelstudio
```
