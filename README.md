# Referential Composition Retrieval

Research code and benchmark for **Referential Composition Retrieval (RCR)**.
A query combines a reference image, Subject descriptions and a requested change.
The method retrieves images that preserve the referenced identities and satisfy
that change.

The proposed RCR model injects aligned target evidence into individual person
tokens and reasons jointly with ordered Subject-pair tokens. A CLS readout
provides the context score. Native FAFA binding and identity coverage complete
the fine score. FDA selects native target body tokens. For context, each matched
person uses pooled body and observed-head features to read the composed query,
then the full target scene with a box-relative geometry bias. See the
[method and formulas](docs/proposed_method.md).

```text
dataset -> feature caches -> training -> retrieval -> evaluation
```

## Setup

Run setup from the repository root with a supported Python interpreter
(3.11 or 3.12). The setup script selects one automatically and accepts
`PYTHON` to choose an interpreter.

```bash
bash scripts/setup.bash proposed
bash scripts/setup.bash person-encoder
```

Prepare the data using the [dataset guide](dataset/README.md). Set local data,
cache and output paths in [configs/proposed.yaml](configs/proposed.yaml).
Frozen encoder assets are configured in
[configs/person_encoder.yaml](configs/person_encoder.yaml).
Raw images and pretrained assets are stored separately from the repository.

## Run

The workflow script reads `configs/proposed.yaml`. Validation prepares assets,
builds or reuses caches, trains the model and selects a checkpoint. Run test
after validation selection completes.

```bash
bash scripts/methods/proposed.bash val
bash scripts/methods/proposed.bash test
```

Training warms up grounding, identity retrieval and state, then enables context
supervision in the same run. SigLIP 2 Base/16-256 supplies scene and global
image features. LoRA adapts the matching SigLIP 2 text tower
according to `model.text_lora`. One identity head serves coarse retrieval and
the partial Hungarian assignment shared by FAFA binding, coverage and context.

`output.dir` holds `best.pt`, `selected.yaml` and the resumable `last.pt`.
Use the Python CLI for a custom YAML or to resume with the saved training
configuration. See the [run guide](docs/proposed_runs.md) and
[feature contracts](docs/feature_contracts.md).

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
