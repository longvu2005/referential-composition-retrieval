# Referential Composition Retrieval

Research code and benchmark for **Referential Composition Retrieval (RCR)**.
A query combines a reference image, Subject descriptions and a requested change.
The method retrieves images that preserve the referenced identities and satisfy
that change.

The proposed method is one architecture, **SigLIP 2 D + A4**. BPJDet-S finds
body/head slots. Frozen SigLIP 2 encodes each crop, the image and the public
text. A residual selector with a learned grounding fallback assigns reference
detections to Subjects. Two learned 768→256 crop projections (identity D) build
a full-gallery coarse ranking with the native caption cosine. Inside the
Top-500 one partial Hungarian assignment feeds coverage, matched identity,
identity confidence and the Bound Hybrid Context (A4). See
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
```

Prepare the data using the [dataset guide](dataset/README.md). Set local data,
cache and output paths in [configs/proposed.yaml](configs/proposed.yaml).
Raw images and pretrained assets are stored separately from the repository.
The archived FAFA-based architecture lives in
[archive/siglip2-subject-aligned](archive/siglip2-subject-aligned/README.md).

## Run

With TRAIN and VAL caches in place, train a new checkpoint from the repository
root.

```bash
.venv-proposed/bin/python tools/run.py train --config configs/proposed.yaml
```

The workflow script can also prepare assets, build caches and train from the
same configuration. Run the official test after validation selection.

```bash
bash scripts/methods/proposed.bash val
bash scripts/methods/proposed.bash test
```

Training initializes SubjectGrounding, the identity projections and the
residual selector from scratch. Each scheduled VAL checkpoint first calibrates
identity confidence, the fallback margin and A4 scale on TRAIN shortlists.
Training displays batch loss in the terminal and logs progress to W&B.

`output.dir` defaults to `runs/proposed-full-train`. It holds `last.pt` for
resume and `best.pt`, `selected.yaml` and `selected/val/` for VAL selection.
See the [run guide](docs/proposed_runs.md) and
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
