# Referential Composition Retrieval

## Task

Referential Composition Retrieval (RCR) retrieves images that preserve the
identities described in a reference image and satisfy a requested change.
Queries can refer to individuals, groups, two Subjects, or directed relations.

## Method

coarse uses BPJDet-S body/head detections and frozen SigLIP 2 features to rank
the full gallery with identity D, caption evidence and Bound Hybrid Context
(A4). Learned grounding assigns exclusive reference member sets to Subjects.
The evidence builder freezes Top-K lists, those memberships, Subject condition
views, crops and scene patches. Stage 2 binds identity and condition evidence
to the same candidate person, mixes crop and person-anchored scene evidence
with APSI, and learns `S = S_D + rho([z; d])` over the D base score.
Person pooling uses `[sum(e)/(n+1); max(e)]`; `d` contains four D image
components plus `log(1 + people)`. The implementation and
ablations live in `src/rcr/proposed/`; see the [method](docs/proposed_method.md).

```text
coarse (D + A4) → learned grounding → frozen evidence → stage 2 (APSI) → retrieval
```

## Results

Canonical VAL results (%) copied from the [results record](results/README.md).
**Official TEST is pending.** Fit seeds are 0/7/21; paired confidence intervals
use album bootstrap resampling. The results record contains the archived
measurements, reproduction details and full ablations.

| canonical VAL | Full | Macro | IND | GROUP | DUAL | REL | Same-ID AP | ID-R@1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D+A4 (coarse, same bank) | 61.18 | 54.03 | 65.08 | 51.19 | 48.51 | 51.35 | – | 82.05 |
| G-core | 70.19 | 64.75 | 73.20 | 63.32 | 64.47 | 58.00 | 79.74 | 85.28 |
| **APSI-np** | **70.84** | **65.43** | 73.86 | 63.00 | **66.44** | 58.43 | 80.61 | 84.61 |
| Δ APSI-np − G-core | **+0.65 [0.13, 1.20]** | +0.68 | +0.65 [−0.03, 1.36] | −0.31 | **+1.97 [0.73, 4.45]** | +0.43 | **+0.87 [0.57, 1.23]** | −0.67 |

## Setup

Use Python 3.11 or 3.12 from the repository root:

```bash
bash scripts/setup.bash proposed
PY=.venv-proposed/bin/python
CONFIG=configs/proposed.yaml
```

Prepare the [dataset](dataset/README.md), then set local paths in
[the configuration](configs/proposed.yaml). Raw images and pretrained assets
are supplied separately. The nine learned SGTS position weights are included
in `evidence.subject_views.ownership_weights`. All stages use this one
configuration.

## Full command sequence

```bash
# Fetch pretrained assets, then build frozen gallery and text features.
$PY tools/run.py prepare --config "$CONFIG"
$PY tools/run.py build-cache --config "$CONFIG"
# Text features can also be built or extended independently.
$PY tools/run.py build-cache --config "$CONFIG" --cache-stage text

# Train the two coarse seeds at the paths used by rerank.coarse_checkpoint.
for seed in 0 21; do
  $PY tools/run.py train --config "$CONFIG" \
    --set "train.seed=$seed" "output.dir=checkpoints/coarse/seed-$seed"
done

$PY tools/run.py train-grounding --config "$CONFIG"
$PY tools/run.py build-evidence --config "$CONFIG"
$PY tools/run.py train-rerank --config "$CONFIG"
$PY tools/run.py evaluate-rerank --config "$CONFIG" --split val

# Train/evaluate one ablation, or the main model and all registered ablations.
bash scripts/methods/proposed.bash ablation no-apsi
bash scripts/methods/proposed.bash ablation all
```

coarse writes `best.pt`, `last.pt`, `selected.yaml` and selected VAL rankings
under each output directory. Grounding writes out-of-fold TRAIN memberships
and full-TRAIN predictions for VAL. `build-evidence` creates the frozen inputs
named by `evidence`; it can build individual parts or compare a fresh bundle
with an existing one using `--check`. Stage 2 writes models and VAL metrics to
`runs/proposed/stage2/apsi/`. TEST evidence and evaluation require explicit
opt-in after the recipe is locked. See [running and resume](docs/proposed_runs.md).

The `val` launcher prepares, caches and trains one coarse run using the
configured `output.dir`. `grounding` fits memberships and `rerank` trains and
evaluates stage 2 once its evidence exists. The coarse checkpoint paths must
match the trained runs before building evidence.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/rcr/proposed/features/` | Frozen SigLIP 2 and BPJDet feature caches and encoders |
| `src/rcr/proposed/coarse/` | D + A4 full-gallery retrieval, training, calibration and VAL selection |
| `src/rcr/proposed/grounding/` | Learned reference set membership |
| `src/rcr/proposed/evidence/` | Frozen Top-K banks, Subject views and APSI patch caches |
| `src/rcr/proposed/rerank/` | Residual APSI model, fitting and evaluation |
| `src/rcr/proposed/ablation/` | One module per ablation |
| `src/rcr/dataset/`, `dataset/` | Dataset construction code, documentation and data |
| `src/rcr/common/`, `src/rcr/evaluation/` | Shared contracts, I/O and benchmark evaluator |
| `configs/proposed.yaml` | Shared method and run configuration |
| `tools/`, `scripts/` | Individual commands and workflow launchers |
| `tests/` | Synthetic CPU flows, dataset tests and optional CUDA check |
| `results/` | Preserved research reports, specifications and numerical evidence |
| `docs/` | Method, protocol, cache and run documentation |
| `labelstudio/` | Annotation interfaces |

## Documentation

| Guide | Contents |
| --- | --- |
| [Method](docs/proposed_method.md) | Architecture, formulas and training objectives |
| [Run guide](docs/proposed_runs.md) | Complete pipeline, checkpoint selection and resume |
| [Evidence](src/rcr/proposed/evidence/README.md) | Frozen bank, Subject views and APSI patch construction |
| [Ablations](src/rcr/proposed/ablation/README.md) | Registered module replacements |
| [Results](results/README.md) | Locked VAL tables and research provenance |
| [Cache guide](docs/detection_cache.md) | Cache preparation and reuse |
| [Feature contracts](docs/feature_contracts.md) | Encoder, cache and checkpoint compatibility |
| [Package layout](docs/package_layout.md) | Reachability, module moves and removed-code inventory |
| [Benchmark protocol](docs/benchmark_protocol.md) | Gallery ordering, positives, metrics and splits |
| [GPU performance](docs/gpu_performance.md) | Cache budgets and execution settings |
| [Reports](docs/experiments.md) | Evaluation and table export |
| [Dataset](dataset/README.md) | Data layout and construction |
| [Annotation UIs](labelstudio/README.md) | Text review and positive selection |
| [Annotation audit](docs/full_positive_audit.md) | Integrity checks and review workflow |
| [Scripts](scripts/README.md) | Environments and command reference |

## Development

```bash
bash scripts/setup.bash dev
PYTHONDONTWRITEBYTECODE=1 .venv-dev/bin/python -m pytest -q -p no:cacheprovider
.venv-dev/bin/python -m ruff check src tools tests
```

The suite uses synthetic CPU inputs and local tiny encoder models; it downloads
no weights. Encoder-dependent tests skip if `transformers` is unavailable.
The CUDA contract test is opt-in with `RCR_TEST_CUDA=1`. Git-ignored local Modal
tests are outside the public suite.
