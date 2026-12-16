# WhoWeave

Referential Composition Retrieval (RCR) finds images that keep the people
referred to in a reference image while satisfying a requested change. A query
names one person, a group, two people, or a directed relation between two people.

WhoWeave scores each gallery image by asking whether each condition holds for the
right person. It has five stages:

1. **Detection and features.** BPJDet finds people. Frozen SigLIP 2 encodes crops,
   images and text.
2. **Grounding.** A learned matcher assigns reference detections to each Subject.
3. **Initial retrieval.** Identity and caption scores rank the whole gallery.
4. **Subject reader.** A TRAIN-fitted reader gives each Subject its own condition vector.
5. **Reranking.** Adaptive Person-Scene Interaction (APSI) combines identity,
   appearance and scene evidence from the same candidate person over the top 500.

The [method guide](docs/whoweave_method.md) gives the equations and the file that
implements each one.

## Results

Three independent pipelines (seeds 0, 7, 21), mean ± sample standard deviation, in percent.

| Split | Full-mAP | Macro Full-mAP | ID-R@1 |
| --- | ---: | ---: | ---: |
| VAL | 71.07 ± 0.15 | 65.28 ± 0.21 | 86.03 ± 0.42 |
| TEST | 76.19 ± 0.39 | 72.51 ± 0.50 | 86.03 ± 0.54 |

Full tables with all ablations: [VAL](results/official/whoweave-main/paper-val.md),
[TEST](results/official/whoweave-main/paper-test.md). TEST was also evaluated during
earlier development; see the [TEST history](docs/whoweave_test_history.md).

## Install

Python 3.11 or 3.12, from the repository root:

```bash
bash scripts/setup.bash whoweave
```

Place the images as described in the [dataset guide](dataset/README.md), then set
data, cache and output paths in [configs/runtime/local.yaml](configs/runtime/local.yaml).
Model settings are in [configs/whoweave.yaml](configs/whoweave.yaml). The reported
runs used one NVIDIA RTX 4060 with 8 GB.

## Run the main pipeline

```bash
# One seed: features, training, VAL, checkpoint lock, TEST
ALLOW_TEST=1 bash scripts/whoweave.bash seed 0
ALLOW_TEST=1 bash scripts/whoweave.bash seed 7
ALLOW_TEST=1 bash scripts/whoweave.bash seed 21

# Combine the three seeds
bash scripts/whoweave.bash seeds-report
```

Without `ALLOW_TEST=1`, a seed stops after VAL and its checkpoint lock. Every
stage resumes when the command is repeated. See the [run guide](docs/whoweave_runs.md).

## Run the ablations

The study has 14 reranker arms and 5 grounding arms. It reuses the trained main
pipelines, so complete the three main seeds first.

```bash
export RUNTIME_CONFIG="$PWD/configs/runtime/local.yaml"

# Train every arm, evaluate VAL, write the VAL tables and lock the study
.venv-whoweave/bin/python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute

# Evaluate the locked study on TEST
ALLOW_TEST=1 .venv-whoweave/bin/python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute --include-locked-test
```

To run selected arms on VAL only:

```bash
bash scripts/whoweave.bash ablation without-apsi
bash scripts/whoweave.bash grounding-ablation without-count-prior
```

[configs/sigir_matrix.json](configs/sigir_matrix.json) lists every arm and comparison.
The [ablation guide](docs/whoweave_controls.md) explains what each one changes.

## Repository

| Path | Contents |
| --- | --- |
| `src/rcr/whoweave/` | Grounding, retrieval, Subject reader, reranker and ablations |
| `src/rcr/common/`, `src/rcr/evaluation/` | Data loading, provenance checks and metrics |
| `src/rcr/dataset/` | Query text helpers, plus dataset preparation code kept so the published source checksum still verifies |
| `configs/` | Model settings, machine paths and the ablation study |
| `scripts/`, `tools/` | Pipeline driver, stage commands and reports |
| `dataset/` | Benchmark annotations and splits |
| `results/` | Published metrics and tables |
| `docs/` | Method, protocol and run guides |
| `tests/` | CPU tests on synthetic inputs |

## Tests

```bash
bash scripts/setup.bash dev
PYTHONPATH=src:. .venv-dev/bin/python -m pytest -q tests
```

The tests need no GPU and download no weights.

## License

No license has been chosen yet.
