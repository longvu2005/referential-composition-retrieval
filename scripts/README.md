# Workflows and commands

`tools/` provides individual commands and `scripts/` sequences them into workflows.
Both use the implementations in `src/rcr/`. Run direct Python commands from the
repository root after installing the package.

## Environments

Setup selects a supported Python interpreter (3.11 or 3.12). Set `PYTHON` to
choose one explicitly.

```bash
bash scripts/setup.bash proposed
```

Setup creates `.venv-<name>` and installs its requirements. Other environments
include `dataset`, `dataset-clip`, `evaluation` and `dev`. Rerun setup to complete
an interrupted installation.

The proposed environment runs every stage: BPJDet-S, the frozen SigLIP 2
towers, training, retrieval and evaluation. FAFA, FDA and CLIP are not
dependencies of the proposed method. Set `PYTHON` to select another
interpreter for a workflow.

## Dataset workflows

| Command | Stage |
| --- | --- |
| `bash scripts/data/prepare_review.bash` | Select records and prepare text review |
| `bash scripts/data/prepare_positives.bash` | Prepare positive selection tasks |
| `bash scripts/data/finalize.bash --version "${DATASET_VERSION:?Set the dataset version}"` | Normalize decisions and build the export with the chosen dataset version |

Complete the manual annotation stage between preparation steps. See the
[dataset guide](../dataset/README.md) and [annotation UIs](../labelstudio/README.md).

## Proposed method

```bash
bash scripts/methods/proposed.bash val
bash scripts/methods/proposed.bash test
```

The launcher reads `configs/proposed.yaml`. Validation prepares assets, builds
caches and trains with checkpoint selection. Test reads the selected
configuration under `output.dir`. Use the Python CLI for individual stages and
custom configurations.

| `python -m tools.run` command | Purpose |
| --- | --- |
| `prepare` | Fetch BPJDet-S and the pinned SigLIP 2 towers |
| `build-cache` | Build or reuse detections, crops, scene and text caches |
| `prepare-supervision` | Align TRAIN head identities to detection slots |
| `train` | Train D + A4 on TRAIN; `--resume` reuses completed stages, `--import-locked` imports the locked pilot artifacts |
| `retrieve` | Generate rankings |
| `evaluate` | Evaluate saved rankings |
| `run` | Retrieve and evaluate a split |
| `calibrate` | Refit TRAIN calibration for `checkpoint` into `output.dir` |

Each command takes `--config`. Pass `--set key=value` to override a key present
in that YAML.
See the [run guide](../docs/proposed_runs.md) for examples and outputs.

## Reports

```bash
.venv-proposed/bin/python tools/report.py --split val
.venv-proposed/bin/python tools/report.py --split test
```

Reports export saved metrics to CSV, Markdown and LaTeX. See the
[reporting guide](../docs/experiments.md) for input paths and options.
