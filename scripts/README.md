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
bash scripts/methods/proposed.bash grounding
bash scripts/methods/proposed.bash rerank
bash scripts/methods/proposed.bash ablation no-apsi
bash scripts/methods/proposed.bash ablation all
```

The launcher reads `configs/proposed.yaml`. Validation prepares assets, builds
caches and trains with checkpoint selection. Test reads the selected
configuration under `output.dir`. Use the Python CLI for individual stages and
custom configurations.

`grounding` fits learned reference membership. `rerank` trains and evaluates
the main stage-2 model on VAL; `ablation <name>` selects one registered
replacement, and `ablation all` runs the main model followed by all ablations.
`build-evidence` creates the frozen stage-2 inputs at the paths in `evidence`.
Run it after coarse and learned grounding, before `rerank` or an ablation.
Evidence defaults to `cache/proposed/stage2/{bank,crops,views,patches}/`.
Reranker models and metrics go to
`runs/proposed/stage2/<name>/`, with `apsi` for the main model. Membership
artifacts go to `runs/proposed/stage2/grounding/`. Set `CONFIG` for a custom stage-2
configuration and `EXTRA="wandb.mode=offline"` for overrides.

| `python -m tools.run` command | Purpose |
| --- | --- |
| `prepare` | Fetch BPJDet-S and the pinned SigLIP 2 towers |
| `build-cache` | Build or reuse detections, crops, scene and text caches; `--cache-stage text` builds text independently |
| `prepare-supervision` | Align TRAIN head identities to detection slots |
| `train` | Fit grounding, identity D, selector and calibration on TRAIN. `--resume` continues from `last.pt`. |
| `retrieve` | Generate rankings |
| `evaluate` | Evaluate saved rankings |
| `run` | Retrieve and evaluate a split |
| `calibrate` | Refit TRAIN calibration for `checkpoint` into `output.dir` |
| `train-grounding` | Fit learned member sets on TRAIN and predict the configured splits |
| `build-evidence` | Build frozen banks, Subject views and APSI patches; `--part`, `--split` and `--check` control the build |
| `train-rerank` | Train stage 2 using `rerank.model` and `rerank.train` |
| `evaluate-rerank` | Evaluate stage 2 using `rerank.evaluate`; `--split` overrides its split |

Each command takes `--config`. Pass `--set key=value` to override a key present
in that YAML.
All commands require `method: proposed`. Stage-2 TEST is refused unless
`rerank.evaluate.allow_test=true` is explicitly set for a locked final run.
See the [full command sequence](../README.md#full-command-sequence) and
the [run guide](../docs/proposed_runs.md) for examples and outputs.

## Reports

```bash
.venv-proposed/bin/python tools/report.py --split val
.venv-proposed/bin/python tools/report.py --split test
```

Reports export saved metrics to CSV, Markdown and LaTeX. See the
[reporting guide](../docs/experiments.md) for input paths and options.
