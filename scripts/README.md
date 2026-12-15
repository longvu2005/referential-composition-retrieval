# Workflows and commands

`tools/` provides individual commands and `scripts/` sequences them into workflows.
Both use the implementations in `src/rcr/`. Run direct Python commands from the
repository root after installing the package.

## Environments

Setup selects a supported Python interpreter (3.11 or 3.12). Set `PYTHON` to
choose one explicitly.

```bash
bash scripts/setup.bash whoweave
```

Setup creates `.venv-<name>` and installs its requirements. Other environments
include `dataset`, `dataset-clip`, `evaluation` and `dev`. Rerun setup to complete
an interrupted installation.

The WhoWeave environment runs every stage: BPJDet-S, the frozen SigLIP 2
towers, training, retrieval and evaluation. FAFA, FDA and CLIP are not
dependencies of WhoWeave. Set `PYTHON` to select another
interpreter for a workflow.

## Dataset workflows

| Command | Stage |
| --- | --- |
| `bash scripts/data/prepare_review.bash` | Select records and prepare text review |
| `bash scripts/data/prepare_positives.bash` | Prepare positive selection tasks |
| `bash scripts/data/finalize.bash --version "${DATASET_VERSION:?Set the dataset version}"` | Normalize decisions and build the export with the chosen dataset version |

Complete the manual annotation stage between preparation steps. See the
[dataset guide](../dataset/README.md) and [annotation UIs](../labelstudio/README.md).

## WhoWeave

```bash
# For an authorized main campaign only
for seed in 0 7 21; do ALLOW_TEST=1 bash scripts/whoweave.bash seed "$seed"; done
bash scripts/whoweave.bash seeds-report

# Start here for ablations of an already completed campaign
python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute
# After separate authorization for the final locked stage
ALLOW_TEST=1 python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute --include-locked-test
```

`seed <0|7|21>` completes one main-only train → VAL → seed lock → gated TEST
chain. `seeds-report` aggregates the three main seeds without requiring ablations.
Source/config/runtime are pinned across seeds and resumes.
The driver separates TRAIN/VAL ablations, locking and final TEST. `train` prepares shared frozen caches, then
completes each independent pipeline in `pipeline.seeds: [0,7,21]`. Grounding,
coarse, scene basis, Subject reader and reranker all use the same seed and separate directories
under `runs/official/whoweave-shared-anonymized-v1/seed-<s>/`. `val` evaluates selected models. Gated `test`
verifies the matrix lock and reuses completed main bundles and TEST evidence.
The [study queue](../docs/sigir_matrix.md) fits 14 reranker arms per seed,
each with the same 20-epoch protocol, then five standalone grounding arms.
Generic `ablation` and `grounding-ablation` commands remain available for VAL.

`PYTHON` defaults to `.venv-whoweave/bin/python`, `CONFIG` to
`configs/whoweave.yaml`, and `EXTRA` accepts dotted overrides such as
`wandb.mode=offline`. Individual learned stages take `--seed s`. The canonical
environment lock must be populated before official execution. See the
[run guide](../docs/whoweave_runs.md) for resume and evidence reuse.

Immutable results are published to `results/official/whoweave-shared-anonymized-v1/<split>/seed-<s>/` and
`results/official/whoweave-shared-anonymized-v1/ablations/<name>/<split>/seed-<s>/`. Reports contain all three
independent pipelines, Mean ± sample Std (ddof=1), selected checkpoint hashes,
full selection tables and paired per-seed ablation deltas.

| `python -m tools.run` command | Purpose |
| --- | --- |
| `prepare-assets` | Fetch BPJDet-S and the pinned SigLIP 2 towers |
| `build-features` | Build or reuse detections, crops, scene and text caches; `--part text` builds text independently |
| `build-identity-supervision` | Align TRAIN head identities to detection slots |
| `train-coarse` | Fit TRAIN identity projections with OOF membership. Select by VAL CandidateRecall@K and earliest epoch. `--resume` continues from `last.pt`. |
| `retrieve-coarse` | Generate the full stable S_init order and shortlist |
| `evaluate-coarse` | Evaluate saved rankings |
| `run-coarse-evaluation` | Retrieve and evaluate a split |
| `train-grounding` | TRAIN full/fold fits, VAL epoch selection and aligned OOF prediction |
| `predict-grounding` | Public TEST predictions from the locked selected model; no fitting |
| `fit-evidence` | Export selected parameters, build the TRAIN candidate bank, encode shared sentences and fit the TRAIN scene basis |
| `build-evidence` | Build frozen caption/count banks, shared sentences and APSI scene tokens. `--part`, `--split` and `--compare-with` control the build |
| `train-role-reader` | Five identity/album-disjoint TRAIN readers select one E, refit full TRAIN and freeze Subject views |
| `train-reranker` | Fit or verify TRAIN normalization, then train direct rho using `rerank.model` and `rerank.train` |
| `evaluate-reranker` | Evaluate stage 2 using `rerank.evaluate`; `--split` overrides its split |

Each command takes `--config`. Pass `--set key=value` to override a key present
in that YAML.
All commands require `method: whoweave`. Stage-2 TEST is refused unless
the driver supplies its TEST gate record and `rerank.evaluate.allow_test=true`.
Flags alone do not authorize TEST. Evaluate the main split before its ablations.
See the [run commands](../README.md#run) and
the [run guide](../docs/whoweave_runs.md) for examples and outputs.

## Reports

```bash
.venv-whoweave/bin/python tools/report.py --split val --run "whoweave=$RUN_DIR/selected/val"
```

Set `RUN_DIR` to an existing coarse run. Reports export saved coarse evaluator
metrics to CSV, Markdown and LaTeX; stage-2 JSON/NPZ comes from the driver. See the
[reporting guide](../docs/experiments.md) for input paths and options.

Offline synthetic reproduction, table rebuild and prediction re-evaluation:
[reproduction guide](../docs/whoweave_reproduction.md). These do not include real TEST.
