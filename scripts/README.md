# Commands

`scripts/whoweave.bash` runs complete workflows. `tools/run.py` runs one stage.

| Driver command | Work |
| --- | --- |
| `seed <0\|7\|21>` | One complete main pipeline: train, VAL, lock, then TEST with `ALLOW_TEST=1` |
| `seeds-report` | Combine the three main seeds on VAL and TEST |
| `train` | Train the main pipeline for all seeds |
| `val` | Evaluate the selected main checkpoints on VAL |
| `ablation <name\|all>` | Train and evaluate reranker arms on VAL |
| `grounding-ablation <name\|all>` | Train grounding arms |
| `lock`, `test` | Used by `tools/sigir.py` to lock the study and evaluate it on TEST |

| Variable | Default |
| --- | --- |
| `PYTHON` | `.venv-whoweave/bin/python` |
| `CONFIG` | `configs/whoweave.yaml` |
| `RUNTIME_CONFIG` | `configs/runtime/local.yaml` |
| `EXTRA` | Empty; accepts dotted overrides such as `wandb.mode=offline` |

| `tools/run.py` stage | Work |
| --- | --- |
| `prepare-assets` | Download BPJDet-S and SigLIP 2 at pinned revisions |
| `build-features` | Detections, crops, image features and caption vectors |
| `train-grounding` | Fit the reference grounder on TRAIN and its five folds |
| `train-coarse` | Fit the identity projections |
| `fit-evidence`, `build-evidence` | Fit the TRAIN scene basis and build the shortlists and reranker inputs |
| `train-role-reader` | Fit the Subject reader |
| `train-reranker`, `evaluate-reranker` | Train and evaluate the reranker |

`scripts/setup.bash whoweave` installs the method environment and
`scripts/setup.bash dev` the test environment. Set `PYTHON` to choose the interpreter.
See the [run guide](../docs/whoweave_runs.md) for details.
