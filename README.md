# WhoWeave

Referential Composition Retrieval (RCR) retrieves images that preserve the people
identified in a reference image while satisfying a requested change. A query can
refer to an individual, a group, two Subjects, or a directed relation. The
[dataset guide](dataset/README.md) describes the public query and benchmark.

WhoWeave grounds reference Subjects, ranks the gallery by identity and caption,
and uses **Adaptive Person-Scene Interaction (APSI)** to score the Top-K.
Identity and condition evidence come from the same candidate person. Retrieval
uses no reference–candidate Hungarian assignment. Grounder decoding and
detection-to-GT alignment for supervision retain their solvers.
The [method guide](docs/whoweave_method.md)
maps the equations to their implementation; [ablations](src/rcr/whoweave/ablation/README.md)
select the scorer and condition evidence through the `ablation` key.

```text
images + public text → BPJDet / frozen SigLIP 2 → crops, image globals, text
TRAIN labels + reference features → ReferenceSetGrounder M → immutable member sets
M + features → S_init = 0.25 z_id + 0.75 z_caption → stable Top-K and tail
TRAIN pairs + five identity/album folds → frozen Subject condition views
Top-K + M + crops + Subject views + TRAIN-fit scene basis → z_person
d = [z_caption, log1p(valid detection count)]
S_final = rho([z_person; normalize_TRAIN(d)]) → stable Top-K sort + S_init tail
VAL / locked TEST evidence + fitted models → metrics per fit seed → Mean ± Std
```

Both text paths anonymize Subject mentions as `a person`, `another person`
or `a group of people`. The [canonical body](docs/whoweave_method.md#public-condition-text)
follows `a photo of` for retrieval and `a photo where` for the one shared
condition vector. A TRAIN-fitted reader adds per-Subject role differences for
crops and APSI. See [cache reuse and output paths](docs/whoweave_runs.md).

## Install

Use Python 3.11 or 3.12 from the repository root:

```bash
bash scripts/setup.bash whoweave
```

Prepare the [dataset](dataset/README.md) and set local paths in
[configs/whoweave.yaml](configs/whoweave.yaml). Raw images and pretrained assets
are supplied separately. The reference GPU is an **NVIDIA RTX 4060, 8 GB**.
The exact CPU goldens use **torch 2.5.1**, Python 3.12.2 and torchvision 0.20.1;
normal installation requirements are in `requirements/whoweave.txt`. Different
Torch kernels can round the final FP32 bits differently.

## Run

```bash
# For an authorized main campaign only
for seed in 0 7 21; do ALLOW_TEST=1 bash scripts/whoweave.bash seed "$seed"; done
bash scripts/whoweave.bash seeds-report

# Start here for ablations of an already completed campaign
python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute
# After separate authorization for the final locked stage
ALLOW_TEST=1 python tools/sigir.py --runtime "$RUNTIME_CONFIG" --execute --include-locked-test
```

`train` prepares shared frozen features, then runs each complete independent
pipeline for seeds **[0,7,21]**, with all learned outputs in
`runs/official/whoweave-shared-anonymized-v1/seed-<s>/`. Grounding selects at 5/10/15 of 15 epochs; coarse
selects at 3/7/10 of 10 sampling epochs (440 updates); five 30-epoch reader
curves select E on TRAIN, then refit full TRAIN for E epochs; reranking selects at
5/10/15/20 of 20 epochs. Budgets always complete. The main seed driver verifies its lock before
extending public TEST evidence. The study verifies and reuses those artifacts. The registered controls reuse the same seed-local frozen evidence.
Training is staged. Same-detection evidence is softly pooled, with no target
one-to-one assignment or hard conjunction. A separately fitted Subject reader supplies sentence-centered role differences
to crops and APSI; the global channel keeps the sentence vector. Five identity-
and album-disjoint folds select one reader epoch from TRAIN loss and provide OOF
TRAIN views. A full-TRAIN reader supplies public VAL/TEST views.
See [the run guide](docs/whoweave_runs.md) and
[phase dependencies](docs/whoweave_pipeline_audit.md). Python guards and the seed/matrix
manifest are described in the [TEST boundary](docs/whoweave_test_boundary.md).
Read the [prior TEST exposure timeline](docs/whoweave_test_history.md) before
claiming independent final evaluation.

Set `PYTHON`, `CONFIG` and whitespace-separated `EXTRA` overrides. The only seed
list is `pipeline.seeds`; `tools/run.py --seed s` resolves the matching artifact
paths. CPU smoke tests use synthetic frozen vectors and never download models.

## Results and reproducibility

Final unified-run measurements are pending. Evaluations automatically publish
`results/official/whoweave-shared-anonymized-v1/<split>/seed-<s>/{metrics.json,per-query.npz,manifest.json}`;
ablations use `ablations/<name>/<split>/seed-<s>/` in that tree. Every seed evaluates its own selected upstream models. Report **Mean ± sample
Std**, **n=3**, **ddof=1**, over independent pipeline seeds **[0,7,21]**.
`summary.md`, `.csv` and
`.json` are rebuilt explicitly for complete cohorts. Manifests pin inputs and refuse mixed
or overwritten runs. The [results guide](docs/whoweave_results.md) specifies
all fields and paired album-bootstrap comparisons. Historical measurements
remain in [results/experiments/](results/experiments/README.md).

The [benchmark protocol](docs/benchmark_protocol.md) defines positives, gallery
ordering and metrics. [Feature contracts](docs/feature_contracts.md) define cache
compatibility; [cache preparation](docs/detection_cache.md) covers construction;
[reporting](docs/experiments.md) covers exports of saved coarse rankings.

```bash
bash scripts/setup.bash dev
PYTHONPATH=src:. python3 -m pytest -q -p no:cacheprovider tests
python3 -m ruff check src tools tests labelstudio
python3 -m ruff format --check src tools tests labelstudio
```

CPU tests use synthetic inputs and never download weights. Tests requiring
`transformers` skip when it is absent. CUDA checks require `RCR_TEST_CUDA=1`.
Historical goldens are bit-exact only on their recorded macOS/BLAS/torch/thread
runtime (recorded in the sidecar); other runtimes keep frozen-score tolerance and run
production determinism/resume/ranking tests. See [trace policy](docs/golden_trace.md).

## Independent reproduction

The [reproduction guide](docs/whoweave_reproduction.md) provides an offline
synthetic three-seed command, saved-table rebuild and prediction re-evaluation.
The [baseline inventory](docs/whoweave_baselines.md) distinguishes executable
adapters from missing assets and methods. The [component inventory](docs/whoweave_component_inventory.md)
maps formulas to config, tests and registered controls; the
[diagram](docs/whoweave_diagram.md) shows fitted and public-input boundaries.
No historical measurement is an official result for this protocol.

## License

No LICENSE file is present. Licensing terms have not yet been supplied.

For the official study use the [SIGIR queue](docs/sigir_matrix.md). It fixes the three seeds, method list, VAL diagnostics and complete pre-TEST lock. The generic ablation commands include other research arms.

The [control guide](docs/whoweave_controls.md) defines paired reranker arms, standalone grounding arms and fixed-checkpoint diagnostics. `ablation priority` is distinct from `ablation all`.
