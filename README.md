# WhoWeave

Referential Composition Retrieval (RCR) retrieves images that preserve the people
identified in a reference image while satisfying a requested change. A query can
refer to an individual, a group, two Subjects, or a directed relation. The
[dataset guide](dataset/README.md) describes the public query and benchmark.

WhoWeave grounds reference Subjects with reference set grounding **M**, retrieves a full
gallery using identity correspondence and Bound Hybrid Context, then
fits a residual reranker with **Adaptive Person-Scene Interaction (APSI)** on frozen Top-K evidence. Identity and condition
are read from the same candidate person. The [method guide](docs/whoweave_method.md)
maps the equations to their implementation; [ablations](src/rcr/whoweave/ablation/README.md)
replace one component through the `ablation` key.

```text
images + public text → BPJDet / frozen SigLIP 2 → crops, image globals, text
TRAIN labels + reference features → ReferenceSetGrounder M → immutable member sets
M + features → identity correspondence + Bound Hybrid Context → full-gallery ranking, Top-K lists
Top-K + M + crops + condition views + TRAIN-fit scene basis → frozen evidence
TRAIN evidence → APSI fits → S_base + rho([person evidence; image scores])
VAL / locked TEST evidence + fitted models → metrics per fit seed → Mean ± Std
```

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
bash scripts/whoweave.bash train
bash scripts/whoweave.bash val
ALLOW_TEST=1 bash scripts/whoweave.bash test
bash scripts/whoweave.bash ablation <name|all>
```

`train` prepares shared frozen features, then runs each complete independent
pipeline for seeds **[0,7,21]**, with all learned outputs in
`runs/whoweave/seed-<s>/`. Grounding selects at 5/10/15 of 15 epochs; coarse
selects at 3/7/10 of 10 sampling epochs (440 updates); reranking selects at
5/10/15/20 of 20 epochs. Budgets always complete. TEST verifies locked models and
config before predicting public TEST membership and extending evidence without
refitting. All 11 ablations retrain stage 2 with the same seed/budget/selection
protocol. See [the run guide](docs/whoweave_runs.md) and
[static audit](docs/whoweave_pipeline_audit.md).

Set `PYTHON`, `CONFIG` and whitespace-separated `EXTRA` overrides. The only seed
list is `pipeline.seeds`; `tools/run.py --seed s` resolves the matching artifact
paths. CPU smoke tests use synthetic frozen vectors and never download models.

## Results and reproducibility

Final unified-run measurements are pending. Evaluations automatically publish
`results/whoweave/<split>/seed-<s>/{metrics.json,per-query.npz,manifest.json}`;
ablations use `ablations/<name>/<split>/seed-<s>/` in that tree. Every seed evaluates its own selected upstream models. Report **Mean ± sample
Std**, **n=3**, **ddof=1**, over independent pipeline seeds **[0,7,21]**.
`summary.md`, `.csv` and
`.json` are rebuilt after each evaluation. Manifests pin inputs and refuse mixed
or overwritten runs. The [results guide](results/whoweave/README.md) specifies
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
The immutable goldens must pass bit-exact on torch 2.5.1.

## Citation

```bibtex
@misc{whoweave,
  title = {TODO: Paper title},
  author = {TODO: Authors},
  year = {TODO},
  howpublished = {TODO: Venue or preprint identifier}
}
```

## License

No LICENSE file is present. Licensing terms have not yet been supplied.
