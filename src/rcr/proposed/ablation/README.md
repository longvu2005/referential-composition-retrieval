# Reranker ablations

`configs/proposed.yaml` describes one method; `rerank.model` configures its
identity-bound APSI-np stage 2. Set `ablation: null` for that model, or choose
exactly one name from `REGISTRY` in `__init__.py`. Model mode keys are rejected.
`rerank.model.reader_rank` is a positive hyperparameter; removing the reader
uses `ablation: reader-rank0`.

`BoundReranker` creates phi, `SceneContext`, `Fusion`, `PairEvidence`, and `Pooling`
through overridable factories. Each ablation module replaces the affected
component or evidence hook:

| Name | Replacement |
| --- | --- |
| `no-apsi` | Crop-only context and evidence without patch inputs |
| `image-context` | Crop-only context, whole-image evidence and extra rho input |
| `sentence-views` | Evidence loader repeats the sentence for every Subject |
| `reader-rank0` | Frozen cosine pair evidence without bilinear readers |
| `pool-mean` | Zero max channel, preserving the original rho input width |
| `no-image-scores` | Zero coarse image channels in rho |
| `binding-moved` | Condition rows moved to another person within the image |
| `scene-shuffled` | Scene tokens from the next Top-K candidate |
| `apsi-channel` | Separate fourth phi input for scene evidence |
| `no-position` | Token selection omits relative-position logits |
| `person-term` | Appearance-conditioned person query and patch affinity |

Training and evaluation use `build_model` and `build_evidence`. Evidence subclasses
extend `load_views`, `load_context` and `context_files`; the default loader has no
ablation branches. Checkpoint format `rcr-rerank-v2` records the ablation at the
checkpoint root and in its configuration, includes it in the config digest, and
rejects a different ablation during evaluation.

The moment probe uses frozen pair cosines and crop-only body evidence. The
`apsi-channel` probe also retains its independently standardized scene channel.
The `binding-moved` probe moves condition rows, and `image-context` retains its
extra fusion input during probe construction. The main construction order is
phi, APSI, rho/output, reader. Ablations with different parameter layouts first
construct that unchanged reference, then construct replacements in a separate
RNG stream derived from the initial RNG state. They copy shared parameters
exactly, including existing columns of expanded phi/rho matrices. Additional
columns and ablation-only parameters use the separate stream. Moment probes
advance the shared RNG by exactly the main probe's draws. Tests compare every
shared parameter for all ablations at seeds 0 and 21.
`move_seed` and `variant="role"` remain evaluation probes.

Run the existing CLI with, for example:

```bash
bash scripts/methods/proposed.bash ablation no-apsi
bash scripts/methods/proposed.bash ablation pool-mean
# Equivalent architecture selection in tools/run.py: --set ablation=no-apsi
```

The frozen CPU baseline is `tests/data/rerank_golden.pt`, with runtime and
source fingerprints in `rerank_golden.json`. It covers the seed-0 synthetic
bundle, coarse seeds 0 and 21, fit seed 0 and two TRAIN epochs. For the default
model and all 11 ablations, tests compare six tensors: fresh
VAL scores, trained VAL scores, moved-condition VAL scores, swapped-Subject VAL
scores, and pair-evidence mean and standard deviation. Each score tensor stacks
both coarse seeds. Comparisons use `torch.equal` whenever the running torch
version matches the recorded 2.5.1; other versions use
`torch.allclose(rtol=1e-5, atol=1e-6)` and print both versions. The recorded CPU
environment is Python 3.12.2 / torch 2.5.1. The main model's six tensors are
unchanged. Only `no-apsi`, `image-context`, `apsi-channel` and `person-term`
references were regenerated after their initialization fairness test passed.

```bash
PYTHONPATH=src:. python3 -m pytest -q -p no:cacheprovider tests/test_proposed.py
```

The flow suite only reads the frozen reference. Use the recorded CPU runtime
for bit-exact comparisons; do not replace the reference to hide a regression.
