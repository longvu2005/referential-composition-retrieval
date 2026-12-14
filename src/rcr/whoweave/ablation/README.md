# Reranker ablations

`configs/whoweave.yaml` describes one method; `rerank.model` configures its
identity-bound APSI stage 2. Set `ablation: null` for that model, or choose
exactly one name from `ABLATION_REGISTRY` in `__init__.py`. Model mode keys are rejected.
`rerank.model.condition_reader_rank` is a positive hyperparameter; removing the reader
uses `ablation: without-bilinear-reader`.

`IdentityBoundReranker` creates `person_encoder`, `AdaptivePersonSceneInteraction`, `DirectFusion`, `IdentityBoundPairReader`, and `PersonEvidencePooling`
through overridable factories. Each ablation module replaces the affected
component or evidence hook:

| Name | Replacement |
| --- | --- |
| `without-apsi` | Crop-only context and evidence without patch inputs |
| `image-sentence-context` | Crop-only context, whole-image evidence and extra direct fusion input |
| `subject-balanced-pooling` | Average by Subject, counting empty roles |
| `subject-nonempty-pooling` | Average over populated roles |
| `global-crop-share` | One learned gate bias |
| `fixed-crop-share` | Constant initial crop share |
| `unbound-pooling` | Cross identity and condition rows within each candidate |
| `without-bilinear-reader` | Frozen cosine pair evidence without bilinear readers |
| `without-max-pooling` | Zero max channel, preserving the original direct fusion input width |
| `without-image-features` | Zero image features in direct fusion |
| `reassigned-conditions` | Condition rows reassigned to another detection within the image |
| `next-candidate-scene` | Scene tokens from the next Top-K candidate |
| `separate-scene-channel` | Separate fourth person-encoder input for scene evidence |
| `without-position-logits` | Token selection omits relative-position logits |
| `with-appearance-affinity` | Appearance-conditioned person query and patch affinity |

Training and evaluation use `build_reranker` and `load_reranker_evidence`. RerankerEvidence subclasses
extend `load_context` and `context_files`; the default loader has no
ablation branches. Checkpoint format `whoweave-direct-reranker-8` records the ablation at the
checkpoint root and in its configuration, includes it in the config digest, and
rejects a different ablation during evaluation.

The normalization probe uses frozen pair cosines and crop-only body evidence. The
`separate-scene-channel` probe also retains its independently standardized scene channel.
The `reassigned-conditions` probe moves condition rows, and `image-sentence-context` retains its
extra fusion input during probe construction. The main construction order is
phi, APSI, rho/output, reader. Ablations with different parameter layouts first
construct that unchanged reference, then construct replacements in a separate
RNG stream derived from the initial RNG state. They copy shared parameters
exactly, including existing columns of expanded phi/rho matrices. Additional
columns and ablation-only parameters use the separate stream. Normalization probes
advance the shared RNG by exactly the main probe's draws. Tests compare every
shared parameter for all ablations at seeds 0 and 21.
`reassignment_seed` and `diagnostic="membership-swap"` remain evaluation probes.

Run the existing CLI with, for example:

```bash
bash scripts/whoweave.bash ablation without-apsi
bash scripts/whoweave.bash ablation without-max-pooling
# Equivalent architecture selection in tools/run.py: --set ablation=without-apsi
```

The historical regression fixture is `tests/data/rerank_golden.pt`, with runtime and
source fingerprints in `rerank_golden.json`. It covers the seed-0 synthetic
bundle, coarse seeds 0 and 21, fit seed 0 and two TRAIN epochs. For the historical
model and 11 archived variants, tests compare six tensors: fresh
VAL scores, trained VAL scores, reassigned-condition VAL scores, view-swap VAL
scores, and pair-evidence mean and standard deviation. Each score tensor stacks
both coarse seeds. Raw bytes are required only on the complete recorded runtime in
`tests/data/rerank_golden.runtime.json` (OS, BLAS/build, torch and threads).
Other runtimes retain the existing frozen-score/moment tolerance
`rtol=1e-5, atol=1e-6`; trained/perturbed byte differences are traced rather than
asserted portable. Production repeat/resume/ranking contracts run everywhere. The recorded CPU
environment is Python 3.12.2 / torch 2.5.1. The main model's six tensors are
unchanged. The fixture files and their historical metadata are immutable; the naming pass
only translates their keys inside tests.

```bash
PYTHONPATH=src:. python3 -m pytest -q -p no:cacheprovider tests/test_whoweave.py
```

The flow suite only reads the frozen reference. Use the recorded CPU runtime
for bit-exact comparisons; do not replace the reference to hide a regression.


The mechanism controls use the registry keys and priority list. See
[the control definitions, dependency scopes and commands](../../../../docs/whoweave_controls.md).
The historical adapter alone retains the old non-bijective reassignment and
batch-offset seed for immutable golden regression. Production uses a stable,
per-image cyclic derangement. Historical goldens cover only the original eleven
keys; each registered arm has separate production forward/backward/parity tests.


The frozen Subject reader is a main fitted stage shared by every registered
ablation. Its identity-and-album OOF TRAIN views and full-TRAIN public VAL/TEST
views enter both crop and APSI readers before each ablation's component replacement.
