> **Historical audit, superseded for execution.** This file preserves prior
> dependency, timing and negative findings. For current stages, contracts
> and commands see [method](whoweave_method.md), [migration](whoweave_protocol_v2.md)
> and [run guide](whoweave_runs.md).

> Historical audit snapshot (2026-12-12). Current scoring/fitted dependencies,
> normalization, text eligibility, output roots and golden policy are superseded by
> [protocol v2](whoweave_protocol_v2.md), [method](whoweave_method.md) and
> [component inventory](whoweave_component_inventory.md). Cost estimates involving
> BHC calibration or first-query normalization no longer describe main.

# WhoWeave official pipeline: implementation and static audit

Local Mac checkout only. No server access, real feature construction, model
training, or official retrieval/evaluation was performed. Real frozen data and
BPJDet detections were read only to count TRAIN pools and audit OOF isolation.
The pre-existing rename/dirty working tree was preserved; no Git write commands
or generated results, caches, checkpoints, runs or upstream sources were edited.

## A. Final flow and SHA bindings

The single canonical seed list is `pipeline.seeds: [0,7,21]`. `--seed s`
resolves all learned paths beneath `runs/whoweave/seed-s/`. Frozen source
features, fixed splits and the seed-independent fold partition are shareable.
The packed native crop table reuses the immutable source crop index; learned
memberships, candidate banks, condition plans, basis and projected scene
coordinates are private to each seed.

| Stage, per seed s | Inputs and outputs | Binding and selection |
| --- | --- | --- |
| Frozen features | Public pixels/text → pinned BPJDet/SigLIP caches | Exact detector/revision/policy, cache content and file hashes; no learned split statistics |
| Grounding | TRAIN aligned membership; full fit plus five OOF fold fits, all 15 epochs | Full-model VAL macro-F1 at 5/10/15 chooses e*. Every fold predicts TRAIN at e*. VAL uses selected full model. Membership file records seed, fold SHA and selected full-model SHA |
| Coarse | Same-seed OOF TRAIN membership, frozen TRAIN crops → projections and TRAIN calibration | Membership SHA + feature/text/file hashes + TRAIN/VAL fingerprints. Select at 3/7/10 by CandidateRecall@500, then Full-mAP, then earlier epoch |
| TRAIN evidence fits / frozen evidence | Selected coarse exports → TRAIN ownership → TRAIN basis; builders apply frozen artifacts | `grounding → identity → calibration → ownership → scene-basis → normalization → reranker`, per seed, with individual fitted files and recursive SHA checks. Builders never fit |
| Reranker | This seed's TRAIN bank and TRAIN-only moments; cached VAL evidence for selection | 20 epochs; select unrounded mean of Full/Macro Full-mAP at 5/10/15/20, earliest tie. Checkpoint fingerprints consumed TRAIN values, identities, views, geometry, basis and coordinates |
| Lock | Selected models, membership, fold/selection tables, resolved comparison config/source | `pipeline-lock.json`; ablations require the locked main pipeline with the same budget; TEST grounding checks all configured locks before prediction |
| VAL / TEST | This seed's selected checkpoints and complete gallery | Immutable JSON/NPZ/manifest; per-seed S_base, selected-model diagnostics, stage selection tables, SHA chain and n=3 summary. VAL/TEST selected checkpoints must agree |

There is no cross-seed model, gradient or upstream metric averaging. Ablation
fits use the same seed's locked upstream pipeline. All 11 registered ablations
require training; none is an inference-only ablation. Paired deltas are recorded
per seed, then summarized using the existing album bootstrap.

TEST memberships are a separate extension carrying parent membership SHA,
selected full-grounder SHA and seed. The immutable TRAIN/VAL file never changes.
TEST-only scene extension keeps the TRAIN basis and retained coordinates exact.
YAML flags alone do not authorize TEST: the driver environment record is required.

## B. Coarse conversion and optimizer inventory

Read-only audit of the current frozen TRAIN alignment found **17,000 images,
4,893 queries, 1,407 aligned IDs, and 1,405 IDs with at least two crops in each
view**. Those observed counts are now fit-report statistics, not scientific YAML inputs. Dataset/cache SHA bindings still refuse changed fitting inputs.
Each optimizer update samples up to 32 IDs independently for each view, up to
four crops per ID (at most 128 crops/view); gradient accumulation is **1** and
both view losses are averaged in one optimizer update.

`updates/nominal_epoch = ceil(max(N_body,N_head)/32) = ceil(1405/32) = 44`.
`epochs = nearest_integer(450/44) = 10`, giving **440 updates**, 10 fewer than
450 (−2.22%). A nominal sampling epoch retains independent draws between
updates, rather than promising one visit per identity. The per-update sampling
distribution is unchanged; the shorter rounded budget is the deliberate
optimizer-dynamics difference. Validation epochs are **3, 7, 10**, the rounded
thirds and final epoch. No steps-valued training budget remains.

| Stage | Optimizer / fitting | Scheduler and warmup |
| --- | --- | --- |
| Grounding | AdamW, unchanged matching/rest parameter groups and rates | None before or after |
| Coarse projections | One AdamW over body/head projections, unchanged loss/rate/decay | None before or after |
| Confidence calibration | Unchanged deterministic SciPy L-BFGS-B on TRAIN; margin and context-scale summaries on TRAIN | Numerical convergence fitting, not a neural training schedule |
| Scene basis | Seeded TRAIN sampling and FP64 uncentered Gram eigendecomposition | No optimizer |
| Reranker / trained ablations | Adam, unchanged residual/condition-reader groups and rates | None before or after |

All budgets finish. Intermediate validation restores Python/NumPy/CPU/all-CUDA
RNGs, explicit generators and module modes, and uses eval/no-grad. Immutable
features are retained; coarse model-dependent identity projections/assignments
must be recomputed per snapshot. Binding probes run only on selected rerankers.

## C. Split access and leakage audit

The finalized annotations are monolithic `samples.jsonl` and `head_boxes.jsonl`.
Annotated data loaders deserialize those files; the table below describes which
split's labels reach each computation. Hashing those files for provenance is
recording-only. It is not a fitting or selection input. Public loaders strip
annotations and do not open head boxes for prediction; provenance may hash their
raw bytes. This implementation does not claim physical per-split annotation files.

| Stage | TRAIN labels / files used | VAL labels / files used | TEST labels / files used |
| --- | --- | --- | --- |
| Frozen detection/crop/text features | None; public images/text | None; public images/text | None; public images/text |
| Grounding fit / OOF partition | Subject identity/head alignment; reference/target/Full-positive album connectivity | Only aligned gold membership for full-model epoch selection | No TEST optimization or selection; public prediction after locks |
| Coarse fitting | TRAIN head identity vocabulary, contrastive pools, TRAIN link labels and calibration statistics | Retrieval positives/cases/head IDs only for checkpoint metrics | None in optimization; final retrieval/evaluator metadata only |
| Candidate banks | TRAIN positive/identity labels; fixed component gallery partitions | Separate VAL bank labels for selection/evaluation | Separate TEST bank labels only in gated final workflow |
| Scene basis | TRAIN candidate patches, crop rows and condition views only | Encode/project using TRAIN basis; no fitting statistics | Extend using locked TRAIN basis; no refit |
| Reranker moments / loss | TRAIN bank only, one matching seed; fixed first-query moment pool | Separate VAL bank used only at selection epochs | No TEST bank opened for fitting or calibration |
| Final evaluation / diagnostics | TRAIN complete-gallery evaluation refuses (partitioned banks lack tails) | Metrics/selected-model probes | Metrics/selected-model probes only after gate |

A query family is a connected component of albums linked by reference, target,
or Full-positive images in TRAIN. Five folds use sorted component representatives
and deterministic round-robin assignment, with no pipeline seed dependence.
The explicit image/family checks passed on the real frozen TRAIN snapshot:

- Fold query counts, folds 0…4: **1185, 979, 1080, 694, 955**.
- Shared image IDs across folds: **0**. Shared query-family components: **0**.
- Fold digest: `1e89d66b68fe6ee7072a53aec45563a06b58d1a70aba2fc088aa850b450e749d`.

The coarse identity vocabulary was restricted to TRAIN; held-out identities
cannot change its codes. Whole-gallery per-query z-scores remain the specified
inference score operation, not fitted VAL/TEST normalization statistics.
Full-mAP uses all eligible gallery images, with the stable coarse tail appended;
K=500 bounds only the learned reranking prefix. Canonical and packed AP agree
in unit tests, including positives in the tail.

## D. Validation counts and RTX 4060 planning costs

The dataset has TRAIN/VAL/TEST query counts **4893 / 1799 / 2307**. Per seed:

- Grounding: **3 VAL evaluations** of the full-TRAIN model; no fold-model VAL
  selection. Six models × 15 epochs = 90 model-epochs, approximately 75
  full-TRAIN-sized epochs because five fits each exclude one fold. OOF decoding
  runs only for the selected epoch.
- Coarse: **3 TRAIN calibrations + 3 VAL retrieval evaluations**.
- Reranker: **4 VAL evaluations**, then selected bound/reassigned/view-swap
  scoring in the separate `val` command. Validation does not build evidence.
- Each trained ablation: **4 VAL evaluations**, same as main.

Use minutes below. `G` is all grounding fit/OOF work per seed, `Gv` one grounding
VAL decode, `C` one TRAIN calibration, `Cv` one coarse VAL retrieval/evaluation,
and `Rv`/`Rt` one selected reranker VAL/TEST scoring-and-metrics pass. These
unmeasured quantities include CPU effects and cannot be honestly derived from
training-epoch timing alone. The supplied old coarse 2.5 minutes includes one
calibration, so its identity-only cost is `2.5−C`.

| Workflow, all 3 seeds | Planning wall time after shared feature preparation |
| --- | --- |
| `train` | `62.33 + 3G + 9Gv + 6.067C + 9Cv + 12Rv + 3O + 3P` minutes, plus text encoding/provenance I/O |
| `val` | `9Rv`: 3 seeds × bound/reassigned/view-swap, plus cached S_base metrics and provenance I/O |
| `test` | 3 public grounding predictions + 3 TEST bank builds + 3 TEST scene extensions + `9Rt` |
| `ablation all`, VAL only | **308 minutes neural fitting** + `132Rv` selection + `99Rv` selected diagnostics = `308 + 231Rv`, plus moment/provenance I/O |
| `ALLOW_TEST=1 ablation all` | Above + `99Rt` and TEST extensions if missing; existing compatible extensions are reused |

After the config audit, `O` is one reconstructed ownership TRAIN fit (including
its native crop encoding) and `P` is the additional TRAIN native-patch extraction
for the explicit scene-basis fit. Both are unmeasured; the old cost estimate
is no longer an end-to-end estimate.

The train fixed portion uses per-seed bank **3.5 min**, scene tokens **5.5 min**,
reranker **28 s × 20 = 9.33 min**, and old coarse identity cost scaled by
440/450. Grounding was CPU-configured already and has no supplied timing.
For a provisional TEST build allowance, reusing the full bank/scene timings
would give **27 minutes** for all three seeds, before grounding predictions and
final scoring; actual TEST-only extension should be measured when approved.

A crude forward-only reranker estimate is
`28s × (Q_split/4893) / 3`: about **3.4 s VAL / 4.4 s TEST** of GPU work per pass,
assuming similar person counts and a 3:1 backward+forward/forward ratio. It
excludes CPU complete-gallery validation, hashing and I/O, so it is not a measured
wall-time claim. Coarse/full grounding validation can dominate; no precise
end-to-end total is asserted without an approved timing run.

## E. Disk planning for the specified server

No server disk was inspected. The following uses the supplied **45 GB disk,
~25 GB free, 15 GB /dev/shm** figures and supplied cache estimates.

- Three private scene-coordinate caches at ~1.5 GB each: **~4.5 GB persistent**.
  Only one ~8.9 GB temporary native-unit memmap is built at a time. Atomic
  publication may also need a new ~1.5 GB file beside the existing one.
- Native crop vectors share the existing immutable source crop index; they are
  not copied three times. Bank, condition-view and geometry artifacts still
  consume additional per-seed space and must be included in preflight free space.
- Grounding description-token states have 7,862 TRAIN+VAL descriptions × 64 ×
  768 × FP16 = **0.720 GiB/seed** (~2.16 GiB for three), plus pooled vectors.
  Separate TEST description states add **0.271 GiB/seed** (~0.81 GiB total).
  These frozen description caches currently remain beside each seed's grounding
  outputs; disk estimates must include them.
- Grounding has 149,787 trainable parameters; model+Adam states are roughly
  1.714 MiB/checkpoint. Six fits × (three snapshots + last) plus selected copy
  are about 43 MiB/seed. Reranker has 46,837 trainable parameters, approximately
  0.536 MiB/model+Adam snapshot; main plus 33 trained ablation fits stay modest.
  Coarse has 393,216 projection parameters; snapshot optimizer+inference copies
  and completed stages add tens of MiB/seed. Allow **~0.5 GB** for all neural
  snapshots/log overhead, then separately size banks and published NPZ files.
- Illustrative scene/description/snapshot peak is roughly **17–19 GB** before
  banks, results and TEST coordinate growth. Thus 25 GB free is plausible but
  not an unconditional capacity guarantee. TEST must check the remaining space
  for old + new scene files and the temporary missing-image units.
- Memmaps live beside the output on disk, not /dev/shm. Neural/helper tensor saves check
  free space with a margin; the frozen-evidence writer is atomic but relies on
  filesystem capacity rather than a complete peak-space preflight. Memmaps are
  bounded and cleaned by TemporaryDirectory.
  A SIGKILL may leave a temporary directory to remove after checking its owner.

The code does **not** automatically prune checkpoints. After selection and
publication, unselected epoch snapshots may be archived/pruned if their selection
records and SHA sidecars are retained. Keep the selected full grounder, selected
fold epoch needed to reproduce OOF membership, immutable memberships, selected
coarse/reranker, all locks, and last.pt to retain optimizer resume. Ablations need
selected upstream models and evidence. Removing last.pt deliberately gives up
resume. A byte-identical selected snapshot must remain available until final
publication/recovery is complete.

## F. Reproducibility, verification and limits

Enforced invariants include strict `torch.use_deterministic_algorithms(True,
warn_only=False)`, cuDNN deterministic with benchmark disabled, and a valid
cuBLAS workspace set before CUDA initialization. Python, NumPy and PyTorch CPU/
CUDA seeds and explicit samplers use pipeline seed s. Training uses explicit
permutations/batches rather than DataLoaders; a worker seed helper is provided
for future loaders. Stable index/coarse-order ties govern ranking and Top-K;
Hungarian inputs and count-bin enumeration preserve canonical order with pinned
SciPy. Scene sampling uses an explicit same-seed Torch generator.

Checkpoints retain model, optimizer, null scheduler/scaler (neither is used),
RNGs, epoch/step state and signatures. Coarse stores planned batches and sampler
state at batch boundaries. Grounding/reranker replay interrupted partial epochs
from the durable epoch boundary. Missing final snapshot/selection publication
is reconstructed from last.pt, without a new training step. Tests compare final
model, optimizer, RNG, progress and selection values bit-exactly; elapsed-time
logs and serialization timestamps are recording fields, not bitwise guarantees.

Artifacts/results record Git SHA/dirty status, source digest (including driver,
config and environment lock), resolved config/digest, dataset/split/fold hashes,
pinned BPJDet source/weight hash, pinned SigLIP revision and available local
revision-file hashes, feature/content hashes, checkpoint hashes, Python/packages,
torch/CUDA/cuDNN/GPU/driver and numerical settings. Consumers reject changed
membership, seed, encoder/policy, coarse SHA, consumed evidence or resume inputs.
Evidence extension retains used TRAIN values. Aggregation refuses missing seeds,
changed paired upstream chains, mixed cohorts and changed VAL/TEST selections.

The official `requirements/whoweave-environment.json` is now populated from the
owner-provided local snapshots `server-environment.json` and `environment-lock.json`
under `/Volumes/T9/whoweave-gpu5-setup/`, verified by the owner on 2026-12-12.
Their SHA-256s and the source of the separately owner-supplied driver pin are in
the lock. It pins Python 3.12.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130,
CUDA 13.0, cuDNN 92400, transformers 4.57.6, Pillow 11.3.0 / libjpeg-turbo 3.1.1,
NumPy 1.26.4, SciPy 1.15.2, driver 595.99.02 and RTX 4060, plus every package
from the supplied environment file. Both files agree on these numeric pins;
their Linux kernel strings differ, so a kernel version was not invented as a
numeric lock key. No server was accessed. Production refuses missing/mismatched
pins and null locks. The explicit synthetic-test monkeypatch is not a production
setting or environment variable.
CPU verification uses Python **3.12.2**, torch **2.5.1**, torchvision **0.20.1**,
NumPy **1.26.4**, SciPy **1.13.1**, Pillow **10.4.0**, PyYAML **6.0.1**.

Bitwise replay is scoped to unchanged hardware/software, data, decoder, thread
settings and deterministic kernels. GPU resume and strict kernels remain
unverified here; unsupported deterministic operations raise instead of falling
back. Torch 2.14 vs 2.5.1, CUDA/cuDNN/driver changes, eigensolver/BLAS ordering,
GPU architecture and Pillow/libjpeg decode can change floating-point results.
Cross-hardware reproduction requires reporting numerical differences, rather
than claiming bitwise equality. The immutable 2.5.1 golden files and their
existing tolerances were not modified. A test-only historical two-bank adapter
preserves that fixture's old training arithmetic; production fitting/evaluation
consumes one matching upstream pipeline.

Earlier SIGIR-pass verification: **224 passed, 3 skipped in 111.64 s**.
Current config-pass verification is recorded below. The skips are two
missing-transformers workflows and the opt-in CUDA test. All default-model and
11-ablation golden comparisons passed byte-exactly on torch 2.5.1, and both
immutable fixture hash checks passed. The full synthetic three-seed flow uses
real stage optimizers/orchestration with synthetic frozen vectors and a fixed
public grounding decoder; separate tests exercise the actual grounding decoder.
It covers train → val → gated TEST → one ablation, selection tables, SHA/seed
bindings, n=3 summaries, compatible reuse, exact optimizer resume, interrupted
publication recovery and refusal paths. Same-environment validation neutrality
is tested for grounding, coarse and reranker; same-seed basis fitting/TEST reuse
and cache mutation refusal are covered.

The earlier SIGIR pass used an Objective-C fork workaround for some test
subprocesses. The config pass runs CPU verification without that variable.
Production Git provenance uses a read-only `Popen` configuration eligible for
`posix_spawn` on both macOS and Linux; no production code consults
`OBJC_DISABLE_INITIALIZE_FORK_SAFETY`, `RCR_CLEAN_TEST_TMP`, or another test-only
variable. GPU replay remains unverified; the environment lock is now complete.


## Changed files in this task

The baseline comparison excludes the owner's earlier rename edits. Existing module
names and all architecture/model modules are retained; only protocol, orchestration,
training, provenance, evidence checks, tests and documentation changed.

```text
AGENTS.md
README.md
configs/whoweave.yaml
docs/benchmark_protocol.md
docs/feature_contracts.md
docs/whoweave_method.md
docs/whoweave_pipeline_audit.md
docs/whoweave_runs.md
requirements/whoweave-environment.json
results/whoweave/README.md
scripts/README.md
scripts/whoweave.bash
src/rcr/common/config.py
src/rcr/common/protocol.py
src/rcr/common/provenance.py
src/rcr/common/runtime.py
src/rcr/common/torch_io.py
src/rcr/evaluation/provenance.py
src/rcr/whoweave/ablation/README.md
src/rcr/whoweave/coarse/contracts.py
src/rcr/whoweave/coarse/identity.py
src/rcr/whoweave/coarse/membership.py
src/rcr/whoweave/coarse/selection.py
src/rcr/whoweave/coarse/supervision.py
src/rcr/whoweave/coarse/train.py
src/rcr/whoweave/coarse/training_run.py
src/rcr/whoweave/evidence/README.md
src/rcr/whoweave/evidence/__init__.py
src/rcr/whoweave/evidence/candidate_bank.py
src/rcr/whoweave/evidence/checks.py
src/rcr/whoweave/evidence/condition_views.py
src/rcr/whoweave/evidence/scene_inputs.py
src/rcr/whoweave/evidence/scene_tokens.py
src/rcr/whoweave/features/crops.py
src/rcr/whoweave/features/encoders.py
src/rcr/whoweave/features/store.py
src/rcr/whoweave/grounding/train.py
src/rcr/whoweave/rerank/evaluate.py
src/rcr/whoweave/rerank/evidence.py
src/rcr/whoweave/rerank/metrics.py
src/rcr/whoweave/rerank/provenance.py
src/rcr/whoweave/rerank/results.py
src/rcr/whoweave/rerank/train.py
tests/conftest.py
tests/test_coarse.py
tests/test_naming_contracts.py
tests/test_whoweave.py
tests/test_whoweave_protocol.py
tests/test_whoweave_results.py
tools/run.py
```

## Canonical config and fitted phase audit (2026-12-12)

This section supersedes the earlier pass's config/environment prerequisites.
The [163-leaf inventory](whoweave_config_inventory.md) includes every original
canonical leaf, added scientific/runtime leaf, consumer, classification,
provenance and keep/move/derive/fit action. The [method](whoweave_method.md#fitted-phase-boundary-and-provenance-config-audit-2026-12-12)
records the recovered objective and every reconstruction deviation.

### Findings and implementation

- The nine ownership literals were learned, not architecture constants. History
  `ca89b63:.../context_general/remote/sgts.py` recovers position features,
  log-visibility re-encoding, eight-channel cosine head, listwise/binding loss,
  Adam rates and seeded group sampler. The old report explicitly says one fit
  at seed 0. E041/E041c reused it; E044/E045's failed new attribution models
  were not the source of these nine coefficients. Production now fits per seed
  on annotated TRAIN inputs and records coefficients/head/optimizer/sampler.
- The old script's fitted rule-head `INIT` and scale 11.4 are not restored as
  production initializers. The exact original selected fit budget, complete
  TRAIN plan generation and warm-start fit recipe were not recovered. The
  implemented closest TRAIN-only version and provisional 150-update budget
  are explicit owner decisions below, not an assertion of historical identity.
- E058-I and `apsi_design.md` identify 112.9 as rounded pretrained SigLIP
  `exp(logit_scale)`. Production reads the exact scalar and bias from pinned
  safetensors, validates model geometry, records EOS and file SHAs, and consumes
  the temperature via frozen evidence. No 112.9 production literal remains.
- Coarse coefficients remain `[.25,.75]`, `[.5,1,1,.5]`, threshold .30,
  confidence .5 and context 1.0. `ba488e9`/`ca89b63:configs/proposed.yaml`
  contain exactly this fixed recipe. `a19fc37` instead contains older learned
  seed-specific thresholds/weights and .48/1.44 score terms. None of those old
  fitted values is imported. Exact design/selection evidence for the current
  fixed coefficients was not recovered; retain them pending owner decision.
- Identity projections and confidence/fallback/context statistics retain the
  existing TRAIN objectives and VAL-selected snapshot protocol. Individually
  SHA-bound exports record the selected state. Scene basis and normalization
  have explicit TRAIN fit artifacts; inference never estimates them. The
  grounder/reranker checkpoints remain full learned-state checkpoints.
- The canonical YAML contains no paths, runtime devices, tracking options,
  learned/fitted values, duplicate encoder declarations, duplicate token
  lengths/basis ranks/shortlist widths, or unexplained pretrained temperature.
  The observed `[1405,1405]` pool counts moved to fitting reports. Repeated
  grounding annotation threshold was replaced by shared supervision settings.
  All defaults for registered config fields were removed from stage consumers.
  No old schema/ownership-literal compatibility path was added.

Each fitted file has a version, seed, TRAIN scope, complete scientific digest,
source digest, runtime values, input SHAs and a SHA sidecar. Consumers verify
these and recursively verify same-root upstream fitted phases. Checkpoints and
pipeline locks bind normalization and all fitted phase files/sidecars. Frozen
TRAIN banks are retained byte-for-byte on split extension. The combined bank
now includes its split records' format marker, fixing retained-split reuse.

`fit-evidence` is called by the existing train driver between selected coarse
and evidence inference. It builds TRAIN-only inputs and fits ownership/basis.
`build-evidence`, VAL and TEST only load/apply fitted state. `train-reranker`
fits TRAIN normalization before neural fitting and reuses it on resume. The
synthetic test patches every fitting entrypoint to raise throughout VAL and
gated TEST, including evidence extension. It also deletes/alters each of the
seven fitted phase files in turn and checks refusal. Trained ablations retain
their prior TRAIN optimizer protocol, with frozen upstream artifacts; they do
not refit grounding, identity, calibration, ownership or basis.

### Scientific config and runtime

`configs/whoweave.yaml` is scientific; `configs/runtime/local.yaml` holds portable
runtime defaults. Precedence is scientific → runtime defaults → optional external
`--runtime`/`RUNTIME_CONFIG` patch → `--set`/`EXTRA` → CLI selectors. Runtime
patches cannot insert scientific fields. Generated effective snapshots are
strictly validated records (`_resolved`), not scientific defaults. Paths follow
`(pipeline.output_root, seed, stage)`; no per-seed path strings are user inputs.
The scientific digest is invariant to runtime paths/tracking changes; full
resolved config and runtime values remain in provenance. Numerical runtime is
bound separately. Encoding, retrieval, projection and moment batches stay in
the scientific YAML because their numerical neutrality was not established.

Schema refusal coverage includes unknown/missing/duplicate keys, wrong scalar
and list types, nonfinite/invalid numeric values, duplicated seeds, invalid
milestones or selection metrics, unknown ablations, mismatched shortlist/bank
capacity, contradictory shared dimensions/lattices, and TEST permissions
without the driver gate. Missing/incompatible fitted state always refuses.

### From-scratch dependency audit

The train driver prepares pinned detector/encoder assets and derives all three
seed roots. Grounding consumes original finalized TRAIN data and selects on VAL;
coarse consumes its own OOF membership and frozen features; ownership rebuilds
its TRAIN supervision from original head identities/Full positives and the
same-seed TRAIN bank; basis consumes that seed's TRAIN patches/crops/views;
normalization consumes TRAIN frozen evidence; reranker uses these and selects
on VAL. No `results/experiments`, old run, fitted ownership JSON, rule-head
checkpoint, reviewed working-area candidate file, manual YAML checkpoint
transcription or server-specific path is a production input. Those historical
sources were read only for this audit. Gated TEST extends evidence without
fitting. Resume validates signatures rather than accepting unknown artifacts.

Resource limits: no official encoder, feature build or fit ran. Ownership native
view preparation currently materializes TRAIN visual rows in host memory;
only selected fitting groups are copied to GPU. Its real peak host memory/time
is unmeasured. Explicit scene fitting adds one TRAIN patch extraction pass;
its memmap is released before inference extraction. The previous cost formula
now includes `3O + 3P`, and does not assert these new costs are zero. Official
GPU determinism and memory feasibility still need the separately authorized
host run after scientific decisions are resolved.

### Owner decisions needed

1. **Ownership reconstruction.** Approve the documented TRAIN-only per-seed
   reconstruction: current TRAIN coarse candidates, original-image native
   tight/wide/upper/union views, all eligible TRAIN groups, neutral nuisance
   head/scale, binding disabled and 150 updates; or supply the original selected
   SGTS run config, TRAIN-large plan generation and rule-head fit procedure to
   restore those parts exactly. Original defaults (rates, group sampling,
   visibility bias) are recovered, but the chosen historical budget is unknown.
   No VAL/TEST fitting is offered as an option.
2. **Fixed score provenance.** Confirm the inherited fixed coarse recipe,
   code-defined Bound Hybrid Context weights, and inventory entries lacking
   selection records as design/previously selected hyperparameters, or identify the exact experiment/selection records for a
   follow-up audit. They were kept unchanged. Grounder initial 14.4/3.6/1.8/18.0
   values remain initialization constants and are subsequently TRAIN-learned;
   their precise historical empirical origin also lacks a recovered log entry.
   They are not substituted for fitted checkpoint parameters at inference.
3. **Ablation wording.** This pass interprets spec #2's inference-only ablations
   as frozen *upstream* phases, preserving the explicitly requested trained
   ablation smoke and SIGIR protocol. If the owner intends all ablation neural
   optimization to stop too, that is a protocol change requiring a separate
   decision rather than silently changing the current experiment definition.

The config/implementation can rebuild without historical artifacts, but these
scientific provenance decisions prevent declaring an exact historical SGTS
reproduction or a completed experiment lock.

### Current verification

**241 passed, 3 skipped in 210.74 s** with the requested torch 2.5.1 Mac CPU
interpreter, TMPDIR/PYTHONPATH and pytest flags. Skips: two missing-transformers
workflows and the opt-in CUDA test. Ruff check passed;
format check: 113 files; driver syntax passed; root and 15 subcommands:
16/16 help checks passed. No Objective-C fork environment override was used.
Golden fixtures and tolerances were not changed. The synthetic chain includes
real grounding/coarse/ownership/reranker optimization with frozen encoder stubs,
actual basis fitting, VAL → gated TEST → one trained ablation, resume, refusal
and no-fit guards. Full dataset/model training and feature building did not run.
