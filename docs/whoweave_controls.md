# Paired controls and fixed-checkpoint diagnostics

The main uses frozen Subject condition views and direct rho. Executable
component replacements live in the reranker and grounding registries.

## Scope and invariants

`rcr.whoweave.ablation.ABLATION_REGISTRY` defines reranker component replacements,
including the controls below. `PRIORITY_ABLATIONS` is a separate ordered shortlist;
`ablation all` still means every registered reranker experiment, including
secondary controls. Grounding table labels identify the registered component interventions.

Every reranker-only experiment shares the same-seed predicted membership,
identity checkpoint, candidate IDs/order, S_init tail and public frozen
crops. It fits its own full-TRAIN moments with the frozen Subject-view input, then
trains a fresh reranker for the same 20 epochs and selects at 5/10/15/20 using
the main criterion. Shared parameters start byte-identically, normalization
probes advance the same initialization RNG, and an isolated sampler gives the
same batches. Gradients and trained parameters can diverge as the intervention
takes effect. Tests compare repeated fits, RNG and batch order for every arm
at seeds 0/7/21, with finite gradients after the output layer begins learning.

| Key | Mechanism | Fit/rebuild beyond reranker and moments |
| --- | --- | --- |
| `subject-balanced-pooling` | Average each role's member vectors, then divide by public S; empty roles contribute zero | None |
| `subject-nonempty-pooling` | Secondary control divides by the number of predicted nonempty roles | None |
| `global-crop-share` | One learned sigmoid(b), initialized at main's share | None |
| `fixed-crop-share` | Same scalar fixed at initialization | None |
| `unbound-pooling` | Every within-image identity/condition combination for each fixed reference member | None |

All current reranker controls consume the same sentence cache and TRAIN
basis. A change to the coarse checkpoint requires fresh candidate banks and
all dependent fits. Ablation TEST remains gated by the complete official method matrix.

## Pooling and APSI

For main and subject balancing, the same standardized three-channel evidence is
encoded by the same phi and pooled into
`u_i = concat(sum_j e_ij/(n+1), max_j e_ij)`. Main averages all valid members.
Subject balancing averages `u_i` within each predicted role, then over public S.
The bank stores `public_subject_counts`, which remains two when a predicted role
is empty. Missing views produce zero person evidence. S=1 or equal nonempty
sets gives the same formula. The secondary nonempty control separates the effect
of an empty-role penalty from balancing unequal nonempty sets.

Unbound pooling computes `phi(a_ij, body_ik, head_ik)` for all j,k, including j=k,
within the same image and fixed member. The normalized body-after-APSI and head
channels move together; condition/APSI values are computed once before these
combinations. Its sum divides by `n(n+1)`, its maximum covers every pair, and
n=0 returns zero. n=1 equals main at the same weights/moments. The implementation
processes one candidate/member with bounded chunks and checkpointed phi; it
does not build a batch-wide Cartesian tensor. Brute-force forward/backward,
padding, multiple members, n=0/1/2/3+ and independent condition permutations are
tested. Its larger max search must be interpreted alongside reassignment and
membership-swap probes. Synthetic CPU time/native peak RSS can be reproduced with
`tools/audit/unbound_pooling.py`; it includes framework/checkpoint overhead and
is not an RCR throughput measurement.

Global/fixed gates retain position and text selection, bilinear reader, head
channel and missing-scene crop fallback. Only the gate's text and partition
inputs are removed. APSI still mixes **body only**. `gate_probe` counts shares
only for valid same-query member/detection pairs actually used by pooling and
reports scene coverage, quantiles and missing-head rows. Missing heads fall back
to body. Gate variation by itself is not evidence of benefit.

## Fixed-checkpoint probes

`tools/probes.py` uses VAL, with the TRAIN-only extension for `condition-swaps`,
and verifies selected checkpoints and TRAIN
statistics, never fits, and writes a fresh diagnostic bundle with checksums.
It reports per-seed arrays and paired deltas averaged over seeds before the
8,000-draw connected-album bootstrap (seed 94). Macro intervals exclude draws
missing any of the four cases and report the excluded fraction. The three-seed
eligible population is the intersection across seeds, with per-seed coverage
also retained. Training-seed variation is distinct from this conditional CI.

* `reassign-condition-rows`: one nonzero cyclic shift per query/candidate image
  for n>=2, otherwise identity. SHA-256 of probe seed, sample_id and gallery
  image_id sets the shift; no Python hash, batch offset, chunk or query-order
  dependence. The mapping is bijective, without fixed points. Body, head and
  detection-anchored APSI move together, identity and image features stay fixed.
  Structural and actual evidence-change coverage are reported separately.
* `membership-swap` exchanges the two Subject assignments only when each
  has one predicted member and a sentence is available. Keep the set of
  identities and the sentence fixed. Report the changed score count and
  maximum absolute change alongside paired AP. The views stay attached to
  their Subject slots, so this measures membership sensitivity.
  No relevance label is fabricated for symmetric relations.
* `collision`: for each eligible candidate image with at least two detections,
  use the mean phi channel activation, averaged over reference members of each
  role, to choose one detection per role. Ties select the first packed detection
  position. Report collisions / eligible candidate images and the records. This
  is a soft-reader proxy, not a distinct-person or directed-relation guarantee.
* `oracle-membership`: map VAL identities to existing reference detections;
  add no GT box. Keep coarse/reranker checkpoints, sentences, basis and statistics
  fixed. Recompute S_init shortlist, membership-dependent bank and scoring
  evidence in memory. Apply the frozen basis to additional public VAL patches
  if needed; do not refit it. Compare predicted/oracle AP on the same fully
  ID-aligned population and report detector coverage. Oracle is never used for
  selection. No claim that every possible oracle crop configuration improves AP.

* `condition-swaps`: TRAIN/VAL original versus verified negative text (T), and
  original versus swapped memberships (M), on the same positive image. Report
  role-only and edited pairs separately with missing-member coverage.

The reader pools evidence over all candidate detections. Report S_init and
direct rho rankings separately, with the complete gallery and untouched tail.

## Grounding registry

`grounding/ablation.py` implements G1–G5 through subclasses of the single main
forward/loss path. `--grounding-arm` routes every stage to a distinct dependency
root; it cannot be combined with a reranker arm or used for TEST/official lock.

| Owner label / key | Exact intervention | Planned scope |
| --- | --- | --- |
| G1 `without-learned-matching` | Remove learned text-person matching; keep body/head native cosine | Grounding |
| G2 `without-text-geometry` | Remove direct token/text geometry; keep relative person geometry | Grounding |
| G3 `without-person-context` | Remove only person-person context | Grounding and full retrieval |
| G4 `without-count-prior` | Remove count NLL and prior in decoding; retain exclusivity and nonempty roles when feasible | Grounding |
| G5 `without-within-set-contrast` | Remove within-set contrast; retain membership CE and count | Grounding |

Each grounding arm trains full + five identity-and-album-disjoint OOF folds with the same
15-epoch budget, VAL selection at 5/10/15 and OOF prediction at that selected
epoch. Retrieval for G3 rebuilds membership, identity/coarse bank, shared sentences, Subject reader,
joint basis, patches, moments and reranker. It shares only verified independent
public frozen inputs. The driver runs grounding alone for G1/G2/G4/G5 and the
complete dependent chain for G3. Report detector-aware grounding metrics from
`evaluate-grounders`, plus CandidateRecall@K, Full/Macro for the retrieval arm.

G6 is **not implemented**: the current grounding input contract contains text,
body/head crops and detection geometry, without an independent person-anchored
reference scene representation. Reusing the downstream fitted basis would create
a dependency cycle. G6 is optional; no person-person > person-scene claim is made.

## Commands and status

All real commands below are **CHƯA CHẠY**; real training is outside current
permission. Use a newly configured runtime/output root and pinned environment
before executing them. Default scripts do not chain into TEST.

```bash
# Main, all three independent seeds; must precede paired arms.
bash scripts/whoweave.bash train
bash scripts/whoweave.bash val
# Priority is separate from all. Each name has one result ID.
bash scripts/whoweave.bash ablation priority
# Secondary controls.
bash scripts/whoweave.bash ablation fixed-crop-share
bash scripts/whoweave.bash ablation subject-nonempty-pooling
# Complete registry, if all registered arms are needed (includes priority).
bash scripts/whoweave.bash ablation all
# G1–G5; only G3 continues through dependent retrieval training and VAL.
bash scripts/whoweave.bash grounding-ablation all
# Fixed selected checkpoints, no training, fresh diagnostic output roots.
PYTHONPATH=src:. python tools/probes.py --config configs/whoweave.yaml --kind all --output /Volumes/T9/whoweave-sigir-work/val-diagnostics-main
```

For explicit individual jobs (CHƯA CHẠY), the registry name can be passed directly:

```bash
for seed in 0 7 21; do
  python tools/run.py train-reranker --config configs/whoweave.yaml --seed "$seed" --set ablation=fixed-crop-share
done
python tools/run.py evaluate-reranker --config configs/whoweave.yaml --split val --set ablation=fixed-crop-share pipeline.seed=null
```

Synthetic checks that may run now:

```bash
PYTHONPATH=src:. python -m pytest -q -p no:cacheprovider tests/test_whoweave_pass4.py
PYTHONPATH=src:. python tools/audit/unbound_pooling.py --output /Volumes/T9/whoweave-sigir-work/unbound-cpu-cost-new.json
bash -n scripts/whoweave.bash
```

Banks record public S, and fitted bases include an immutable digest of their
consumed TRAIN sentences. Appending VAL sentences does not change that digest.
Source digests reject incompatible fitted artifacts; official comparisons require
the main and paired arms to share the same verified upstream artifacts.

After official VAL bundles and the population probe exist, the paired full and
affected-population report can be generated without fitting (CHƯA CHẠY):

```bash
PYTHONPATH=src:. python tools/audit/compare_controls.py --main-results results/official/whoweave-shared-anonymized-v1/val --variant-results results/official/whoweave-shared-anonymized-v1/ablations/subject-balanced-pooling/val --population-probes /Volumes/T9/whoweave-sigir-work/val-diagnostics-main --output /Volumes/T9/whoweave-sigir-work/val-subject-balanced-comparison.json
```

The comparison verifies immutable result hashes, same-seed upstream provenance,
query/case/album alignment and the population probe's checkpoint SHA and AP. It
reports per-seed coverage and delta SD (`ddof=1`), all queries, unequal sets,
empty Subjects, missing sentences, and their DUAL/RELATIONAL/GROUP subsets. A query
is affected if any paired seed marks it; its delta still averages all three seeds
before bootstrapping. The shared sentences, basis, candidate banks,
identity projections, crops and image features remain fixed.

## Conditional main-component diagnostics

`tools/probes.py --kind main-components` runs the four evaluation-only input
interventions in `rerank/probes.py:COMPONENT_PROBES`, also included in `--kind all`.
They zero reader body/head identity, zero projected scene coordinates, or replace moments by
(0,1) without fitting. Each reports main-minus-perturbed AP and album CI over
paired seeds. They are sensitivity diagnostics; they do not isolate coarse
projection training, the full-gallery caption mixture, an alternative assignment
solver, or the quality of each joint-basis source. Such claims still need VAL
experiments and owner decisions. See the [inventory](whoweave_component_inventory.md).
