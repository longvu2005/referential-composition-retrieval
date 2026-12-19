# Paired controls and fixed-checkpoint diagnostics

The main uses frozen Subject condition views and direct rho. Executable
component replacements live in the reranker and grounding registries.

## Scope and invariants

`rcr.whoweave.ablation.ABLATION_REGISTRY` defines the reranker arms. The
[registration](../configs/sigir_matrix.json) fixes the study, its labels and its
comparisons. `ablation all` runs the same 23 reranker arms on VAL, including the
image-level fusion baseline.

Every reranker-only experiment shares the same-seed predicted membership,
identity checkpoint, candidate IDs/order, S_init tail and public frozen
crops. It fits its own full-TRAIN moments using the arm's condition views, then
trains a fresh reranker for the same 20 epochs and selects at 5/10/15/20 using
the main criterion. Shared parameters start byte-identically, normalization
probes advance the same initialization RNG, and an isolated sampler gives the
same batches. Gradients and trained parameters can diverge as the intervention
takes effect. Tests compare repeated fits, RNG and batch order for every arm
at seeds 0/7/21, with finite gradients after the output layer begins learning.

| Key | Mechanism | Fit/rebuild beyond reranker and moments |
| --- | --- | --- |
| `subject-balanced-pooling` | Average each role's member vectors, then divide by public S; empty roles contribute zero | None |
| `global-crop-share` | One learned sigmoid(b), initialized at main's share | None |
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
sets gives the same formula.

Unbound pooling computes `phi(a_ij, body_ik, head_ik)` for all j,k, including j=k,
within the same image and fixed member. The normalized body-after-APSI and head
channels move together; condition/APSI values are computed once before these
combinations. Its sum divides by `n(n+1)`, its maximum covers every pair, and
n=0 returns zero. n=1 equals main at the same weights/moments. The implementation
processes one candidate/member with bounded chunks and checkpointed phi; it
does not build a batch-wide Cartesian tensor. Brute-force forward/backward,
padding, multiple members, n=0/1/2/3+ and independent condition permutations are
tested. Its larger max search must be interpreted alongside reassignment and
membership-swap probes.

The global gate retains text selection, bilinear reader, head
channel and missing-scene crop fallback. Only the gate's text and partition
inputs are removed. APSI still mixes **body only**. `gate_probe` counts shares
only for valid same-query member/detection pairs actually used by pooling and
reports scene coverage, quantiles and missing-head rows. Missing heads fall back
to body. Gate variation by itself is not evidence of benefit.

## Subject views and factorial design

A1 sends the sentence s to both crop and scene readers for each Subject.
A3 uses the reader's unit roles directly. On TRAIN it replays the selected
epoch E from each held-out fold. On VAL and TEST it averages the five selected fold outputs (F1). Reconstructing s ± (r1 − r2)/2 must match the saved main vectors
with absolute tolerance 1e-5 and zero relative tolerance. A single Subject
or missing mention keeps s. `refit-views` replaces non-TRAIN views with an E-epoch full-TRAIN role refit,
keeping TRAIN OOF. A4 (`without-cross-fitting`) uses that refit on TRAIN too.
Both share one ablation-local artifact; main never fits it. B3 joins A1 views
to B1 independent pooling. Re-encoded text follows each arm's routing policy.

The registered interaction is (main − A1) − (B1 − B3) on per-query AP.
Report DUAL, RELATIONAL, their query-weighted union TWO-SUBJECT, Full and
the INDIVIDUAL negative control. A swap accuracy interaction has no role
in this comparison.

## Fixed-checkpoint diagnostics

The [queue](sigir_matrix.md) writes independent bundles under
`diagnostics/<method>/<split>/seed-S/`. Scoring uses selected checkpoints
and saved TRAIN moments. Image-level fusion lacks person-level binding and
is excluded. The registered diagnostics never read TEST pairs.

* **M** exchanges both Subject slots across all reference members on
  two-Subject queries. Exchanging the corresponding condition and position vectors gives
  the same scorer inputs and equivalent scores (atol 1e-6, rtol 1e-5). Report changed minus original
  AP, and on VAL verified targets also original minus exchanged score,
  accuracy and pair AP change. Shared views tie the Eq. (8) and role paths; the retained pair branch can
  still distinguish slots. Independent pooling ties its Eq. (8) path for equal
  member counts; its retained pair and role components need not tie. Report
  observed full-score margins and show the unequal subset.
* **T** substitutes the verified negative change text and recomputes
  sentence and arm-specific views with fixed image features. VAL reports role-only and edited
  pairs separately. The standalone `condition-swaps` command also accepts TRAIN.
* **W** deduplicates verified VAL query–target pairs. Each Subject must have
  one identity mapped to exactly one distinct target crop. Exclude missing
  shortlist targets and failed strict alignments. Exchange APSI value and
  log-partition before the gate, body and head evidence, or both for these
  two rows of this query only. Keep identities and image features fixed.
  Context exchange ties by construction for main and C1. Main uses text-only
  selection, so every person in one image shares context, partition and gate
  for the same condition slot. Appendix C2 restores person-relative logits. Report coverage and reasons for exclusions.
* **J** jointly relabels both public Subject slots and both text fields in
  clause order for every two-Subject query in main and A1. The anonymizer
  names Subjects by first mention, so the sentence is unchanged and the views
  exchange slots. First keep
  the shortlist fixed and update the caption and reranker. Then recompute
  grounding, retrieval, tail and reranking in memory. Compare restored
  member sets, shortlist and top-ten overlap, top-one agreement, Kendall
  tau-b on the original top 100, absolute score changes on shared candidates
  in original score SDs and AP change by case. Both levels use the original
  bank and checkpoint scores as the baseline. Reuse cached caption vectors
  and encode only new prompts in memory. The original-text control must
  reproduce every membership and the full initial ranking exactly, including
  the tail. Both score matrices must agree with the baseline within 1e-4
  absolute tolerance and zero relative tolerance.
  The main bundles lack a full shortlist score matrix. Replay AP must
  match the stored AP exactly for every query. Main VAL also checks the
  stored original scores on verified targets with absolute tolerance 1e-4.
  Diagnostic bundles retain the complete replay scores.
* **Reassignment** shifts condition rows together after APSI within each
  candidate with at least two detections. The identity evidence stays fixed.
  **Prefix** measures main at K = 100, 250 and 500 with the remaining tail
  in initial order. **Oracle** uses only VAL identities aligned to existing
  reference detections, recomputes the shortlist and uses the frozen basis
  for additional patches. It never enters model selection.

M, J, reassignment and prefix AP can run in the locked TEST flow. M pair
accuracy, T, W and oracle are absent there. Accuracy gives half credit
within 1e-6 of a zero score margin. Component-level structural ties are controls; full scores retain other branches.

## Grounding appendix and inference

All five grounding interventions remove one component each from the same
grounder. Each runs five folds and a full fit for 15 epochs with VAL at
5/10/15. Reuse same-seed frozen descriptions. Report existing grounding
metrics for each selected model. No grounding arm trains a retrieval chain.

Report the mean and sample SD across fit seeds. For paired comparisons
align queries, average paired differences over seeds, then draw 8,000
connected-album bootstrap samples with seed 94. Report arm minus main for
descriptive rows. The registered claims use main minus arm, the AP interaction
and main accuracy against 50%. For M and T, pool matched role-only pairs
from DUAL and RELATIONAL, weighting each pair equally. Always report each
case separately alongside the pooled estimate. Only the pooled estimate
enters the support check. Edited and all-pair summaries are descriptive.

Directional support requires a 95% interval above the null and positive
differences for all three seeds. Claim 3 uses a separate weak check for
ID-filtered Full and ID-R@1. Each endpoint meets “not lower than C1” when
the upper bound of the 95% interval for main minus C1 is at least zero,
regardless of seed signs. This cannot establish non-inferiority. An interval
containing zero cannot establish superiority or equivalence. Full against
C1 and W-context accuracy retain the directional rule. C2 is a descriptive
appendix comparison (main minus restored position bias).


## Controls of the validated main architecture

All these arms retain the main budgets, selection, upstream seed and TEST gates.
Each changes only the component named below; every arm still publishes a role-term
artifact. Zero and jointly learned coefficients are published without post-hoc fitting.

| Arm | Replacement |
| --- | --- |
| `without-role-term` (L1) | Publish scalar beta = 0 (shape `[1]`) |
| `joint-role-coefficient` (H15) | Zero-initialized unrestricted scalar beta trained by retrieval and swap loss inside reranker; publish selected beta |
| `swap-gradient-role-coefficient` (H18) | Same joint scorer, with beta detached on retrieval passes; only the explicit swapped loss pass supplies beta gradient |
| `non-antisymmetric-role-term` (H16) | Own-view within-image contrast only; remove exchanged-view subtraction |
| `with-position-bias` (appendix C2) | Restore the previous main APSI token-position adjustment; retain the pair branch |
| `without-swap-loss` (L3) | Effective swap weight zero; retain scorer and post-hoc calibration |
| `without-position-reader` (L5a) | Remove pair parameters and pair score; retain text-only APSI, swap and calibrated role term |
| `unary-position` (L5b) | Replace relative pair geometry/encoder with per-person normalized centre, size and horizontal rank reading/pooling |
| `sentence-free-position` (L5c) | Constant five-vector per mention order, without reading sentence embeddings |
| `refit-views` (F1) | Full-refit role views outside TRAIN; TRAIN remains OOF |
| `without-cross-fitting` (A4) | Full-refit role views everywhere, including in-sample TRAIN; replaces provisional fold-mean A4 |

Unary and sentence-free position controls fit five folds, select one epoch by
pair-weighted held-out TRAIN loss and refit full TRAIN for public inference,
using the main position budgets/optimizer. Their artifacts are local to the arm.
They never overwrite `fitted/position-reader.pt`. The shared role refit lives
under `ablation-fitted/role-reader-refit.pt`, binds the selected main role epoch,
complete main input closure and its own fitted state/history. Changed-text
inference uses the same arm-specific reader class and role-view routing.

Earlier controls remain registered because their components still exist. Their
names describe the replaced Eq. (8), APSI or condition component; pair/role
paths remain available unless explicitly removed. The image-level baseline
continues to exclude all person paths and publishes zero role coefficients.
The old factorial comparison is a conditional comparison of Eq. (8) components
in this enlarged model; it cannot isolate all binding in the full score.
No keyword-rule arm is registered.


## Simplification audit (TRAIN/VAL, 2026-12-18–19)

A simpler module replaces the current one if role accuracy (all and
attribute/action) drops at most 1.0 point, AP Full at most 0.3, and no case
group drops more than 3 points with a 95% CI upper bound below zero. Comparisons
use VAL, three seeds and connected-album bootstrap intervals; VAL reuse for
these development decisions is disclosed. S2 instead checks replication on
TRAIN OOF: retain bias only for AP GROUP gain ≥ 0.3 with CI lower bound > 0.
All deltas below are simpler minus current unless stated otherwise. The decision
log entries begin at 2026-12-18T19:29:47Z; thresholds were relaxed at 19:33:31Z
before S2–S7 results. S1 met both the original and relaxed rules.

- **S1 accepted:** keep frozen body/head channels and each channel's TRAIN
  sigma, then average them and fit one scalar beta with the same FP64 LBFGS
  TRAIN margin objective. VAL role all −0.6 [−2.5; +0.5], attribute/action
  −0.9 [−6.7; +2.0], DUAL −1.6 [−4.3; +0.0] (borderline; seed 21 −4.9),
  RELATIONAL 0.0; AP/ID-AP group deltas have magnitude ≤ 0.2. Beta is
  1.98/1.30/1.23 for seeds 0/7/21. All coefficient-owning arms use this scalar form.
- **S2 accepted:** remove APSI position bias. TRAIN OOF AP GROUP +0.0
  [−0.3; +0.3], ID-AP GROUP +0.1; RELATIONAL role −1.0 [−2.2; 0.0],
  other role deltas ≤ 0.7 in magnitude. The earlier VAL bias benefit
  (AP GROUP +0.6) did not replicate. C2 changes from `without-position-bias`
  (formerly `without-position-logits`) to appendix `with-position-bias`.
- **S3 rejected:** hard argmax distinct pair and one scalar weight. VAL role
  all −2.6 [−6.3; +0.4], RELATIONAL −7.8 [−17.1; −1.5]; AP Full −0.3,
  AP RELATIONAL −3.1 [−5.1; −1.9]. Retain soft top-4 competition and the MLP.
- **S4 rejected:** position from frozen role views, `g_k = G v_k`.
  Pair-weighted held-out TRAIN position loss is 0.690/0.689/0.688 for seeds
  0/7/21 (ln 2 = 0.693; current reader 0.51–0.55). VAL role all −10.6,
  RELATIONAL −28.1. Crop-matching role views discard left/right information.
- **S5 rejected:** position from the frozen role reader's mention
  attention, `g_k = G sum_l alpha_kl h_l`. Softmax attention gives held-out
  TRAIN loss 0.693/0.689/0.687; its key weights `2 sigmoid(±delta)` give
  0.688/0.692/0.683. Neither recovers position words. The key-weight form was
  selected on held-out TRAIN loss before VAL. VAL (three seeds, album bootstrap),
  S5 minus then-current main (pair branch, no position bias, one-channel role term):
  role all −10.4 [−16.0; −5.0], attribute −0.4 [−3.2; +9.1], interaction
  −8.5 [−33.3; −0.5], DUAL −10.6 [−23.2; +2.5], RELATIONAL −27.5
  [−38.6; −11.5]; AP Full −0.5 [−0.9; −0.0], AP RELATIONAL −4.3
  [−7.3; −1.7]. Rejected as predicted from TRAIN. The separate position reader
  and its fitting protocol remain unchanged.
- **S6 not run:** a shared greedy assignment was conditional on S3 passing.
- **S7 rejected:** role term from learned crop evidence instead of frozen
  cosines. VAL attribute/action −1.3 [−3.1; 0.0], AP DUAL −1.2
  [−3.0; −0.6]. Keep the frozen cosine evidence.
