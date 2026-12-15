# Paired controls and fixed-checkpoint diagnostics

The main uses frozen Subject condition views and direct rho. Executable
component replacements live in the reranker and grounding registries.

## Scope and invariants

`rcr.whoweave.ablation.ABLATION_REGISTRY` defines reranker component replacements,
including secondary experiments such as `image-sentence-context`. The
[registration](../configs/sigir_matrix.json) defines the final study and
`ablation priority`. Other registry entries remain available separately
through `ablation all`. The study includes the image-level fusion baseline.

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

## Subject views and factorial design

A1 sends the sentence s to both crop and scene readers for each Subject.
A3 uses the reader's unit roles directly. On TRAIN it replays the selected
epoch E from each held-out fold. On VAL and TEST it uses the full TRAIN
reader. Reconstructing s ± (r1 − r2)/2 must match the saved main vectors
with absolute tolerance 1e-5 and zero relative tolerance. A single Subject
or missing mention keeps s. A4 uses the full reader's anchored views on TRAIN
only. B3 joins A1 views to B1 independent pooling. Re-encoded texts use
each arm's own policy. No reader is refitted.

The registered interaction is (main − A1) − (B1 − B3) on per-query AP.
Report DUAL, RELATIONAL, their query-weighted union TWO-SUBJECT, Full and
the INDIVIDUAL negative control. A swap accuracy interaction has no role
in this comparison.

## Fixed-checkpoint diagnostics

The [queue](sigir_matrix.md) writes independent bundles under
`diagnostics/<method>/<split>/seed-S/`. Scoring uses selected checkpoints
and saved TRAIN moments. Image-level fusion lacks person-level binding and
is excluded. Pair diagnostics never read TEST pairs.

* **M** exchanges both Subject slots across all reference members on
  two-Subject queries. Exchanging the corresponding condition vectors gives
  the same scorer inputs and equivalent scores (atol 1e-6, rtol 1e-5). Report changed minus original
  AP, and on VAL verified targets also original minus exchanged score,
  accuracy and pair AP change. Shared views (A1, B3) force ties. Independent
  pooling (B1) forces ties for equal member counts. Show the unequal subset.
* **T** substitutes the verified negative change text and recomputes
  sentence and arm-specific views with fixed image features. VAL reports role-only and edited
  pairs separately. The standalone `condition-swaps` command also accepts TRAIN.
* **W** deduplicates verified VAL query–target pairs. Each Subject must have
  one identity mapped to exactly one distinct target crop. Exclude missing
  shortlist targets and failed strict alignments. Exchange APSI value and
  log-partition before the gate, body and head evidence, or both for these
  two rows of this query only. Keep identities and image features fixed.
  Context exchange ties by construction for C1 and C2. C2 removes position
  logits, so every person in one image shares context, partition and gate
  for the same condition slot. Report coverage and reasons for exclusions.
* **J** jointly relabels both public Subject slots and both text fields in
  clause order for every two-Subject query in main and A1. The anonymizer
  assigns wording by slot, so re-encode the sentence and views. First keep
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
within 1e-6 of a zero score margin. Structural ties are controls.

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
C1 and C2 and W-context accuracy retain the directional rule.
