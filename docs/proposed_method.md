# Proposed method

The RCR model combines identity evidence with the requested visual change.
It uses a coarse retrieval stage followed by detailed scoring of shortlisted
images.

## Features

Grounding DINO provides person detections. Frozen CLIP image features represent
the scene. The pinned CLIP text tower supplies token and global features, with
rank-8 LoRA on the query and value projections of its last two blocks in the
supplied configuration. Frozen FAFA encodes person crops and text-conditioned
person features.
Scene extraction remains CLIP ViT-B/32 at 224 by 224, with the same 49 patches.
Native FAFA target tokens are learned Q-Former query tokens, not spatial patches.
See the [feature contracts](feature_contracts.md) for compatibility requirements.

## Grounding and composition

Grounding associates Subject descriptions with people in the reference image.
`grounding.binding` conditions reference-image patches on each Subject
description. Each person token attends to those patches, and the grounding head
scores the resulting token. The grounding loss supervises these logits, and
the coarse identity loss uses their sigmoid values to weight query detections.

For each valid crop, a softmax across active Subjects and background sets its
confidence `1 - P(background)`. Selection requires confidence at least
`selection_threshold` and an active Subject with a raw logit strictly above
`background_logit`. Duplicate-box suppression uses the same confidence. The
winning Subject receives that crop's full confidence as detached membership.

The fixed `crop_log_softmax` owner rule uses

```text
owner_score(s, i) = logit(s, i) - logsumexp_j(logit(s, j))
```

The sum runs over all valid crops `j` in the same query image before selection
and duplicate-box suppression. The winner maximizes this score among active
Subjects whose raw logit for `i` exceeds `background_logit`. Ties use the
higher raw logit, then the existing Subject order. With a single valid crop,
the rule uses the raw-logit tie break. Each selected crop has one owner and each
Subject may contain several people. Composition combines these memberships
with Subject roles and the requested change.

Membership and identity matching use predicted evidence at inference. Ground
truth annotations provide training supervision and evaluation labels.

## Retrieval and reasoning

Coarse retrieval combines identity similarity with global image-text state
similarity. The fine stage reranks the coarse shortlist using a shared partial,
one-to-one identity assignment across Subjects.

The fine score combines native FAFA evidence, identity coverage and a single
context score read from CLS after joint reasoning. Person tokens keep their
Subject roles and individual GROUP members throughout the context path.

### Aligned person evidence

Let `R = [r_CLS, R_text, {r_ik}]` be the composed query, `m_ik` its detached
membership, and `pi(k)` the shared partial assignment (`-1` means no match).

```text
selected(i,k) = subject_active(i) AND (m_ik > 0)
matched(i,k)  = selected(i,k) AND (pi(k) >= 0)
g(box)       = [cx, cy, width, height]

o_ik = LN_target(W_e e_k + W_g g(box_pi(k)))  when matched(i,k)
     = n_miss                               when selected but unmatched
     = 0                                    otherwise

X = LN_inject(R + Dropout([0_CLS, 0_text, {o_ik}]))
```

`reasoning_binding` conditions target patches on the composed query and
produces `e_k` once per aligned reference detection. The model routes the
result into the Subject-person slots.

The context path also reads the native
FAFA target tokens already used for FDA. It averages the composed text states
at each Subject's marked mentions to obtain a condition `a_s`, then uses the
owner of reference crop `k` to attend over its matched target's native tokens.
The attention is a scaled cosine read; a learned projection maps the result
back into the semantic feature space and adds it to the existing pooled person
feature before `reasoning_binding`. The output projection starts at zero, so
this addition initially preserves the original context input. There are two
bias-free projection matrices and no extra reasoner or scene encoder.

The pooled hidden feature and native projected tokens may have different
dimensions. The native dimension comes from the cache and is recorded in the
checkpoint. Null, unselected and padded person slots do not contribute tokens.
The same per-Subject read supports one-Subject queries and individual GROUP
members. Identity encoding, hard matching and native FDA retain their existing
features and formulas. Native person context tokens are part of the main architecture.

During the first `train.context_warmup_epochs` epochs, `grounding.binding` and
`reasoning_binding` refer to the same `EvidenceBinding` instance. Scheduled
validation in warmup uses the warmed binding directly. At the start of the
next epoch, before mining or training, the model copies its parameters and
buffers into an independent `reasoning_binding`. Grounding retains its
optimizer moments and step counters. Reasoning begins with fresh optimizer
state and learns independently from context supervision. With zero warmup
epochs, this split happens before epoch 1.

`TargetPersonBuilder` projects evidence and center/size geometry and normalizes
their sum, following the aligned person design in `2221c4e`. `n_miss` is one
learned vector shared by missing members and empty endpoint sets. Injection
normalizes the entire reference sequence. Unselected slots are masked as keys;
a selected member remains available when its target match is missing.

### Ordered relation tokens

Before target injection, average the composed text tokens marked by each
Subject to obtain `a_i`, respecting `subject_token_mask` and `change_mask`.
When the marker mask is absent, use `subject_pos`. Cache one condition for each
slot pair `i < j` in `QueryEncoding`:

```text
u_ij = W_query concat(a_i, a_j)
c_ij = LN_condition(u_ij + MHA(u_ij, R_text, R_text; text_mask))
```

For each candidate, let `x_sk` be the injected person token in `X` and
`K_s = {k | selected(s,k)}`. Read the two endpoints separately:

```text
alpha_(s,k|ij) = softmax_over_K_s(dot(c_ij, x_sk) / sqrt(d))
v_(s|ij)      = sum_over_K_s(alpha_(s,k|ij) * x_sk)
p_ij          = W_pair concat(c_ij, v_(i|ij), v_(j|ij))
```

The shared `W_pair` always receives endpoint `i` before endpoint `j`. The member
set includes selected people without a match. An empty member set reads
`n_miss` directly, avoiding an empty softmax. A pair is a valid attention key
when both Subjects are active, even if an endpoint has no members or evidence.
A one-Subject query has zero pair tokens.

### Joint attention and CLS score

```text
Z0 = concat_tokens(X, {p_ij})
Z1 = LN_attn(Z0 + Dropout(SelfAttention(Z0; A)))
Z2 = LN_attn(Z1 + Dropout(SelfAttention(Z1; A)))
Z  = LN_out(Z2 + FFN(Z2))
h_cls = MLP(Z[CLS])
H(q,t) = where(matched.any_over_Subject_and_person, h_cls, 0).float()
```

Both attention rounds share parameters, normalization and bias `A`; the FFN
runs once afterward. Only CLS produces a scalar. `A` uses `query.prior` for
reference keys, zero for valid pair keys, and `-inf` for masked keys. Matched
person-to-person edges additionally receive a per-head directed geometry bias:

```text
Linear_geo([cx_b-cx_a, cy_b-cy_a, log(w_b/w_a), log(h_b/h_a), IoU(a,b)])
```

All other edges receive zero additional geometry. Sizes and IoU denominators
are clamped at `1e-6`; geometry and biased self-attention run in FP32 under AMP.
The match gate is equivalent to `coverage > 0` for this assignment. It uses
`where`, so all-missing targets return exactly zero. Partial coverage does not
scale the CLS score: `C=0.5, h_cls=0.8` gives `H=0.8`.

## Objective and ranking

The shared linear scorer combines native FAFA binding `B` with `subject_mean`
pooling, matching coverage `C`, and raw context `H`:

```text
D = model.binding_scale * B + a_train * C
F = D + b_train * H

L_sem = retrieval_loss((stopgrad(D) + b_train * H) / tau_c, P, I & (C > 0), pair_mask)
L_ctx = L_sem + rho_effective * L_rej
```

`P` is Full Positives, `I` is identity positives, and `N` is hard identity
negatives. `retrieval_loss(S,P,V)` uses every positive/negative pair within `V`
and contributes `softplus(S_negative - S_positive)`. It averages pairs within
each query, then queries with at least one valid pair. Semantic context starts
with same-ID pairs with positive coverage. At equal raw context margins, a
negative with a larger base advantage induces a larger gradient through H.

A predicted assignment verifies a
member if the reference and target crops have the same annotated ID and the
reference crop belongs to its predicted Subject. A pair must verify the same
set of distinct member IDs in both images for every active Subject, with at
least one member per Subject. All selected reference crops must be unambiguous
and assigned to their annotated Subject. Every real target match must have the
same known identity in a single-head crop. Equal partial sets within a group
are valid when the remaining members map to null in both images.
Those pairs use the predicted assignment.

The loss also recovers additional
same-ID positive/negative pairs rejected by that predicted route, including
pairs with zero predicted coverage. Recovery requires complete reference
membership and complete target correspondence for both images using existing
train detections. Unknown labels, multi-head crops, ambiguous duplicate
correspondences, overlapping Subject ownership and incomplete GROUP membership
are excluded. Target duplicate suppression is applied before constructing the
teacher, so a recovered correspondence cannot use a suppressed crop. It never creates boxes or reads validation/test annotations.

Recovery rebuilds the reference membership, composed query, masks, priors and
Subject conditions, then recomputes `B`, `C` and `H` using that same verified
assignment. Each pair belongs to exactly one route. The loss sums both routes'
pair losses, divides by their combined pair count within each query, and then
averages active queries. It does not add two separately normalized losses.
Rejection retains predicted assignments. Ordinary
retrieval and mining also retain predicted ownership and matching. Recovery
therefore addresses missing training comparisons, not inference matching errors.

The rejection objective is a hinge. For each Full
Positive `p` and mined wrong-ID negative `n`, both with `C > 0`, it computes:

```text
D(t) = model.binding_scale * B(t) + a_train * C(t)
delta_0 = stopgrad(D(p) - D(n))
residual = b_train * (H(n) - H(p))
pair_loss = relu(residual - max(delta_0, 0)) / tau_c
```

For a positive base margin, context is penalized only when it makes the wrong-ID
image overtake the Full Positive. For a nonpositive base margin, context is
penalized only when it widens the wrong-ID lead; narrowing that lead has zero
loss even if the Full Positive still ranks below it. The whole base margin is
detached, so this term trains only the context contribution. The scorer's
`context_contribution` already includes `b_train`; temperature is applied once.

The rejection reduction averages all valid pairs
within each query, including zero hinges, then average queries with at least one
valid pair, including queries with zero loss. Invalid values are masked before
score differences. A batch without valid pairs returns a differentiable zero.
`context_rejection_weight` multiplies the reduced rejection loss.
Membership, assignment, `B` and `C` are detached in the context loss.
After the split, gradients through `H` reach the reasoner, composition,
target-side binding and shared feature projections. Grounding and coarse
supervision continue to train the query-side binding.

The supplied configuration uses context weight 1.0, temperature 0.1 and
rejection weight 0.5. Base-stage score coefficients are read from the retrieval
configuration. The base defaults retain `a_train=0.04` and `b_train=0.10`. Validation
searches the configured `(a,b,eta)` grid independently of these training
coefficients; the supplied grid has 560 combinations. Epochs 1–4
warm up the base and text LoRA, then context starts. Only post-warmup checkpoints
are eligible to initialize the matching stage. The original sampling warmup
controls when base mining and rejection become active.

The hinge loss reuses the forward's `B`, `C` and weighted `H` in FP32 and uses
fixed-shape tensor operations with deferred numerical checks. It introduces no
device scalar reads, dynamic boolean indexing or extra scorer/cache calls.
The GPU input path keeps sparse eligible rows from `context_layout`, chunked
`SceneTargetBatch` scene loads and assignment-based `NativeTargetBatch.load_matched`
FAFA loads. Each route shares its gathered native tokens between FDA and context.
Matching and cache I/O stay outside activation checkpointing;
backward recomputes the neural context path. Recovery adds a context pass only
for candidates participating in recoverable pairs. The default prefetch depth remains
one batch; `train.prefetch_batches=0` runs the serial control. See
[GPU performance](gpu_performance.md) for profiling and runtime settings.

Base mining uses `b=0` on the screened semantic/wrong-ID union. The supplied
sampler reserves the two highest-ranked eligible same-ID negatives when its
mined quota permits, then samples the other mined slots from the same window.
A positive `semantic_context_quota` optionally ranks covered same-ID negatives
by raw H for replacement of randomly drawn mined slots.
For one rejection slot, the miner computes H on the screened wrong-ID group
(including zero overlap and partial identity). On that list it compares
`z(B' + a*C) + eta*z(G)` with `z(B' + a*C + b_mine*H) + eta*z(G)`, where
`B'=model.binding_scale*B` and `b_mine=0.005`. Population z-scores precede the
`C>0` filter; ranks and the top-ten test follow it, with coarse order breaking
ties. The first two candidates with improved rank under this fusion form a pool for
one random batch slot; the other hard slots use the base wrong-ID pool. See the
[run guide](proposed_runs.md) for quotas, partial-ID sampling and refresh timing.
The mining coefficient affects selection only. Validation collects raw `H`
before multiplying by `b`. The existing Top-M fusion scorer
calibrates `(a,b,eta)` and selects the checkpoint; the rest of the gallery keeps
its coarse order. Calibrated coefficients serve retrieval, while losses keep
`a_train,b_train` from the original training config. Test uses the validation
selection unchanged under the [benchmark protocol](benchmark_protocol.md).

## Learning the fine matching decision

The model has two normalized linear heads over the shared 384-dimensional person
features. The original 128-dimensional identity head serves coarse retrieval.
The fine matching head has identical shape and 49,280 parameters including bias.
It serves only the correspondence decision. Query and target embeddings always
come from the same matching head.

Base training synchronizes the matching head from the original head after each
optimizer step. Matching refinement starts from the selected base weights (or an
explicitly supplied trained checkpoint), freezes the person projection, original
identity head, grounding, text/LoRA, state and H, and updates only the matching
head. Frozen modules stay in evaluation mode so dropout cannot move membership
or scores. The original coarse score matrix and shortlist therefore remain fixed.

For a trusted query anchor `i` and known target crop `j`, define:

```text
U[i,j] = w[i] * (cos(z_query[i], z_target[j]) - identity_threshold)
U[i,private_null(i)] = 0
```

Each query anchor selects one target or its private null, and every real target
can be used at most once. Unknown target crops are excluded from the supervised
subproblem. Weights are fixed and equal within each observed Subject. They are
not trainable grounding probabilities; clean anchors can be supervised even when
the current selector misses them.

Let `G` be all feasible assignments consistent with the observed identity labels,
and let `A` be all feasible assignments on the same observed rows and columns.
`Delta` is the weighted sum of incorrect-row margins. The objective is:

```text
M_bad  = argmax_{M in A} [sum(U * M) + Delta(M, G)]
M_good = argmax_{M in G} sum(U * M)
L_pair = [sum(U * M_bad) + Delta(M_bad, G) - sum(U * M_good)] / sum(w)
```

Both assignment solves use detached CPU scores. The selected utilities are then
gathered from the live tensor, giving a subgradient proportional to
`M_bad - M_good`. The Hungarian algorithm does not need a backward operation.
Correct edges below the threshold remain finite during loss construction, so a
false-null decision can be repaired. Deployment retains hard assignments and
its deterministic threshold/tie-to-null rule.

Equivalent same-ID target crops form a set of acceptable answers rather than
false negatives. Present-only, mixed and absent-only candidate-pair groups are
averaged equally, preserving coupled one-to-one competition inside each pair.
Pairs with no known surviving target crops offer only a forced null. They are
counted in `matching_rows_without_known_targets` (per row) and excluded from
the loss average and assignment accuracy. A batch with no trainable rows
does not update the optimizer.

### Supervision and observability

All labels used for optimization come from train annotations. Full positives,
same-ID wrong-action/relation candidates, partial-ID and wrong-ID candidates
are included. Identity correspondence does not change when an image's requested
action is wrong.

A target row receives null only when the image has annotated heads with known
IDs for all of them and the required ID is absent. Rows with inconclusive
absence are counted in `matching_unverified_absent_rows`.
An annotated present identity without a reliable surviving detection is unknown,
not null. Multi-head crops, ambiguous reference anchors and unknown target crops
are excluded. Target NMS uses the same rule as inference. When it removes a
detection, the remaining crops are realigned to the original annotated heads
in pixel coordinates before forming teacher edges. Each trustworthy component
can supply supervision independently.

The matcher cannot recover a person absent from the detector output, and this
stage does not update reference Subject ownership. Log those unobservable cases
separately from incorrect assignments.

### Fine scoring after refinement

Every new assignment is used consistently to recompute native FAFA binding B,
coverage C and context H. H weights remain fixed but its output can change because
the selected target people or nulls change. A fixed coarse shortlist therefore
does not guarantee a fixed or improved final mAP.

Refinement uses the source checkpoint's validation-selected coefficients as its
initial scoring configuration when they describe that checkpoint's own epoch.
For an explicit unselected `last.pt`, it uses the source scoring configuration
instead of another epoch's `best_*` values. It calibrates the zero-update model on the
current validation labels and the complete configured grid before training,
and retains it as a best-checkpoint candidate. Every subsequent scheduled
validation uses the same grid. Later matching epochs must improve the official
calibrated checkpoint score to replace it. The winner's coefficients are stored
with that checkpoint and frozen for test. Correspondence
training counters describe clean supervised subproblems; final validation uses
predicted membership and matching without annotations in the scoring path.

## Configuration and checkpoints

The single main architecture is `fafa-aligned-pair-cls-v7`. Fresh training writes
base-stage state to `output.dir/base`, then final matching state to `output.dir`.
Each stage has its own optimizer, scheduler and exact-resume state. Both heads,
text state, cache identities, effective config and validation selection are saved.

V6 weights can initialize the new architecture explicitly through
`--init-checkpoint`; the original identity head is copied into the new matching
head. V7 initialization preserves its existing matching head. Compatible v6
checkpoints can also be evaluated through this exact head-copy migration with
no training step. Legacy owner/pooling settings that differ from the current
architecture are rejected explicitly. `--resume` requires the current run's
complete `last.pt` state.
See the [run guide](proposed_runs.md) for commands and artifact locations.
