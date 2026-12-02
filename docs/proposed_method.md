# Proposed method

The RCR model combines identity evidence with the requested visual change.
It uses a coarse retrieval stage followed by detailed scoring of shortlisted
images.

## Features

Frozen BPJDet-S (CrowdHuman Body–Head) supplies person boxes, head boxes and a
regressed head center for each body proposal. Each observed head is linked to
the nearest regressed center among eligible bodies. Eligibility requires
sufficient head area inside the body and a prediction within one head width and
height of the detected center. Distances use the original centers before
clipping crop boxes at the image boundary. The highest-confidence eligible head
claims a body first. [BPJDet association](https://arxiv.org/html/2304.10765).

Head NMS suppresses overlapping links unless both regressed points lie inside
their own head boxes and outside the other box. Body NMS prefers linked slots
and preserves overlapping bodies with distinct retained heads. A retained body
without a linked head uses its body view alone.

Frozen FAFA encodes each body and its observed head with the same image encoder.
A shared projection maps the two pooled views into the model space. Grounding
and context use their arithmetic mean when the head exists and the body alone
otherwise. Native target tokens and text-conditioned query tokens for FDA come
from the full body crop. Geometry throughout reasoning uses the body box. Frozen
CLIP ViT-B/32 represents the scene with 49 patches from a 224 by 224 input.

The CLIP text tower applies LoRA to the query and value projections of its last
two attention blocks. Each adapted projection adds `(alpha/r) B(Ax)` to the
frozen linear output. The default rank is 8 and alpha is 16. `B` starts at zero.
The adapted tower supplies token features for grounding and composition and a
global end-of-text embedding for state scoring. The token projection and LoRA
matrices train from the first epoch.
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
`background_logit`. BPJDet has already suppressed duplicate slots. The
winning Subject receives that crop's full confidence as detached membership.

The fixed `crop_log_softmax` owner rule uses

```text
owner_score(s, i) = logit(s, i) - logsumexp_j(logit(s, j))
```

The sum runs over all valid crops `j` in the same query image before selection.
The winner maximizes this score among active Subjects whose raw logit for `i` exceeds `background_logit`. Ties use the
higher raw logit, then the existing Subject order. With a single valid crop,
the rule uses the raw-logit tie break. Each selected crop has one owner and each
Subject may contain several people. Composition combines these memberships
with Subject roles and the requested change.

Membership and identity matching use predicted evidence at inference. Ground
truth annotations provide training supervision and evaluation labels.

### Annotation alignment

Training compares BPJDet's linked heads with the annotated heads in each image.
A pair is eligible when its IoU reaches `supervision.head_iou` (0.50) and the
annotated head center lies inside the corresponding body. Partial Hungarian
assignment maximizes the sum of `IoU - supervision.match_offset` (offset 0.30)
across the eligible pairs. Each slot and GT head can occur in one pair, and
leaving a slot unmatched has utility zero.

An IoU claim at the threshold reserves the GT head for the observed stage, even
when that claim loses the assignment or its center lies outside the linked body.
For a body without a detected head, fallback requires exactly one GT head
center among the unassigned and unclaimed annotations. The geometric assignment
resolves competition between these body slots. The chosen annotation supplies
the canonical ID. Slots without a usable assignment have an unknown ID.

Grounding and base identity learning use canonical IDs. Context verification
and conservative mining further require exactly one annotated head center
inside the body. Unknown slots are excluded from supervised identity and
grounding labels. At retrieval time all boxes, head validity, membership and
cross-image assignments come from model predictions.

## Retrieval and reasoning

Coarse retrieval combines identity similarity with global image-text state
similarity. A shared identity head maps each projected view to a normalized
128-dimensional embedding. For a query/target pair, identity similarity is
the mean of the body cosine and the head cosine when both heads are observed.
With either head missing it is the body cosine. The same metric serves identity
training, mining, coarse retrieval and fine assignment.

The fine score combines native FAFA evidence, identity coverage and a single
context score read from CLS after joint reasoning. Person tokens keep their
Subject roles and individual GROUP members throughout the context path.

### Partial identity assignment

For selected reference crop `i`, let `w_i` be its membership confidence divided
by the total confidence of its Subject. A target crop `j` is eligible when the
pairwise identity similarity defined above is strictly
greater than `identity_threshold`. Its utility is

```text
U[i,j] = w_i * (identity_similarity(i,j) - identity_threshold)
U[i,private_null(i)] = 0
```

The Hungarian algorithm maximizes total
utility over the selected reference crops across all Subjects. Each real target
can be used once, and every reference crop has its own null column. Cosine scores
are computed in FP32 and the assignment is detached. FAFA binding, coverage and
context all consume this assignment. Coverage averages the matched confidence
fraction over active Subjects, with zero for an empty Subject.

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
members.

During the first `train.context_warmup_epochs` epochs, `grounding.binding` and
`reasoning_binding` refer to the same `EvidenceBinding` instance. Warmup validation selects the best base with the context coefficient fixed
at zero. At the start of the first context epoch the model restores that base,
copies the warmed binding to an independent `reasoning_binding`, and freezes
grounding, shared visual/person projections, the identity head, global state
projections and the entire text encoder. Without validation the transition
uses the last warmup state. Only context-side modules and composition update
in the second phase. With validation the final checkpoint is selected among
evaluated context epochs.

`TargetPersonBuilder` projects evidence and center/size geometry and normalizes
their sum. `n_miss` is one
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
target-side binding and context-specific projections. The matching base stays fixed.

The supplied configuration uses context weight 1.0 and temperature 0.1. Its
context rejection weight is 0.0. Training reads `a_train=0.04` and
`b_train=0.025` from the retrieval configuration. Validation searches the `(a,b,eta)`
grid of 560 combinations independently of these training coefficients.
Epochs 1–4 train grounding, identity, coarse ranking and state with text
adaptation. Context starts at epoch 5. The sampling warmup controls when
mining and any configured rejection objective start.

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

Mining uses `b=0` on the screened semantic/wrong-ID union. The supplied
sampler reserves the two highest-ranked eligible same-ID negatives when its
mined quota permits, then samples the other mined slots from the same window.
A positive `semantic_context_quota` optionally ranks covered same-ID negatives
by raw H for replacement of randomly drawn mined slots.
When context rejection is enabled, the miner computes H on the screened
wrong-ID group (including zero overlap and partial identity). On that list it compares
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

## Configuration and checkpoints

The run saves one model and optimizer directly to `output.dir`. Validation
publishes `best.pt` and `selected.yaml`. Its checkpoint and coefficients are
used together on test. `last.pt` records progress for exact resume with the
same source, configuration, caches and runtime. See the
[run guide](proposed_runs.md) for commands and artifact locations.
