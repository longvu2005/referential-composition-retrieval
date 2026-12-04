# Proposed method

The RCR model combines identity evidence with the requested visual change.
It uses a coarse retrieval stage followed by detailed scoring of shortlisted
images.

## Features

Frozen BPJDet-S (CrowdHuman Body–Head) supplies person boxes, head boxes and a
regressed head center for each body proposal. Each observed head is linked to
the nearest regressed center among eligible bodies. The fraction of its area
inside the body must exceed `detector.head_inside`, and the prediction must
lie within one head width and height of the detected center. Distances use the
original centers before clipping crop boxes at the image boundary. The
highest-confidence eligible head claims a body first.
[BPJDet association](https://arxiv.org/html/2304.10765).

Head NMS uses `detector.head_iou` to suppress overlapping links unless both
regressed points lie inside their own head boxes and outside the other box.
Body NMS uses `detector.body_iou`, prefers linked slots and preserves
overlapping bodies with distinct retained heads. A retained body without a
linked head uses its body view alone.

Frozen FAFA encodes each body and its observed head with the same image encoder.
A shared projection maps the two pooled views into the model space. Reference grounding
and composition use their arithmetic mean when the head exists and the body alone
otherwise. Native target tokens and text-conditioned query tokens for FDA come
from the full body crop. Geometry throughout reasoning uses the body box.
Frozen SigLIP 2 Base/16-256 supplies a 16 × 16 scene patch grid and the
global image embedding. Grounding and target reasoning share the scene
encoder and patch projection.

When `model.text_lora.enabled` is active, the SigLIP 2 text tower applies LoRA to
the query and value projections in the final `model.text_lora.last_layers`
attention blocks. Each adapted projection adds `(alpha/r) B(Ax)` to the frozen
linear output. The `model.text_lora.rank` and `model.text_lora.alpha` settings
determine `r` and `alpha`, and `B` starts at zero. The adapted tower supplies
token features for grounding and composition and a pooled global text embedding
for state scoring. SigLIP 2 pools the final position of its fixed 64-token
blocks. The token projection and enabled adapters train during warmup.
See the [feature contracts](feature_contracts.md) for compatibility requirements.

## Grounding and composition

Grounding associates Subject descriptions with people in the reference image.
The source selector adds projected normalized box center and size to each
body/head crop token. The crop attends directly to the words of a single
Subject description, then reads scene patches intersecting its box and one
adjacent patch ring, with geometric attention bias and residual normalization.
A linear head produces one logit per Subject and crop. Each matched target
person reads the composed query, then all target scene patches.

For each valid crop, normalize over active Subjects and a background logit of
zero. Coarse training, retrieval and mining pool with these soft probabilities.
For fine matching, choose the active Subject with the highest crop logit and
accept the crop only if that logit exceeds `retrieval.tau_bg` (−2 in the main
config). Use the winning Subject's probability from the zero-background
softmax as detached membership. Subject order resolves foreground ties. Use
this rule for context training, fine mining, and retrieval. Several crops may
belong to one Subject and a Subject may have no selected crop.

Membership and identity matching use predicted evidence at inference. Ground
truth annotations provide training supervision and evaluation labels.

### Annotation alignment

Training compares BPJDet's linked heads with the annotated heads in each image.
A pair is eligible when its IoU reaches `supervision.head_iou`, the annotated
head center lies inside the corresponding body, and
`IoU - supervision.match_offset` is positive. Partial Hungarian assignment
maximizes the sum of these weights across the image. Each slot and GT head
can occur in at most one pair. Leaving a slot unmatched has utility zero.

A linked head claims a GT head when it meets the IoU threshold, including when
its center test fails or the pair loses the assignment.
For a body without a detected head, fallback requires exactly one GT head
center among the unassigned and unclaimed annotations. The geometric assignment
resolves competition between these body slots. The chosen annotation supplies
the canonical ID. Slots without a usable assignment have an unknown ID.

Known crop IDs supervise the owner's negative log probability, including
background for known IDs outside all requested Subjects. Average first within
each represented class, then across those classes in the query. For an unknown
crop, the observed disjoint-head evidence can exclude a subset D of Subjects.
Its weak loss is -log(1 - sum of owner probabilities over D). Add 0.2 times
the mean over weakly labelled crops, then average over supervised queries.
Crops with neither known ID nor an exclusion contribute no grounding loss.

Identity learning uses canonical IDs. Supplemental IDs for conservative crop
mining require exactly one annotated head center inside the body, counting all
annotations. At retrieval time all boxes, head validity, membership and
cross-image assignments come from model predictions.

## Retrieval and reasoning

Coarse retrieval combines identity similarity with global image-text state
similarity. A shared identity head maps each projected view to a normalized
embedding of dimension `model.identity_dim`. For a query/target pair, identity
similarity is the mean of the body cosine and the head cosine when both heads
are observed. With either head missing it is the body cosine. The same metric
serves identity training, mining, coarse retrieval and fine assignment.

The fine score combines native FAFA evidence, identity coverage and a single
context score read from CLS after joint reasoning. Person tokens keep their
Subject roles and individual GROUP members throughout the context path.

### Partial identity assignment

For selected reference crop `i`, let `w_i` be its membership confidence divided
by the total confidence of its Subject. A target crop `j` is eligible when the
pairwise identity similarity is strictly greater than
`model.fine_matching.identity_threshold`. Its utility is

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

For each assigned detection `j = pi(k)`, the owning Subject's FAFA query
selects the six native body tokens with highest cosine similarity. Context
projects and normalizes their mean. The shared `person_proj` projects a cached
pooled head when observed. An observed head contributes half the person vector.
A missing head uses the projected body alone.
The matched person attends to all valid composed query keys (CLS, change text and
Subject-person slots) with their existing membership priors. It then attends to
all target scene patches with the learned geometry bias from its matched body box.

```text
b_j = LN(W_context mean(top_k_body_j))
p_j = (b_j + person_proj(head_j)) / 2   if head_valid_j
    = b_j                              otherwise
d_k = LN(p_j + Dropout(Attention(p_j, R, R; query.prior)))
v_k = LN(d_k + Dropout(Attention(d_k, scene, scene; G(box_j))))
```

The target builder applies its residual FFN and normalization to `v_k` before
the evidence and box projections above. Each result returns to its assigned
Subject-person slot. GROUP members keep separate vectors.

FDA uses the same token mean before the context projection. Its dot product
with the normalized FAFA query gives the mean selected cosine score up to
FP32 rounding. Subject pooling aggregates these scalars into binding score `B`.
The default `model.fda_k` is 6.

During the first `train.context_warmup_epochs` epochs, `grounding.binding` and
`reasoning_binding` refer to the same `EvidenceBinding` instance. Warmup
validation selects the best base with the context coefficient set to zero.
At the start of the first context epoch the model restores that base,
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
runs once afterward. Only CLS produces a scalar. The scalar MLP runs in FP32 so opposite-signed
pairwise gradients accumulate consistently across context chunks. `A` uses `query.prior` for
reference keys, zero for valid pair keys, and `-inf` for masked keys. Matched
person-to-person edges additionally receive a per-head directed geometry bias:

```text
Linear_geo([cx_b-cx_a, cy_b-cy_a, log(w_b/w_a), log(h_b/h_a), IoU(a,b)])
```

All other edges receive zero additional geometry. Sizes and IoU denominators
are clamped at `1e-6`; geometry and biased self-attention run in FP32 under AMP.
The match gate is equivalent to `coverage > 0` for this assignment. It uses
`where` to return exactly zero for all-missing targets and the full CLS score
for any target with a match.

## Objective and ranking

The bounded scorer uses native FAFA binding `B`, matching coverage `C` and the
context reasoner's raw output `H`.

```text
S0(t) = z(B(t) + 0.06 C(t)) + 0.125 z(coarse(t))
R(t)  = b tanh((H(t) - context_center) / context_scale)
R(t)  = 0 when C(t) = 0
S(t)  = S0(t) + R(t)
pair_loss(p, n) = softplus((S(n) - S(p)) / 0.12)
```

Both z-scores use population standard deviation on the same finite coarse
Top-500. Validation applies the configured acceptance threshold (−2 in
`configs/proposed.yaml`) in every phase. Warmup validation sets `R=0`.
Coarse order breaks ties and supplies the gallery tail after the shortlist.
The main configuration uses `b=0.12`. The first TRAIN mining pass estimates
the logit center by the median and the scale by IQR / 1.349 with a minimum
scale of 1.0. Mining, training, validation and retrieval use the resolved
values for the rest of the run.

At the start of the context phase, the miner computes and stores `S0` before
selecting a candidate pool. It refreshes `S` over the retained candidates each
epoch. It prioritizes negatives by potential AP impact, score margin and the
range the residual can change. The sampler reserves slots for reviewed
different-condition negatives from original queries and for candidate diversity.
The semantic loss compares covered Full Positives with same-ID negatives using
the deployed score. Verified reciprocal contrasts put both original queries
and both target images in one batch. The auxiliary loss on the normalized
raw logits compares two images for each condition and two conditions for
each image. A squared penalty limits excursions past 1.5 normalized logit
units. For wrong-ID negatives, the rejection hinge activates when context
reverses a strictly correct ordering under the base score.

After the split, gradients through `H` reach composition, target-side binding,
the context token projection, the target builder and the reasoner. Query
membership, target assignment and the frozen shortlist score are detached.
The GPU path gathers matched native tokens and loads scenes in chunks. Activation
checkpointing recomputes the neural context path during backpropagation.
See [GPU performance](gpu_performance.md) for profiling and runtime settings.

Validation and offline replay use the same bounded score and coefficients.
Historical linear artifacts retain their recorded scorer and calibration
options. Test uses the validation selection from the
[benchmark protocol](benchmark_protocol.md).

## Configuration and checkpoints

The run saves one model and optimizer directly to `output.dir`. Validation
compares warmup and context checkpoints by the same checkpoint score and retains
the earlier checkpoint on ties. `best.pt` and `selected.yaml` bind the
winning checkpoint to its coefficients, including zero context when the warmup
model wins. `last.pt` records progress for exact resume with the
same source, configuration, caches and runtime. See the
[run guide](proposed_runs.md) for commands and artifact locations.
