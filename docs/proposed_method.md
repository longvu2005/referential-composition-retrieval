# Proposed method: D + A4, learned grounding and APSI

The coarse stage (stage 1) produces the full-gallery ranking and Top-K bank.

RCR takes a reference photo, one description per Subject and a requested
change. Each detection belongs to one Subject or to background, and a Subject
can own several detections. Retrieval reads only the public query (Subject
slots, `final_desc`, `final_change`), images and frozen caches. Identities,
case labels, head annotations, positives and reviewed text pairs are TRAIN
supervision or evaluation metadata.

```text
BPJDet-S → SigLIP 2 → coarse (D + A4, full-gallery ranking)
→ learned reference membership → stage 2 (identity-bound APSI on Top-K)
→ complete-gallery evaluation
```

## Features

BPJDet-S supplies body and observed-head boxes in a fixed slot order for
reference and target images. Frozen SigLIP 2 Base/16-256
(`google/siglip2-base-patch16-256`, revision
`3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`) runs in eval mode. Body and head
crops are cut on the original RGB image at the BPJDet pixel boxes, resized with
aspect-preserving BICUBIC letterboxing to 256×256 and passed through the slow
processor with `do_resize=False`. The 768-dimensional `pooler_output` is the
crop vector (FP32 compute, FP16 storage); an invalid head is the zero vector.
The image global vector is the pooled output of the letterboxed full image.

Native text vectors split the pinned tokenizer output into blocks of 63
content tokens plus EOS, right-pad to 64, pool every block, sum the pooled
vectors weighted by block length including EOS, and L2-normalize. Selector,
caption and A4 role prompts are separate texts; an empty A4 clause is zero.

## coarse ownership

Queries with exactly two singular public selectors and at least one reference
detection use the residual selector. Its base score is
`18·(0.8·mean_body_cos + 0.2·mean_head_cos) + 1.6·explicit_cue` (head cosine
falls back to body cosine), plus a 16→32→1 GELU calibration MLP on the cosines
×10, nine whole-image geometry values and three cues, plus the residual
`4·cos(P_text(mean selector), P_vision([body, head]))` with 768→48 and 1536→48
projections. Joint decoding gives each slot its own calibrated NULL, uses a
real detection at most once and reports the MAP posterior
`exp(best − logsumexp(valid joint scores))`. Two distinct non-NULL detections
without a tie produce one-hot membership.

All other queries (single selectors, plural selectors, ties, NULL) use
SubjectGrounding fitted on TRAIN. It reads reference scene/ROI evidence and
selector tokens, then computes exclusive membership
with background logit 0 and no box suppression. GROUP Subjects can own several
detections. The selector posterior is kept for the confidence features even
when a query falls back. Ownership never reads the requested change.

## Identity D and coarse retrieval

Two `Linear(768, 256, bias=False)` projections, one for bodies and one for
heads, are shared by reference and target crops. Native vectors are normalized
before and learned vectors after the projection. The identity cosine `M[i,j]`
averages body and head cosines when both heads are valid and uses the body
cosine otherwise (FP32).

With `p[k,i]` the membership normalized within Subject `k` (denominator
`clamp_min(1e-6)`) and `w[i] = mean_k p[k,i]` over all active Subjects, the raw
coarse identity of a gallery image is
`Σ_i w[i]·max_j M[i,j] − (1 − Σ_i w[i])`, with `max_j M = −1` for an image
without detections. The caption prompt lowercases `final_change`, removes the
`then retrieve target images where` prefix, replaces Subject mentions with a
person, another person or a group of people, and prepends `a photo of `.
Identity and caption cosine are population z-scored over the query's eligible
gallery (floor 1e-6). The coarse score is `0.25·z_identity + 0.75·z_caption`;
the reference image is excluded and gallery order resolves ties.

## Shared assignment and D score

Inside the Top-500, one partial Hungarian assignment per candidate matches the
owned reference detections to target detections with private NULLs, a strict
`> threshold` acceptance (seed-specific), membership-weighted utility and each
target used at most once. The same assignment and cosine table give:

- coverage: the matched membership fraction per Subject, averaged over Subjects;
- matched identity: `Σ_i w[i]·M[i, a(i)]` with NULL contributing 0, z-scored
  over the Top-500 (floor 1e-6);
- the D score `S_D = [z_identity, z_caption, coverage, z_matched] · fine_weights`.

## Identity confidence

A candidate has complete support when every Subject has exactly one matched
detection among its owned detections. Otherwise `g = 0`. When each Subject owns
exactly one reference detection, six features (min and mean matched cosine,
min margin to the best valid alternative target, mean margin to the swapped
targets, selector posterior, both target heads valid) are standardized and
passed through the TRAIN logistic model. Otherwise complete candidates use
`clamp((min_similarity − threshold) / margin, 0, 1)`. Confidence applies only to
queries in the selector route.

## Bound Hybrid Context (A4)

When building the frozen coarse A4 bank for stage 2, the selector keeps its
route, eligibility and confidence metadata while membership comes from the
learned grounding. Only the membership matrix is replaced; the selector route
still controls the confidence features.

Conditions parse role-ordered clauses, positional cues and relations
(left/right of, beside, holding, …) from the public `final_change`. On
supported candidates A4 reads the two matched target crops in Subject order and
the target global vector:

```text
local = 0.85·body + 0.15·head
H = 0.65·local + 0.35·(body − scene) + 0.5·(body − crossed body)
    + 1.1·horizontal + 0.3·position
```

All terms are ×10 cosine differences except `horizontal =
mean tanh(sign·dx/0.035)` and the positional cue. `H_swap` scores the same
crops with the two target slots exchanged. With
`center(q) = nanmedian_q((H_bound + H_swap)/2)` over supported candidates (0
when none), `R = tanh((H_bound − center)/σ)` and `R = 0` outside support:

```text
S_final = S_D + identity_weight·g + context_weight·g·R
```

The Top-500 is reranked stably (ties keep coarse order) and the coarse tail is
appended, so every eligible image appears once.

## coarse training

- **SubjectGrounding** uses class-balanced owner NLL on aligned detections
  across TRAIN queries, including group Subjects. Known bystanders supervise
  background. Unknown and ambiguous slots are masked. AdamW defaults to
  six epochs, batch 24, lr 0.0003 and weight decay 0.001.
- **Identity D**: per-view supervised contrastive training on TRAIN crops with
  identities aligned to BPJDet heads; each update samples at most 32 IDs with
  ≥2 crops and 4 crops per ID; AdamW, 450 updates, lr 0.001, temperature 0.14,
  weight decay 0.02; the head view uses valid heads only.
- **Selector**: masked NLL with learned NULL on TRAIN queries, album-hash
  calibration split, AdamW 14 epochs, batch 64, lr 0.001 and weight decay 0.025.
  the NULL offset `{−1, −0.5, 0, 0.5, 1}` is chosen on the TRAIN calibration
  split. TRAIN calibration hashes connected album-component representatives.
  Scheduled VAL evaluations select the checkpoint by `checkpoint_score`.
- **Calibration** with the fitted model: L2 0.03 logistic confidence
  (balanced per query and class, album-held-out diagnostics), fallback margin
  (median gap of correct complete links, floor 0.02) and σ (median per-query
  IQR of `H_bound`, ≥4 supported candidates, floor 0.20), all on TRAIN.

The threshold, coarse/fine weights and score weights come from the shared
`recipe` in the config. coarse settings stay at the top level of
`configs/proposed.yaml`.

## Learned reference grounding

`src/rcr/proposed/grounding/` predicts which reference detections each Subject
denotes for stage 2. A Subject may own several people. For description vector
`t_k`, frozen description token states `h_ki`, body/head vectors and geometry
`g_j`, the membership model computes:

```text
s_kj = a cos(t_k, body_j) + c cos(t_k, head_j)
     + kappa cos(L t_k, V [body_j; head_j])
     + (G concat_{h=1,2} sum_i alpha_kih h_ki) · g_j
     + gain sigmoid(w · [t_k; 1]) (L_kj - stopgrad(max_j L_kj))
alpha_kh = softmax_i(W_h h_ki),  h in {1, 2}
L_kj = log sum_{j' != j} pi(j' | j) exp(c(t_k, j'))
log p(n | t_k) = log_softmax(C [t_k; 1]),  n in {1, ..., 5, 6+}
```

Two token-attention heads pool L2-normalized description token states for the
geometry read. The latent context term reads another person through a learned
relative geometry kernel `pi`. `c(t_k, j')` is scaled frozen body/head cosine
evidence. Before gating, the log-sum-exp subtracts its detached per-Subject
maximum across detections; detections without a permitted context person use
zero (and contribute zero to that maximum).
Exact MAP decoding chooses exclusive, non-empty sets when enough detections
are available:

```text
max_{M_1..M_S} sum_k [log p(|M_k| | t_k) + sum_{j in M_k} (s_kj - beta)]
subject to M_k intersect M_l = empty for k != l, |M_k| >= 1
```

When there are fewer detections than Subjects, each detection is assigned to
its best Subject and empty Subject sets are permitted. With no detections all
sets are empty.

Training combines per-detection cross-entropy over background and Subjects,
count-prior cross-entropy and within-set contrast. Only TRAIN annotations
supervise membership. TRAIN predictions use album folds out of fold; VAL
predictions use a model fitted on all annotated TRAIN queries. Settings live
in top-level `grounding`, separate from coarse `train.grounding`.

## Stage 2: identity-bound APSI

`src/rcr/proposed/rerank/` reads frozen coarse Top-K lists, identity
projections, learned reference members, Subject condition views, crop vectors
and a rank-R scene patch cache. Every candidate person is retained. For each
reference member and candidate person, `phi` reads standardized identity
similarity and body/head condition evidence from that same person. Condition
evidence adds a rank-r bilinear reader to the frozen cosine.

Subject condition views use the nine learned SGTS position ownership weights
shipped in `evidence.subject_views.ownership_weights`; no separate ownership
checkpoint is needed. See the [evidence guide](../src/rcr/proposed/evidence/README.md).

The APSI patch cache reproduces the locked model's JPEG-95 letterboxed
transport: images are letterboxed to 256 pixels and round-tripped through
JPEG before patch extraction. `evidence.apsi_cache.jpeg_quality` defaults to
95; `null` selects lossless letterboxing.

Adaptive Person-Scene Interaction (APSI) mixes body crop evidence with
person-anchored scene evidence:

```text
context = sum_t softmax_t(T gamma(v) z_t · P^T v + beta(t | box_j, v)) c(v, u_t)
share = sigmoid(b0 + w0 · v - kappa (logsumexp_t - log P))
body = share * crop_body + (1 - share) * context
```

Here `v` is the Subject condition view, `u_t` a scene token and `z_t = P^T u_t`
its cached projection. The position logits anchor token selection to the
candidate person's box. `log P` in the gate denotes the log token count.
Head evidence remains a crop read. For each reference member, person pooling
is `[sum_j e_j / (n + 1); max_j e_j]`, with both channels zero for an empty
candidate. It then averages over valid reference members to form `z`. Fusion
combines this summary with standardized image features `d`: the four D image
components `[z_identity, z_caption, coverage, z_matched]` and
`log(1 + people)`:

```text
S_stage2 = S_D + rho([z; d])
```

`S_D` is the stored D base score. The residual output starts at zero, so a
fresh model exactly reproduces that score. Training uses TRAIN lists and a
Full Positive listwise loss. Pair moments use frozen crop cosines, excluding
the APSI mixture, over valid reference members from the first configured
1,536 TRAIN queries per coarse seed. Their mean and population standard
deviation are accumulated in FP64, cast to FP32 and floored at `1e-6`. Image
moments use all TRAIN lists across coarse seeds, with PyTorch's sample
standard deviation and the same floor.

Training runs 20 shuffled epochs with batch size 96, including partial final
batches: 1,020 updates for 4,893 TRAIN queries. This is the reproduction of the
locked 1,000-step recipe. Evaluation averages metrics
over coarse and fit seeds, appends the frozen coarse tail and reports binding
diagnostics with condition evidence moved between people and Subjects swapped.
TRAIN banks use partitioned galleries without coarse tails, so
`evaluate-rerank --split train` refuses complete-gallery evaluation.

Stage-2 model, training and evaluation settings live in `rerank.model`,
`rerank.train` and `rerank.evaluate`; frozen input paths live in `evidence`.
One top-level `ablation` selects a module replacement under
`src/rcr/proposed/ablation/`; `null` selects the main model. See the
[ablation list](../src/rcr/proposed/ablation/README.md).
