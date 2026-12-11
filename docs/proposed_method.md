# Referential Composition Retrieval: SigLIP 2 D + A4

RCR takes a reference photo, one description per Subject and a requested
change. Each detection belongs to one Subject or to background, and a Subject
can own several detections. Retrieval reads only the public query (Subject
slots, `final_desc`, `final_change`), images and frozen caches. Identities,
case labels, head annotations, positives and reviewed text pairs are TRAIN
supervision or evaluation metadata.

```text
BPJDet-S → SigLIP 2 → selector ownership → identity D → full-gallery coarse
→ Top-500 → partial Hungarian → one assignment for coverage, confidence and A4
→ final ranking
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

## Ownership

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

## Training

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
  split. Scheduled VAL evaluations select the checkpoint by `checkpoint_score`.
- **Calibration** with the fitted model: L2 0.03 logistic confidence
  (balanced per query and class, album-held-out diagnostics), fallback margin
  (median gap of correct complete links, floor 0.02) and σ (median per-query
  IQR of `H_bound`, ≥4 supported candidates, floor 0.20), all on TRAIN.

The threshold, coarse/fine weights, and final score weights come from the
shared `recipe` in the config. The archived FAFA architecture and A0–A5
ablations live in `archive/` and `scripts/experiments/`.
