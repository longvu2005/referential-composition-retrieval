# WhoWeave: reference set grounding, coarse retrieval, and direct reranking

The coarse stage (stage 1) produces the full-gallery ranking and Top-K bank.
The direct reranker uses Adaptive Person-Scene Interaction (APSI).

Referential Composition Retrieval (RCR) takes a reference photo, one description per Subject and a requested
change. Each detection belongs to one Subject or to background, and a Subject
can have several reference members. Retrieval reads only the public query (Subject
slots, `final_desc`, `final_change`), images and frozen caches. Identities,
case labels, head annotations, positives and reviewed text pairs are TRAIN
supervision or evaluation metadata.

```text
BPJDet-S / SigLIP 2 → reference set grounding → M → S_init full-gallery order
→ frozen Top-K banks / shared sentences / scene tokens
→ separately fitted Subject reader → direct APSI scoring on Top-K
→ complete-gallery evaluation (coarse tail retained)
```

## Components and implementation

Symbols follow the descriptions below; file links point to the defining module.
B denotes queries, S Subjects, K shortlist images, J detections per image,
R reference members, N packed candidate detections, and P scene tokens. Each module implements
one component; the driver only sequences stages.

| Component / quantity | Defining file:function |
| --- | --- |
| Frozen crop, scene and native-text construction | [features/build.py](../src/rcr/whoweave/features/build.py):`build_feature_caches` |
| Native body/head representation and identity cosine | [coarse/identity.py](../src/rcr/whoweave/coarse/identity.py):`crop_representation`, `identity_similarity` |
| TRAIN contrastive identity projections | [coarse/identity.py](../src/rcr/whoweave/coarse/identity.py):`train_identity_projections` |
| ReferenceSetGrounder logits s, count prior and exclusive background | [grounding/model.py](../src/rcr/whoweave/grounding/model.py):`ReferenceSetGrounder.forward`, `.logits` |
| Membership objective and exact maximum a posteriori (MAP) member sets M | [grounding/model.py](../src/rcr/whoweave/grounding/model.py):`membership_loss`, `decode_member_sets` |
| Identity-and-album out-of-fold (OOF) TRAIN / full-TRAIN public VAL/TEST predictions | [grounding/train.py](../src/rcr/whoweave/grounding/train.py):`train_grounding` |
| Single M reader, validation, immutable SHA and binary M [S,Jref] | [coarse/membership.py](../src/rcr/whoweave/coarse/membership.py):`ReferenceMembershipPredictions`, `load_reference_membership` |
| Subject weights, raw identity, population z-scores | [coarse/scores.py](../src/rcr/whoweave/coarse/scores.py):`subject_weights`, `gallery_identity_score`, `gallery_population_zscore` |
| Full-gallery ranking, stable Top-K and retained tail | [coarse/ranking.py](../src/rcr/whoweave/coarse/ranking.py):`retrieve_rankings` |
| VAL checkpoint selection and TEST binding | [coarse/selection.py](../src/rcr/whoweave/coarse/selection.py):`validate_candidate`, `ensure_selection`; [coarse/retrieve.py](../src/rcr/whoweave/coarse/retrieve.py):`check_validation_selection` |
| Frozen banks: caption, log count, all members and labels | [evidence/candidate_bank.py](../src/rcr/whoweave/evidence/candidate_bank.py):`build_candidate_banks`, `pack_candidate_bank`, `candidate_labels` |
| Frozen Subject views and reader fit | [reader/model.py](../src/rcr/whoweave/reader/model.py):`RoleReader`, `SubjectConditionReader`; [reader/fit.py](../src/rcr/whoweave/reader/fit.py):`train_role_reader` |
| Shared sentence | [evidence/condition_sentences.py](../src/rcr/whoweave/evidence/condition_sentences.py) `SentenceEncoder`, `build_condition_sentences` |
| Vision pooling-head scene tokens, TRAIN basis, z_t and geometry | [evidence/scene_tokens.py](../src/rcr/whoweave/evidence/scene_tokens.py):`scene_token_vectors`, `fit_scene_basis`, `detection_patch_boxes`, `build_scene_token_cache` |
| Packed person tables and 33 relative-position buckets | [rerank/evidence.py](../src/rcr/whoweave/rerank/evidence.py):`RerankerEvidence`, `SceneTokenCache` |
| Bound identity/body/head condition evidence | [rerank/model.py](../src/rcr/whoweave/rerank/model.py):`IdentityBoundPairReader.identity`, `.conditions`, `IdentityBoundReranker.features` |
| APSI token logits, scene attention and crop/scene share | [rerank/model.py](../src/rcr/whoweave/rerank/model.py):`AdaptivePersonSceneInteraction.selection`, `.context`, `.mix` |
| phi, person pooling z, direct rho over person and image evidence | [rerank/model.py](../src/rcr/whoweave/rerank/model.py):`IdentityBoundReranker.make_person_encoder`, `PersonEvidencePooling.forward`, `DirectFusion.forward`, `IdentityBoundReranker.forward` |
| TRAIN normalization moments and listwise objective | [rerank/train.py](../src/rcr/whoweave/rerank/train.py):`fit_normalization_moments`, `fit_reranker`; [rerank/metrics.py](../src/rcr/whoweave/rerank/metrics.py):`listwise_loss` |
| Complete-gallery metrics, reassigned and membership-swap probes | [rerank/evaluate.py](../src/rcr/whoweave/rerank/evaluate.py):`score_shortlist`, `evaluate_reranker`; [rerank/metrics.py](../src/rcr/whoweave/rerank/metrics.py):`per_query_gallery_metrics` |
| Fit-seed Mean ± sample Std and paired album-bootstrap confidence interval (CI) | [rerank/results.py](../src/rcr/whoweave/rerank/results.py):`seed_statistics`, `paired_delta`, `aggregate_results` |
| Consumed-value provenance and manifest | [rerank/provenance.py](../src/rcr/whoweave/rerank/provenance.py):`evidence_fingerprint`; [rerank/results.py](../src/rcr/whoweave/rerank/results.py):`evaluation_manifest` |
| Scorer and condition evidence per arm | [ablation/__init__.py](../src/rcr/whoweave/ablation/__init__.py):`ABLATION_REGISTRY`, `build_reranker`, `load_reranker_evidence` |

Architecture constants such as geometry bins, projection dimensions
and the reserved APSI initialization draw are fixed.
They are defined in `coarse/contracts.py`, `grounding/model.py` and
`rerank/model.py`; they are not fallback values for configuration keys.

## Frozen representations

BPJDet-S supplies body and observed-head boxes in a fixed slot order for
reference and target images. Frozen SigLIP 2 Base/16-256
(`google/siglip2-base-patch16-256`, revision
`3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`) runs in eval mode. Body and head
crops are cut on the original RGB image at the BPJDet pixel boxes, resized with
aspect-preserving BICUBIC letterboxing to 256×256 and passed through the slow
processor with `do_resize=False`. The 768-dimensional `pooler_output` is the
crop vector (FP32 compute, FP16 storage); an invalid head is the zero vector.
The image global vector is the pooled output of the letterboxed full image.

Pooled text vectors split the pinned tokenizer output into blocks of 63
content tokens plus an end-of-sequence (EOS) token, right-pad to 64, pool every block, sum the pooled
vectors weighted by block length including EOS, and L2-normalize.

## Public condition text

Both exports call [canonical_condition](../src/rcr/whoweave/features/public_text.py)
under `whoweave-shared-anonymized-v1`. It converts `’` to `'`, collapses whitespace,
case-folds, removes a leading `then retrieve target images where` command and
strips trailing spaces and `. ; ! ?`. A command inside the sentence stays in place.
The public list supplies one or two distinct IDs for validation. Unknown mentions
raise an error. Both branches replace `Subject 1` with `a person` and every other
valid `Subject N` with `another person`, regardless of mention order. The phrase
`the members of Subject N` takes precedence and becomes `a group of people`.
Repeated mentions follow the same rule. Surrounding words and verbs stay unchanged.
The code never infers cardinality from a case, labels, identities or detections.

| Input or branch | Text |
|---|---|
| Public change | Then retrieve target images where Subject 2 is standing while Subject 1 is looking at Subject 2. |
| Caption | a photo of another person is standing while a person is looking at another person |
| Shared condition | a photo where another person is standing while a person is looking at another person |
| Public group change | The members of Subject 1 are sitting together. |
| Shared group body | a group of people are sitting together |

A nonempty body with no mentions passes through unchanged after normalization.
An empty body yields `a photo of` and no condition row. Caption and condition
use separate readouts and caches. The shared sentence remains the global/image condition. The Subject reader
provides separate per-Subject condition vectors to person crops and APSI.

## Frozen reference membership

Coarse and stage 2 read one frozen `ReferenceSetGrounder` prediction, the
`grounding.predictions_path` table written by `train-grounding` (see Learned reference set grounding
below). TRAIN rows are identity-and-album-disjoint out-of-fold predictions; VAL/TEST rows come
from the model fitted on all of TRAIN. The decoded member sets become a binary
Subject × reference-detection membership matrix; nothing is refitted or
re-decoded. GROUP Subjects can have several reference members.
Reference membership loading never reads the requested change. The checkpoint
records the membership file's SHA-256 and refuses any other file.

## Identity representation and initial retrieval

Two `Linear(768, 256, bias=False)` projections, one for bodies and one for
heads, are shared by reference and target crops. Native vectors are normalized
before and learned vectors after the projection. The identity cosine `C[i,j]`
averages body and head cosines when both heads are valid and uses the body
cosine otherwise (FP32).

With `p[k,i]` the membership normalized within Subject `k` (denominator
`clamp_min(1e-6)`) and `w[i] = mean_k p[k,i]` over all active Subjects, the raw
coarse identity of a gallery image is
`Σ_i w[i]·max_j C[i,j] − (1 − Σ_i w[i])`, with `max_j C = −1` for an image
without detections. The caption uses the anonymized body above.
Identity and caption cosine are population z-scored over the query's eligible
gallery (floor 1e-6). The initial retrieval score is `0.25·z_identity + 0.75·z_caption`;
the reference image is excluded and gallery order resolves ties.

## Initial retrieval and shortlist

The stable prefix of `S_init` gives the candidate IDs and bank order. K comes
from `coarse.scoring.shortlist_size` (default 500). The bank preserves each
caption z-score from the full non-self gallery, with an FP16 storage
round-trip. The second column is FP32
`log1p(n)`, where n counts valid person detections from gallery offsets.
An empty image contributes zero to this column regardless of batch padding.

Detection-to-GT supervision and grounder decoding use assignment solvers.
Pairwise identity similarity still contributes to person evidence. Sorting
the direct scores preserves initial ties and appends the original tail.

## Coarse retrieval training

- **Identity representation**: the unchanged per-view supervised contrastive objective,
  AdamW lr 0.001, temperature 0.14, decay 0.02, up to 32 identities and 4
  crops/identity. The audited frozen TRAIN alignment yielded 1,405 eligible IDs in each
  view. The fit records the actual counts. Gradient accumulation is 1; both view losses are averaged in one update.
  One nominal sampling epoch is `ceil(max(N_body,N_head)/32)=44` independent
  batches. It is a sampling epoch, not guaranteed identity coverage: identities
  may recur across batches.
  Round `450/44=10.22727` to the nearest whole epoch: **10 epochs = 440 updates**
  (2.22% fewer than 450). The dataset/cache SHA bindings refuse changed fitting inputs; observed pool counts are fitting reports, not YAML statistics.
- **Membership**: seed s's OOF TRAIN membership only; its SHA binds the checkpoint.
- **Selection**: evaluate epochs **3, 7, 10** on VAL after the identity update.
  Maximize unrounded CandidateRecall@K (fraction of Full positives in the
  initial shortlist), breaking ties by earliest epoch. Full and Macro mAP of
  the initial order are diagnostics only. All sampling epochs complete.


## Learned reference set grounding

`src/rcr/whoweave/grounding/` predicts which reference detections each Subject
denotes for coarse retrieval and stage 2. A Subject may own several people. For description vector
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
zero and are excluded from that maximum; an entirely invalid row uses finite zero.
Exact MAP decoding chooses exclusive, non-empty sets when enough detections
are available:

```text
max_{M_1..M_S} sum_k [log p(|M_k| | t_k) + sum_{j in M_k} (s_kj - beta)]
subject to M_k intersect M_l = empty for k != l, |M_k| >= 1
```

When there are fewer detections than Subjects, each detection is assigned to
its best Subject and empty Subject sets are permitted. With no detections all
sets are empty.

Training combines the unchanged per-detection cross-entropy over background and
Subjects, count-prior cross-entropy and within-set contrast. Each pipeline seed
s in **[0, 7, 21]** initializes every fold and full-TRAIN model with s. All six
models train **15 epochs**, saving epochs **5, 10, 15**. The full-TRAIN model's
VAL aligned-Subject mean F1 selects e*, ties choosing the earliest snapshot. Each
fold predicts its held-out TRAIN queries at that same e*. VAL uses the selected
full-TRAIN model. TEST prediction happens only in the locked test workflow,
using public inputs, with no refit.

`aligned_subject_mean_f1` is the mean of Subject-set F1 over queries in which
each Subject has at least one aligned detection. A Subject's F1 is
`2 * |predicted ∩ annotated| / (|predicted| + |annotated|)`; background is excluded.
This does not establish that every annotated identity has aligned. This eligibility filter uses annotations only for evaluation;
all public queries still receive predictions. Selection logs include eligible
and total query counts. For gold sets {0,1}, {2} and predictions {0}, {1,2}, both
Subject F1s are 2/3, giving mean F1=2/3.

The shared `common/crossfit.py:crossfit_folds` joins each query's Subject identities
and reference/all-positive albums into connected components. Components are sorted
by decreasing query count, with a canonical tie key, then greedily assigned to the
least-loaded of five folds. Assignment is seed-independent. Assertions require
identity, album and image disjointness; fold assignments and their digest are saved.


The immutable TRAIN/VAL membership file is never extended in place. A separate
TEST membership file records its parent SHA, selected grounder SHA, and seed.
Coarse and reranker continue to bind the original membership SHA.

## Subject condition reader

`train-role-reader` follows `build-evidence`. A frozen SigLIP2 pass over the same
anonymized condition text gives token states h. Character offsets of replaced
Subject mentions, in public Subject list order, give mention means m_k.
A shared rank-32 P/R and 13 signed logarithmic distance buckets compute
`a_k(l) = <P h_l, R m_k>/sqrt(32) + b[distance(l,k)]`, with R and b zero at
initialization. `w_1 = 2 sigmoid(a_1-a_2)`, `w_2 = 2 sigmoid(a_2-a_1)`.
The frozen eager text tower re-encodes the whole sentence with log w_k added to
keys in every attention layer. Prefix, EOS and pad weights stay one. Per-layer
checkpointing preserves gradients to P/R/b while tower weights remain frozen.
Last-position final LN, pretrained head and the main FP16/L2 cache policy give r_k.

The condition views are `v_1 = s + (r_1-r_2)/2` and
`v_2 = s - (r_1-r_2)/2`, without renormalization or extra parameters.
A single Subject or missing mention keeps cached s exactly. Subject permutation
swaps the views. The sentence's natural-language context is retained; there is no
model clause parser or identity lookup at inference.

Strict verified TRAIN pairs teach the reader: one identity per Subject, exactly
one matching target detection per identity. Targets are L2(body + valid head),
or body when head is missing. The loss is
`softplus(-logit_scale * <r_1-r_2, f_1-f_2>)`. Adam uses batch 32, lr 1e-3 and
weight decay 1e-4. The five shared cross-fit folds each complete 30 epochs.
One E minimizes pair-weighted held-out TRAIN role loss, earliest on ties. The
same epoch-E weights supply OOF TRAIN views. One full-TRAIN reader fits E epochs
and serves public VAL/TEST text; neither VAL nor TEST identities enter this fit.
The registered TRAIN data retain 778 strict pairs (359 DUAL, 419 RELATIONAL);
81 excluded reader pairs remain in reranker training and all evaluation.

The reader has 49,165 fitted parameters and is frozen before the 46,741-parameter
main reranker. The two model stages have separate optimizers. Normalization uses
OOF TRAIN views. Global/image features retain s. The same interface serves all
registered reranker component ablations.

## Direct reranking with APSI

`src/rcr/whoweave/rerank/` reads frozen coarse Top-K lists, identity
projections, learned reference members, shared sentences, crop vectors
and a rank-R scene-token cache. Every candidate person is retained. For each
reference member and candidate person, `phi` reads standardized identity
similarity and body/head condition evidence from that same person. Condition
evidence adds a rank-r bilinear reader to the frozen cosine.

Each member reads its Subject's frozen v_k through the same view table used by
APSI. The cached shared sentence s uses the anonymized `a photo where` body,
63 content tokens, EOS and zero padding to 64; it is independent of the
caption pooling cache. Reader training and changed-text evaluation use the
same public normalization, tokenization and character-offset mention spans.
For each body or head crop u at detection j the reader computes

```text
c_j^u = dot(v, f_j^u) + dot(A^T v, B_u^T f_j^u)
```

The body projection also corrects scene values. Missing head crops use the
body crop. Missing scene coordinates use crop evidence alone.

The APSI scene-token cache reproduces the locked model's JPEG-95 letterboxed
transport: images are letterboxed to 256 pixels and round-tripped through
JPEG before patch extraction. `evidence.scene_tokens.jpeg_quality` defaults to
95; `null` selects lossless letterboxing.

Adaptive Person-Scene Interaction (APSI) mixes body crop evidence with
person-anchored scene evidence:

```text
context = sum_t softmax_t(T gamma(v) z_t · P^T v + beta(t | box_j, v)) c(v, u_t)
share = sigmoid(b0 + w0 · v - kappa (logsumexp_t - log P))
body = share * crop_body + (1 - share) * context
```

Here `v` is the member Subject's frozen condition vector, `u_t` a scene token and `z_t = P^T u_t`
its cached projection. The position logits anchor token selection to the
candidate person's box. `log P` in the gate denotes the log token count.
Head evidence remains a crop read. For each reference member, person pooling
is `[sum_j e_j / (n + 1); max_j e_j]`, with both channels zero for an empty
candidate. Averaging over valid reference members yields `z_person`. The
main scorer directly combines its 16 channels with two normalized image inputs.

```text
d = [z_caption, log1p(n)]
S_final = rho([z_person; normalize_TRAIN(d)])
```

The pair encoder is a shared 3 → 16 → 8 GELU MLP on TRAIN-standardized
`[a_ij, mixed_body_j, head_j]`. The direct scorer is 18 → 32 → 32 → 1.
There is no additive retrieval term. The first linear layer receives 18 inputs. Its initialization preserves the
fixed random draw stride and subsequent crop reader. A fresh zero output
leaves the stable initial ordering intact. Training uses TRAIN lists and a
Full Positive listwise loss. Pair normalization moments use frozen crop cosines, excluding
the APSI mixture, over every valid pair in the full TRAIN bank. Centered streaming
moments accumulate in FP64; pair std is population std, image std is sample std.
Both are cast to FP32 and floored at 1e-6. No prefix or sampling is used. The empty
pair pool uses explicit neutral (0,1); empty image data raises. Singleton and
constant channels use the floor. Query-ID hash and pair/image counts are saved.

Training runs **20 epochs**, validating at **5, 10, 15, 20**, batch size 96,
including partial final batches: 51 updates/epoch for 4,893 TRAIN queries.
Select the unrounded `(Full-mAP + Macro Full-mAP)/2`, ties choosing the earliest
checkpoint. Validation loads frozen TRAIN/VAL evidence once, never runs binding
diagnostics, and restores every training RNG and module mode. No early stopping.
The final study measures reassignment and the M swap of all members'
Subject slots on selected checkpoints. The [controls](whoweave_controls.md)
specify the verified-pair and joint relabeling populations. Complete-gallery AP retains the coarse tail; K=500 limits
reranking only. TRAIN bank galleries are partitioned, so official TRAIN
complete-gallery evaluation refuses.

Each seed is evaluated against its own grounding, coarse, scene basis and Subject reader.
There is no prediction, gradient, or metric averaging between upstream models.
Report individual pipeline seeds and Mean ± sample Std (ddof=1, n=3).

All neural optimizers have constant learning rates: Subject reader Adam, grounding AdamW, coarse
AdamW, and reranker Adam. There is no LR scheduler or warmup.
The scene basis uses a TRAIN-only seeded sample and FP64 eigendecomposition.

Stage-2 model, training and evaluation settings live in `rerank.model`,
`rerank.train` and `rerank.evaluate`; frozen input paths live in `evidence`.
The top-level `ablation` selects a scorer and frozen view policy under
`src/rcr/whoweave/ablation/`; `null` selects the main model. See the
[ablation list](../src/rcr/whoweave/ablation/README.md). The
[study registration](../configs/sigir_matrix.json) defines the comparison
set. A1 shares the sentence across slots, A3 replays unanchored normalized
reader outputs, A4 replaces TRAIN cross-fitted views with full-reader views,
and B3 combines A1 with independent pooling. Each uses its own TRAIN moments.
The fitted reader, coarse model and scene basis stay fixed within each seed.

## Fitted phases and provenance

The scientific YAML is schema `whoweave-config-5`. Its complete leaf inventory,
is in
[whoweave_config_inventory.md](whoweave_config_inventory.md). Seeds, shared text
length, scene basis rank and shortlist width have one declaration. Internal
resolved views and seed paths are generated by `common.config` and `seed_config`.
No learned weights, basis, moments or pretrained temperature
are configuration inputs.

After the full grounding and selected coarse fits, `fit-evidence`
publishes `fitted/{grounding,identity,pretrained,scene-basis}.pt`
under this seed's root. Grounding's own model checkpoint and immutable OOF/VAL
membership remain the authoritative grounding outputs. Identity exports contain the selected coarse snapshot's body/head projections only.
These exports do not refit or change the existing coarse snapshot-selection
procedure. Each has its own format, SHA sidecar, seed, source digest, full
scientific digest and input-file SHAs. The compatibility digest excludes
reranker settings for upstream artifacts; the full scientific digest is still
recorded. Normalization additionally binds its ablation and consumed TRAIN
fingerprint. Artifact readers recursively check upstream SHAs and provenance.

`fit-evidence` constructs a TRAIN bank, encodes TRAIN sentences,
and fits the TRAIN scene basis. `build-evidence` only encodes/projects requested
splits through fitted artifacts. It refuses an empty or incompatible fitted
chain; a VAL-only build requires fitted TRAIN artifacts.
Scene fitting samples exactly the existing FP16 native patch/crop/sentence inputs,
with the existing seeded sampling and FP64 Gram/eigensolver operations. Native
TRAIN patches are extracted for fitting and again during inference cache
construction; temporary memmaps are serial, not concurrent.

`train-role-reader` fits five TRAIN folds, selects E by pair-weighted held-out
role loss, refits full TRAIN and publishes `fitted/role-reader.pt`. Its compiled
TRAIN/VAL public views, epoch weights, TRAIN fold digest and input closure are
locked with the seed. TEST public views are encoded after lock verification.

`train-reranker` fits `rerank/<variant>/normalization.pt` on TRAIN before its
neural optimization. Its moments and post-probe RNG state are frozen and reused
on resume. Inference reads that artifact and verifies the checkpoint's recorded
normalization SHA. VAL/TEST have no path to fit basis or
moments. Trained ablations retain their existing TRAIN neural fit and, where
needed by the replacement, TRAIN normalization; all upstream phases stay frozen.


### Joint basis and initialization

Use a separate rank-128 U per seed. Sum three uncentered Grams, each divided
by its trace, in patch, sentence, body order. For bitwise replay the text Gram
uses three consecutive logical contributions per available TRAIN query, in
the original bank order. These are ephemeral rows of the same sentence.
The evidence thread count fixes CPU reduction order. Bind the consumed
TRAIN mapping and vector contents by digest so extending VAL leaves U valid.

Training is staged. The order of construction is phi, APSI, rho, reader.
`appearance_rank` sets the width of a reserved random draw before rho. Main
has no appearance affinity. The first layer samples initial weights with a fixed
draw stride and scale, retaining caption and count positions. Only
18 input weights per hidden unit are learned. Both training and inference use
the same strided two-slot attention calculation.

### Scope of the representation

Identity and condition must be read on the same detection before soft pooling.
No target assignment or hard conjunction enforces distinct people. Swapping
two memberships associates identity evidence with the other Subject's condition view. The evaluator and task labels
are unchanged. Reassignment sensitivity alone cannot verify role correctness.

Grounder count targets count aligned detections in bins 1..5,6+, not all GT IDs.
GROUP with three IDs and one aligned detection has target 1, selection eligibility
true, full alignment false, ID coverage 1/3. Reports distinguish detector alignment
coverage from set-prediction F1/exact and identity recall over all queries, and
include cross-Subject assignment, case and GT group size. If detections are fewer
than Subjects, decoding assigns each detection to its best Subject and may leave
roles empty; it never adds strangers to reach a GT count.

TRAIN still uses three linked album partitions. Each Full positive must remain
inside its query partition (builder assertion). Banks record partition query/image
counts, positive density and skipped lists; VAL/TEST use complete split galleries.
Joint basis uses TRAIN candidate patches, crop rows, and all available TRAIN text
sentences; exact query IDs, image IDs, source counts and Gram traces are saved. The
`max_crop_images` prefix and other basis sampling caps remain inherited policies
and reported fitting policies. See the
[protocol](benchmark_protocol.md) and
[component inventory](whoweave_component_inventory.md).


## Paired mechanism controls

See [controls](whoweave_controls.md) for the current registry, instrumentation
and their scopes. Paired comparisons require the same selected upstream chain.

## Statistical reporting and conditional component probes

The [benchmark protocol](benchmark_protocol.md) defines full-gallery metrics,
paired three-seed album bootstrap and invalid Macro draws. It uses one shared
`evaluation/statistics.py:album_bootstrap`; it does not average CI endpoints.
`tools/probes.py --kind main-components` additionally measures fixed-checkpoint
body/head identity-channel, projected-scene and normalization sensitivity.
These probes hold candidates and fitted parameters fixed.
These diagnostics cannot justify component removal without matched VAL ablations.
The [inventory](whoweave_component_inventory.md) records these limits and owner flags.
Cost, missing head/scene/sentence coverage and contrary results must accompany quality
claims. CPU tests establish implementation contracts, not effectiveness on RCR.
