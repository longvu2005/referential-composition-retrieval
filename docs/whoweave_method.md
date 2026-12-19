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
→ separately fitted Subject and position readers → Eq. (8) APSI + pair branch
→ TRAIN-calibrated role term on selected scorer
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
under `whoweave-shared-anonymized-v2`. It converts `’` to `'`, collapses whitespace,
case-folds, removes a leading `then retrieve target images where` command and
strips trailing spaces and `. ; ! ?`. A command inside the sentence stays in place.
The public list supplies one or two distinct IDs for validation. Unknown mentions
raise an error. Both branches call the Subject mentioned first `a person` and the
other one `another person`, whatever their IDs. Each mention's character span keeps
its public Subject slot, so exchanging the two labels leaves the text unchanged and
exchanges `v_1` and `v_2`. The phrase
`the members of Subject N` takes precedence and becomes `a group of people`.
Repeated mentions follow the same rule. Surrounding words and verbs stay unchanged.
The code never infers cardinality from a case, labels, identities or detections.

| Input or branch | Text |
|---|---|
| Public change | Then retrieve target images where Subject 2 is standing while Subject 1 is looking at Subject 2. |
| Caption | a photo of a person is standing while another person is looking at a person |
| Shared condition | a photo where a person is standing while another person is looking at a person |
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

Verified TRAIN pairs teach the reader when each Subject has at least one member
with exactly one aligned target detection. A member feature is L2(body + valid head),
or body when head is missing. `f_k` is the normalized mean over Subject k's aligned
members; one member keeps its own feature exactly. `role_reader.targets: single`
is the default and keeps one person per Subject. The loss is
`softplus(-logit_scale * <r_1-r_2, f_1-f_2>)`. Adam uses batch 32, lr 1e-3 and
weight decay 1e-4. The five shared cross-fit folds each complete 30 epochs.
One E minimizes pair-weighted held-out TRAIN role loss, earliest on ties. The
same epoch-E weights supply OOF TRAIN views. Public VAL/TEST views are the arithmetic
mean of the five selected fold readers. Changed-text encoding uses the query's held-out
fold on TRAIN and the fold mean elsewhere. No full-TRAIN role reader is fitted in main (F1). This keeps inference on the same
selected fold models that generated the held-out TRAIN views, avoiding the
unmatched full-refit view distribution. The non-TRAIN mean is over final views,
without renormalizing; changed TRAIN text retains its own held-out fold.
The registered TRAIN data retain 778 strict pairs (359 DUAL, 419 RELATIONAL);
81 excluded reader pairs remain in reranker training and all evaluation.

Each role reader has 49,165 fitted parameters and is frozen before reranking.
The fitted stages have separate optimizers. Normalization uses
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
text-selected scene evidence:

```text
context = sum_t softmax_t(T gamma(v) z_t · P^T v) c(v, u_t)
share = sigmoid(b0 + w0 · v - kappa (logsumexp_t - log P))
body = share * crop_body + (1 - share) * context
```

Here `v` is the member Subject's frozen condition vector, `u_t` a scene token and `z_t = P^T u_t`
its cached projection. Text alone selects scene tokens for each Subject. `log P` in the gate denotes the log token count.
Head evidence remains a crop read. For each reference member, person pooling
is `[sum_j e_j / (n + 1); max_j e_j]`, with both channels zero for an empty
candidate. Averaging over valid reference members yields `z_person`. The
main scorer directly combines its 16 channels with two normalized image inputs.

```text
d = [z_caption, log1p(n)]
S_8 = rho([z_person; normalize_TRAIN(d)])                 (8)
```

The Eq. (8) person encoder is a shared 3 → 16 → 8 GELU MLP on TRAIN-standardized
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
The coarse model and scene basis stay fixed within each seed. The explicit
refit and position controls fit only their registered local replacement.

## Fitted phases and provenance

The scientific YAML is schema `whoweave-config-5`. The
[configuration guide](whoweave_config_inventory.md) lists its sections. Seeds, shared text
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
role loss and publishes `fitted/role-reader.pt` with all five selected states. Its compiled
TRAIN/VAL public views, epoch weights, TRAIN fold digest and input closure are
locked with the seed. TEST public views are encoded after lock verification.

`train-position-reader` follows the role reader. Five shared TRAIN folds each finish
40 epochs of verified single-person role-margin training (AdamW, lr 3e-3, decay
1e-4, batch 64, dropout 0.1). Pair-weighted held-out loss selects one epoch.
`fitted/position-reader.pt` holds OOF TRAIN vectors and a full-TRAIN fit for public
VAL/TEST and changed-text position reads. The pair branch reads the two distinct
people's relative geometry through these frozen vectors; its output is added to
the unchanged Eq. (8) score. APSI selects context by text alone.

`train-role-term` follows reranker training. Greedy identity matching assigns each
reference member and candidate person at most once. Frozen body/head condition
cosines are centered within the candidate image and scaled by the sample standard
deviation over all valid TRAIN rows. The antisymmetric own-minus-other role read
is zero for one-Subject queries. With the selected reranker frozen, FP64 LBFGS
fits one scalar coefficient to verified TRAIN membership-swap margins (the reference
eligibility rule requires both predicted Subjects and a shortlisted target).
`rerank/<variant>/role-term.pt` binds beta, sigma and its fitted input closure.
Evaluation adds `beta * mean_c R_c`, after separate body/head TRAIN scaling. The pipeline lock is written after this phase.

`train-reranker` fits `rerank/<variant>/normalization.pt` on TRAIN before its
neural optimization. Its moments and post-probe RNG state are frozen and reused
on resume. Inference reads that artifact and verifies the checkpoint's recorded
normalization SHA. VAL/TEST have no path to fit basis or
moments. Trained ablations retain their existing TRAIN neural fit and, where
needed by the replacement, TRAIN normalization. Role-refit and position-reader
controls publish separate local fitted artifacts; shared main files stay frozen.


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
Eq. (8) has no hard conjunction. The added pair branch excludes assigning the
same person to both Subjects; the frozen role term uses greedy one-to-one matching. Swapping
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
[protocol](benchmark_protocol.md).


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
Cost, missing head/scene/sentence coverage and contrary results must accompany quality
claims. CPU tests establish implementation contracts, not effectiveness on RCR.


## Added position and role components

Eq. (8) above is unchanged. A separately fitted position reader produces two
five-dimensional preferences g_k from frozen, normalized token embeddings h_l:

```text
alpha_klh = softmax_l(W_h h_l + b_h[distance(l,k)])
g_k = G concat_{h=1,2} sum_l alpha_klh h_l
Delta(p -> o) = [dx, dy, |dx|, |dy|, log(area_o/area_p)]
(dx,dy) = clip((center_o-center_p)/size_p, -5, 5)
r(p1,p2) = g_1 . Delta(p1 -> p2) + g_2 . Delta(p2 -> p1)
L_position = mean softplus(-(r(correct) - r(exchanged)))
```

The log area ratio is clipped to [-4,4]. Two attention heads and 13 signed
distance buckets read content tokens; G starts at zero. Five identity/album/image
disjoint TRAIN folds complete 40 epochs. Pair-weighted held-out TRAIN loss selects
E, with earliest ties. TRAIN vectors come from their held-out fold; a full-TRAIN
position refit for E epochs supplies non-TRAIN and changed-text vectors. These
parameters freeze before reranker fitting. The position reader stays separate from
the role reader: role views are trained to match crops, which carry no left/right
information. Reusing those views or mention attention gave held-out TRAIN position
loss near ln 2, versus 0.51–0.55 for this reader. S5's `2 sigmoid(±delta)`
key-weight form, selected on held-out TRAIN loss before VAL, also lost VAL role
all −10.4 [−16.0; −5.0] and RELATIONAL −27.5 [−38.6; −11.5] versus then-current
main (three seeds, album bootstrap; full results in the controls guide), confirming
the TRAIN rejection. Only strict verified TRAIN targets
with one aligned detection per Subject supervise this phase.

The pair branch keeps the four strongest identity matches per Subject. Distinct
pairs compete with single-person and nobody states in a temperature softmax.
A 3 -> 16 -> 8 GELU MLP reads the two standardized identity similarities in mention
order and r; its weighted pair evidence contributes through a zero-initialized
8-vector u. Thus `S_main = S_8 + u . e_pair`. Empty/ineligible pairs contribute
zero. Temperature and the absent-person similarity are trained with the reranker.
No sentence keyword or query-type routing is used.

APSI selects scene tokens from text alone. The convex crop/scene gate is unchanged.
The appendix `with-position-bias` control restores the previous adjustment:
`b_APSI(t,j,v) = b[bucket(t,j)] + (v W) . U[bucket(t,j)]`, using 33 person-relative
buckets (inside, then four rings by eight sectors), with initial ring decay 1.

Reranker fitting uses verified TRAIN membership exchanges, retaining all members
and changing only their Subject slots:

```text
L = L_list + 0.1 mean softplus(-[S(q,I+) - S(q_swap,I+)])
```

Only reviewed TRAIN targets in the shortlist with both predicted Subjects enter
this penalty; all TRAIN queries still enter the listwise loss. The margin is zero.
Selection uses S_main on VAL at 5/10/15/20 after completing all 20 epochs. Main's
role term is then calibrated, without revisiting checkpoint selection.

For the frozen role term, let `a_ij` be frozen identity cosine and
`d_jt = [cos(body_j,v_t), cos(head_j,v_t)]`. Center each channel over the valid
people in the same candidate image: `d_tilde_jt = (d_jt - mean_j' d_j't)/sigma`.
Sigma is the sample deviation over all valid TRAIN within-image contrast rows,
computed in bank order with FP64 centered moments and a 1e-6 floor. Greedy
max-a matching assigns at most one person to each reference member and at most
one member to each person; unmatched members contribute zero. With N members,

```text
R(q,I)   = (1/N) sum_i d_tilde_{j*(i),t(i)}
R_c(q,I) = (R(q,I) - R(q_swap,I))/2, for two Subjects; 0 otherwise
S(q,I)   = S_main(q,I) + beta * mean_c R_c(q,I)
M0       = S_main(q,I+) - S_main(q_swap,I+)
dR       = mean_c [R_c(q,I+) - R_c(q_swap,I+)]
beta     = argmin_{b in R} mean_TRAIN softplus(-(M0 + b * dR))
```

The assignment depends only on identity, so the same assignment is used for own
and exchanged reads. This yields antisymmetry and exactly zero for one-Subject
queries. Missing heads use the existing body fallback. FP64 LBFGS starts beta
at zero and fits one unrestricted scalar coefficient with the selected reranker
frozen. Eligibility is the same strict predicted-members/shortlisted-target rule;
the artifact records exclusions. There is no VAL or TEST fitting.

The phase order is grounding -> coarse -> frozen basis/evidence -> role reader
-> position reader -> TRAIN moments -> reranker -> role term -> pipeline lock.
Grounding/coarse/reranker optimize on TRAIN and select on VAL. Basis, both readers,
moments and beta fit from TRAIN only; reader epochs are selected on held-out TRAIN.
Public VAL text may be encoded through fitted states, without label supervision.
TEST construction and scoring remain behind the existing verified driver gate.

## Development disclosures

F1 was found while diagnosing VAL behaviour. On DUAL-position queries it costs
AP on VAL across three seeds: -0.8 [-1.4; -0.2]; it is retained as a correctness
fix. The learned position reader behaved close to a left/right keyword rule in
a past diagnostic; that rule is not used or registered as an arm. Interaction
queries remain a diagnosed limitation: their role accuracy was unchanged by the
role term. VAL was reused for development (51 scorings, 9 pre-registered
comparisons). The head channel of the H15 sign conflict did not replicate in
seed 21; the body channel replicated in 15/15 folds. The later simplification
audit accepted scalar beta on the channel mean and removed APSI position bias:
its TRAIN OOF AP GROUP effect was +0.0 [−0.3; +0.3] over three seeds.
The audit reused VAL; see the controls guide for acceptance thresholds and rejected variants. These observations do not establish
performance of the integrated architecture on an untouched evaluation.
