# WhoWeave: reference set grounding, coarse retrieval, and residual reranking

The coarse stage (stage 1) produces the full-gallery ranking and Top-K bank.
The residual reranker uses Adaptive Person-Scene Interaction (APSI).

Referential Composition Retrieval (RCR) takes a reference photo, one description per Subject and a requested
change. Each detection belongs to one Subject or to background, and a Subject
can have several reference members. Retrieval reads only the public query (Subject
slots, `final_desc`, `final_change`), images and frozen caches. Identities,
case labels, head annotations, positives and reviewed text pairs are TRAIN
supervision or evaluation metadata.

```text
BPJDet-S / SigLIP 2 → reference set grounding → M → identity correspondence + Bound Hybrid Context full-gallery ranking
→ frozen Top-K banks / condition views / scene tokens → APSI residual on Top-K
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
| Album out-of-fold (OOF) TRAIN / full-TRAIN public VAL/TEST predictions | [grounding/train.py](../src/rcr/whoweave/grounding/train.py):`train_grounding` |
| Single M reader, validation, immutable SHA and binary M [S,Jref] | [coarse/membership.py](../src/rcr/whoweave/coarse/membership.py):`ReferenceMembershipPredictions`, `load_reference_membership` |
| Subject weights, raw identity, population z-scores, S_base | [coarse/scores.py](../src/rcr/whoweave/coarse/scores.py):`subject_weights`, `gallery_identity_score`, `gallery_population_zscore`, `correspondence_base_scores` |
| Shared partial Hungarian assignment and coverage | [coarse/matching.py](../src/rcr/whoweave/coarse/matching.py):`partial_identity_matching` |
| Matched identity and calibrated confidence g | [coarse/scores.py](../src/rcr/whoweave/coarse/scores.py):`assigned_identity_score`, `confidence_features`, `identity_confidence` |
| Bound Hybrid Context public caption, role clauses, positions and relations | [coarse/conditions.py](../src/rcr/whoweave/coarse/conditions.py):`caption_prompt`, `parse_subject_conditions` |
| Bound Hybrid Context six-channel H_bound / H_swap | [coarse/hybrid_context.py](../src/rcr/whoweave/coarse/hybrid_context.py):`context_features`, `hybrid_context_scores`, `bound_swapped_context_scores` |
| Centered Bound Hybrid Context readout R and final coarse score | [coarse/scores.py](../src/rcr/whoweave/coarse/scores.py):`normalized_context_scores`, `coarse_retrieval_scores` |
| TRAIN confidence, fallback margin and sigma | [coarse/calibration.py](../src/rcr/whoweave/coarse/calibration.py):`fit_identity_confidence`, `fit_fallback_margin`, `fit_hybrid_context_scale` |
| Full-gallery ranking, stable Top-K and retained tail | [coarse/ranking.py](../src/rcr/whoweave/coarse/ranking.py):`retrieve_rankings` |
| VAL checkpoint selection and TEST binding | [coarse/selection.py](../src/rcr/whoweave/coarse/selection.py):`validate_candidate`, `ensure_selection`; [coarse/retrieve.py](../src/rcr/whoweave/coarse/retrieve.py):`check_validation_selection` |
| Frozen banks: S_base, four correspondence components, all members and labels | [evidence/candidate_bank.py](../src/rcr/whoweave/evidence/candidate_bank.py):`build_candidate_banks`, `pack_candidate_bank`, `candidate_labels` |
| Subject condition views and token ownership | [evidence/condition_views.py](../src/rcr/whoweave/evidence/condition_views.py):`token_ownership_features`, `TokenOwnershipTextEncoder.forward`, `build_condition_views` |
| Vision pooling-head scene tokens, TRAIN basis, z_t and geometry | [evidence/scene_tokens.py](../src/rcr/whoweave/evidence/scene_tokens.py):`scene_token_vectors`, `fit_scene_basis`, `detection_patch_boxes`, `build_scene_token_cache` |
| Packed person tables and 33 relative-position buckets | [rerank/evidence.py](../src/rcr/whoweave/rerank/evidence.py):`RerankerEvidence`, `SceneTokenCache` |
| Bound identity/body/head condition evidence | [rerank/model.py](../src/rcr/whoweave/rerank/model.py):`IdentityBoundPairReader.identity`, `.conditions`, `IdentityBoundReranker.features` |
| APSI token logits, scene attention and crop/scene share | [rerank/model.py](../src/rcr/whoweave/rerank/model.py):`AdaptivePersonSceneInteraction.selection`, `.context`, `.mix` |
| phi, person pooling z, rho and residual S_base + rho([z;d]) | [rerank/model.py](../src/rcr/whoweave/rerank/model.py):`IdentityBoundReranker.make_person_encoder`, `PersonEvidencePooling.forward`, `ResidualFusion.forward`, `IdentityBoundReranker.forward` |
| TRAIN normalization moments and listwise objective | [rerank/train.py](../src/rcr/whoweave/rerank/train.py):`fit_normalization_moments`, `fit_reranker`; [rerank/metrics.py](../src/rcr/whoweave/rerank/metrics.py):`listwise_loss` |
| Complete-gallery metrics, reassigned and view-swap probes | [rerank/evaluate.py](../src/rcr/whoweave/rerank/evaluate.py):`score_shortlist`, `evaluate_reranker`; [rerank/metrics.py](../src/rcr/whoweave/rerank/metrics.py):`per_query_gallery_metrics` |
| Fit-seed Mean ± sample Std and paired album-bootstrap confidence interval (CI) | [rerank/results.py](../src/rcr/whoweave/rerank/results.py):`seed_statistics`, `paired_delta`, `aggregate_results` |
| Consumed-value provenance and manifest | [rerank/provenance.py](../src/rcr/whoweave/rerank/provenance.py):`evidence_fingerprint`; [rerank/results.py](../src/rcr/whoweave/rerank/results.py):`evaluation_manifest` |
| One module replacement per ablation | [ablation/__init__.py](../src/rcr/whoweave/ablation/__init__.py):`ABLATION_REGISTRY`, `build_reranker`, `load_reranker_evidence` |

Architecture constants such as Bound Hybrid Context weights, geometry bins, projection dimensions
and the historical discarded APSI RNG draw remain part of the locked method.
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
vectors weighted by block length including EOS, and L2-normalize. Caption
and Bound Hybrid Context Subject prompts are separate texts; an empty Bound Hybrid Context clause is zero.

## Frozen reference membership

Coarse and stage 2 read one frozen `ReferenceSetGrounder` prediction, the
`grounding.predictions_path` table written by `train-grounding` (see Learned reference set grounding
below). TRAIN rows are album-fold out-of-fold predictions; VAL/TEST rows come
from the model fitted on all of TRAIN. The decoded member sets become a binary
Subject × reference-detection membership matrix; nothing is refitted or
re-decoded. GROUP Subjects can have several reference members. A query is eligible for
the confidence model when it has two Subjects that each own exactly one
detection; its membership posterior is the product of the two members'
probabilities. Reference membership loading never reads the requested change. The checkpoint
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
without detections. The caption prompt lowercases `final_change`, removes the
`then retrieve target images where` prefix, replaces Subject mentions with a
person, another person or a group of people, and prepends `a photo of `.
Identity and caption cosine are population z-scored over the query's eligible
gallery (floor 1e-6). The initial retrieval score is `0.25·z_identity + 0.75·z_caption`;
the reference image is excluded and gallery order resolves ties.

## Identity assignment and correspondence base score

Inside the Top-500, one partial Hungarian assignment per candidate matches the
owned reference detections to target detections with private NULLs, a strict
`> threshold` acceptance (seed-specific), membership-weighted utility and each
target used at most once. The same assignment and cosine table give:

- coverage: the matched membership fraction per Subject, averaged over Subjects;
- matched identity: `Σ_i w[i]·C[i, a(i)]` with NULL contributing 0, z-scored
  over the Top-500 (floor 1e-6);
- the correspondence base score `S_base = [z_identity, z_caption, coverage, z_matched] · correspondence_weights`.

## Identity confidence

A candidate has complete support when every Subject has exactly one matched
detection among its owned detections. Otherwise `g = 0`. When each Subject owns
exactly one reference detection, six features (min and mean matched cosine,
min margin to the best valid alternative target, mean margin to the swapped
targets, membership posterior, both target heads valid) are standardized and
passed through the TRAIN logistic model. Otherwise complete candidates use
`clamp((min_similarity − threshold) / margin, 0, 1)`. Confidence applies only to
eligible queries.

## Bound Hybrid Context

The frozen coarse candidate bank for stage 2 is produced by the same coarse model,
membership and decoding; stage 2 does not re-ground references.

Conditions parse Subject-ordered clauses, positional cues and relations
(left/right of, beside, holding, …) from the public `final_change`. On
supported candidates Bound Hybrid Context reads the two matched target crops in Subject order and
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
S_coarse = S_base + confidence_weight·g + context_weight·g·R
```

The Top-500 is reranked stably (ties keep coarse order) and the coarse tail is
appended, so every eligible image appears once.

## Coarse retrieval training

- **Identity representation**: the unchanged per-view supervised contrastive objective,
  AdamW lr 0.001, temperature 0.14, decay 0.02, up to 32 identities and 4
  crops/identity. The audited frozen TRAIN alignment yielded 1,405 eligible IDs in each
  view. The fit records the actual counts. Gradient accumulation is 1; both view losses are averaged in one update.
  One nominal sampling epoch is `ceil(max(N_body,N_head)/32)=44` independent
  batches. It is a sampling epoch, not guaranteed identity coverage: identities
  may recur across batches. This preserves the former per-update distribution.
  Round `450/44=10.22727` to the nearest whole epoch: **10 epochs = 440 updates**
  (2.22% fewer than 450). The dataset/cache SHA bindings refuse changed fitting inputs; observed pool counts are fitting reports, not YAML statistics.
- **Membership**: seed s's OOF TRAIN membership only; its SHA binds the checkpoint.
- **Calibration**: at epochs **3, 7, 10**, fit the unchanged TRAIN logistic
  confidence (L2 0.03 and album-held-out diagnostics), fallback margin and context
  scale; then evaluate VAL. Select lexicographically by Full-positive
  CandidateRecall@500, Full-mAP, then earliest epoch. CandidateRecall is the
  fraction of all Full positives retained, rather than the query success R@500.
  TRAIN/VAL frozen features and prompts stay in memory throughout selection.
  Model-dependent projected identity tables and assignments necessarily change
  per snapshot and are recomputed. There is no early stopping.

The threshold, initial and correspondence weights and score weights come from the shared
`coarse.scoring` in the config. Coarse settings live under `coarse` in
`configs/whoweave.yaml`.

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

Training combines the unchanged per-detection cross-entropy over background and
Subjects, count-prior cross-entropy and within-set contrast. Each pipeline seed
s in **[0, 7, 21]** initializes every fold and full-TRAIN model with s. All six
models train **15 epochs**, saving epochs **5, 10, 15**. The full-TRAIN model's
VAL membership macro-F1 selects e*, ties choosing the earliest snapshot. Each
fold predicts its held-out TRAIN queries at that same e*. VAL uses the selected
full-TRAIN model. TEST prediction happens only in the locked test workflow,
using public inputs, with no refit.

Membership macro-F1 is the arithmetic mean of Subject-set F1 values over all
Subjects in fully alignable VAL queries. A Subject's F1 is
`2 * |predicted ∩ annotated| / (|predicted| + |annotated|)`; background is excluded.
A fully alignable query has at least one annotated detection per Subject after
fixed head matching. This eligibility filter uses annotations only for evaluation;
all public queries still receive predictions. Selection logs include eligible
and total query counts. For gold sets {0,1}, {2} and predictions {0}, {1,2}, both
Subject F1s are 2/3, giving macro-F1=2/3.

A query family means a connected component of albums linked by a TRAIN query's
reference, target, or Full-positive images. Stable component representatives and
sorted round-robin assignment make the five-fold partition independent of the
pipeline seed. Explicit checks refuse shared image IDs or query-family
components across folds. Fold assignments and their SHA are saved.

The immutable TRAIN/VAL membership file is never extended in place. A separate
TEST membership file records its parent SHA, selected grounder SHA, and seed.
Coarse and reranker continue to bind the original membership SHA.

## Residual reranking with APSI

`src/rcr/whoweave/rerank/` reads frozen coarse Top-K lists, identity
projections, learned reference members, Subject condition views, crop vectors
and a rank-R scene-token cache. Every candidate person is retained. For each
reference member and candidate person, `phi` reads standardized identity
similarity and body/head condition evidence from that same person. Condition
evidence adds a rank-r bilinear reader to the frozen cosine.

Subject condition views load the nine TRAIN-fitted token ownership weights
from the matching seed's `fitted/ownership.pt`; the YAML contains no learned weights. See the [evidence guide](../src/rcr/whoweave/evidence/README.md).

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

Here `v` is the Subject condition view, `u_t` a scene token and `z_t = P^T u_t`
its cached projection. The position logits anchor token selection to the
candidate person's box. `log P` in the gate denotes the log token count.
Head evidence remains a crop read. For each reference member, person pooling
is `[sum_j e_j / (n + 1); max_j e_j]`, with both channels zero for an empty
candidate. It then averages over valid reference members to form `z`. Residual fusion
combines this summary with standardized image features `d`: the four correspondence
components `[z_identity, z_caption, coverage, z_matched]` and
`log(1 + people)`:

```text
S_rerank = S_base + rho([z; d])
```

`S_base` is the stored correspondence base score. The residual output starts at zero, so a
fresh model exactly reproduces that score. Training uses TRAIN lists and a
Full Positive listwise loss. Pair normalization moments use frozen crop cosines, excluding
the APSI mixture, over valid reference members from the first configured
1,536 TRAIN queries per coarse seed. Their mean and population standard
deviation are accumulated in FP64, cast to FP32 and floored at `1e-6`. Image
normalization moments use only this seed's TRAIN lists, with PyTorch's sample
standard deviation and the same floor.

Training runs **20 epochs**, validating at **5, 10, 15, 20**, batch size 96,
including partial final batches: 51 updates/epoch for 4,893 TRAIN queries.
Select the unrounded `(Full-mAP + Macro Full-mAP)/2`, ties choosing the earliest
checkpoint. Validation loads frozen TRAIN/VAL evidence once, never runs binding
diagnostics, and restores every training RNG and module mode. No early stopping.
Only the selected checkpoint receives condition reassignment and Subject-view
swap diagnostics. Complete-gallery AP retains the coarse tail; K=500 limits
reranking only. TRAIN bank galleries are partitioned, so official TRAIN
complete-gallery evaluation refuses.

Each seed is evaluated against its own grounding, coarse and scene basis.
There is no prediction, gradient, or metric averaging between upstream models.
Report individual pipeline seeds and Mean ± sample Std (ddof=1, n=3).

All neural optimizers have constant learning rates: grounding AdamW, coarse
AdamW, and reranker Adam. None had an LR scheduler or warmup, and none is added.
Calibration uses deterministic SciPy L-BFGS-B and TRAIN summary statistics;
scene basis uses a TRAIN-only seeded sample and FP64 eigendecomposition.

Stage-2 model, training and evaluation settings live in `rerank.model`,
`rerank.train` and `rerank.evaluate`; frozen input paths live in `evidence`.
One top-level `ablation` selects a module replacement under
`src/rcr/whoweave/ablation/`; `null` selects the main model. See the
[ablation list](../src/rcr/whoweave/ablation/README.md).

## Fitted phase boundary and provenance (config audit, 2026-12-12)

The scientific YAML is schema `whoweave-config-3`. Its complete leaf inventory,
including removed fields and unresolved provenance, is in
[whoweave_config_inventory.md](whoweave_config_inventory.md). Seeds, shared text
length, scene basis rank and shortlist width have one declaration. Internal
resolved views and seed paths are generated by `common.config` and `seed_config`.
No learned weights, calibration values, basis, moments or pretrained temperature
are configuration inputs.

After the existing full grounding and selected coarse fits, `fit-evidence`
publishes `fitted/{grounding,identity,calibration,pretrained,ownership,scene-basis}.pt`
under this seed's root. Grounding's own model checkpoint and immutable OOF/VAL
membership remain the authoritative grounding outputs. Identity and calibration
exports contain the selected coarse snapshot's projections and TRAIN-fitted
confidence center/scale/coefficients/bias, fallback margin and context scale.
These exports do not refit or change the existing coarse snapshot-selection
procedure. Each has its own format, SHA sidecar, seed, source digest, full
scientific digest and input-file SHAs. The compatibility digest excludes
reranker settings for upstream artifacts; the full scientific digest is still
recorded. Normalization additionally binds its ablation and consumed TRAIN
fingerprint. Artifact readers recursively check upstream SHAs and provenance.

`fit-evidence` constructs a TRAIN bank, fits ownership, constructs TRAIN views,
and fits the TRAIN scene basis. `build-evidence` only encodes/projects requested
splits through fitted artifacts. It refuses an empty or incompatible fitted
chain; a VAL-only build no longer silently constructs TRAIN calibration data.
Scene fitting samples exactly the existing FP16 native patch/crop/view inputs,
with the existing seeded sampling and FP64 Gram/eigensolver operations. Native
TRAIN patches are extracted for fitting and again during inference cache
construction; temporary memmaps are serial, not concurrent.

`train-reranker` fits `rerank/<variant>/normalization.pt` on TRAIN before its
neural optimization. Its moments and post-probe RNG state are frozen and reused
on resume. Inference reads that artifact and verifies the checkpoint's recorded
normalization SHA. VAL/TEST have no path to fit ownership, basis, calibration or
moments. Trained ablations retain their existing TRAIN neural fit and, where
needed by the replacement, TRAIN normalization; all upstream phases stay frozen.
This interpretation preserves the requested trained-ablation smoke/protocol.

### Recovered SGTS objective and explicit deviations

Read-only history at `ca89b63:scripts/experiments/context_general/remote/sgts.py`
recovers the nine position features and the exact visibility operator. Features
are own/other nearest preceding and following mention, absent preceding/following
mention, two `2.718 ** (-distance/8)` decays, and bias. Mentions are inclusive;
own mention visibility is 1, other mention visibility 0, EOS/padding visibility 1.
The frozen text tower receives log-visibility on attention keys at every layer.
Its output remains normalized in the native joint space. Sentence anonymization
and the one-Subject/full-sentence inference behavior are unchanged.

The recovered fit scores eight channels: three sums of bound Subject/person-view
cosines, sum of Subject/whole-image cosines, full-sentence/body-person cosine sum,
and three full-sentence/pair-view cosines. Eight nuisance coefficients and a
scalar scale are optimized alongside the nine ownership weights. Loss is the
mean negative log probability of Full positives within each query group, averaged
across groups with positives, on `z_image_cosine + H`. Optional binding loss is
`binding_weight * mean_positive softplus(-(H_bound - H_swapped))`. Adam has separate
ownership/head rates, recovered defaults 0.05/0.005. Each update samples up to 16
TRAIN query groups with a CPU generator seeded by pipeline seed s. The ownership
vector starts at zero except its bias 3.0. All fitted coefficients, nuisance head,
optimizer state, sampler state and loss history go in the ownership artifact.
Frozen visual rows stay on CPU and only selected groups move to the GPU.

The original script used `plan/trainlarge.pt`, derived from reviewed TRAIN
candidates, annotated Subject identities, a 768-pixel region plan and three
person/pair views. It optionally held out every fifth sorted TRAIN album for
its diagnostics; `fit=all` used all TRAIN groups. The committed report
`ca89b63:docs/context_general_report.vi.md` explicitly says ownership was fitted
once at seed 0. E038/E041c/E044–E045 reused those weights and did not establish a
per-seed fitting recipe. The script also initialized its eight-channel head from
an earlier fitted rule-view head (`INIT`) and scale 11.4. Neither the exact run
configuration/budget nor a complete reproducible rule-head initializer is in the
read sources. No evidence was found of VAL/TEST entering the SGTS gradient;
held-out cohort evaluation did influence historical method selection.

As required by owner specification #2, the implemented TRAIN-only reconstruction
keeps the recovered features, eight scoring channels and loss. It rebuilds
alignable two-Subject singleton-identity groups from this seed's TRAIN coarse
candidate bank, with annotated TRAIN identity alignment and Full positives.
It encodes original-image native crops, including the recovered tight/wide/upper
person boxes and the corresponding three union-box views, rather than reading
the historical resized region plan. It fits all eligible TRAIN groups separately
for each seed. The nuisance head starts at ones and scale 1; the explicit
provisional budget is 150 updates with binding disabled. These are deviations,
not claims to reproduce the old nine numbers. Owner decisions are required
before experimental lock: approve this reconstruction/budget, or supply the
original TRAIN plan generation, fit config and rule-head fitting recipe so the
historical procedure can be recovered more closely. No historical fitted value
is used as an initialization in production.

The scene temperature is read as FP32 `exp(logit_scale)` from the pinned SigLIP
safetensors; the trained `logit_bias`, EOS and model geometry are also recorded,
with SHA bindings to `config.json` and `model.safetensors`. The cosine-based APSI
formula does not add SigLIP's sigmoid-classifier bias. The former 112.9 literal
was a rounded pretrained constant (E058-I), not a tunable score coefficient.
Golden inference fixtures explicitly inject 112.9 and the historical ownership
vector only in tests of unchanged computations; fixture bytes/tolerances remain
unchanged.
