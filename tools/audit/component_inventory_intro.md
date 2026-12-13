# WhoWeave component inventory

Generated from `tools/audit/component_inventory.py`. The census covers every
module, declaration (including methods/nested functions), schema leaf, derived
key and literal artifact reference in `src/rcr/{whoweave,common,evaluation}`.
The matrix below maps main mathematical components to their single defining path,
configuration, executable test and registered ablation or evaluation probe.
Protocol/IO/runtime support inherits the formula of its consumer; it introduces
no scoring term. A symbol occurrence in a test is only a pointer, not proof of
scientific contribution. Line numbers are regenerated from the current source.

The assignment-specific retrieval settings and BHC branch have been removed.
Only the stable initial order and direct rho enter main.
Historical regression math is tests-only in `tests/historical_rerank.py`;
golden bytes remain unchanged. Gitignored local execution tools are excluded
from the anonymous bundle and have no tracked main importer. The discarded APSI
initialization draw is an intentional RNG compatibility contract, not a scoring
component, and is covered by shared-initialization/parity tests.

## Main formula → code → config → test → control

Paths below are relative to `src/rcr/` or `tests/`. Full formulas and fallbacks
are in `docs/whoweave_method.md`; statistical definitions are in
`docs/benchmark_protocol.md`.

| Main component / formula | Single defining code path | Config key / fixed contract | Test | Ablation / probe and scope |
| --- | --- | --- | --- | --- |
| Frozen body/head/global x = normalize(f(pixels)); public native text | `whoweave/features/{build,encoders,crops,image_features}.py` | `detector.*`, `image_encoder.*`, `cache.*`, `architecture.token_length` | `test_coarse.py::test_cache_build_train_retrieve_evaluate`; `test_whoweave_pass3.py::test_default_cache_build_never_opens_test_pixels_or_private_values` | `tools/data/audit.py --detection-cache`: detector alignment/coverage; missing head/scene gate diagnostics; no backbone superiority claim |
| Grounding native + learned text/person logits | `whoweave/grounding/model.py:ReferenceSetGrounder.logits` | `grounding.matching_rank`, `grounding.matching_logit_scale` | `test_whoweave_pass4.py::test_grounding_arms_isolate_contribution_loss_and_backward` | `without-learned-matching`; grounding fit/VAL |
| Direct text geometry and person/person context | same grounder `.logits` | `grounding.geometry_dropout` and fixed geometry dimensions | same arm isolation test; `test_whoweave_consistency.py` padding/empty tests | `without-text-geometry`, `without-person-context`; G3 rebuilds retrieval chain |
| Membership CE + count NLL + set contrast; MAP M with exclusivity | `whoweave/grounding/model.py:membership_loss,decode_member_sets` | `grounding.*`, fixed count bins 1…5,6+ | `test_whoweave_pass2.py::test_count_target_is_aligned_detection_count`; `test_whoweave_pass4.py::test_no_count_decoder_exact_exclusivity_nonempty_and_no_cap` | `without-count-prior`, `without-within-set-contrast`; oracle membership VAL existing-detection probe |
| Full + OOF M; aligned-subject F1 and full-ID coverage | `whoweave/grounding/train.py:train_grounding,_report` | `grounding.num_folds`, `epochs`, `validation_epochs`, `selection` | `test_whoweave_protocol.py::test_album_query_family_fold_isolation`; `test_whoweave_pass2.py::test_group_alignment_is_not_full_identity_coverage` | `tools/probes.py --kind oracle-membership`; detector-vs-model coverage diagnostic |
| Learned identity body/head cosine and fallback | `whoweave/coarse/identity.py:crop_representation,identity_similarity` | `coarse.train.identity.*`, fixed 256-D projection | `test_coarse.py::test_cache_build_train_retrieve_evaluate`; `test_whoweave_pass4.py::test_every_reranker_arm_initialization_rng_batches_gradients_and_repeat` | `identity-body-zero`, `identity-head-zero` in `main-components`: reader sensitivity only |
| Gallery population z; S_init = .25 z_id + .75 z_caption; stable Top-500 | `whoweave/coarse/scores.py:gallery_population_zscore`; `whoweave/coarse/ranking.py:initial_retrieval_order` | `coarse.scoring.initial_weights`, `shortlist_size` | `test_whoweave_pass2.py::test_coarse_selection_uses_unrounded_recall_and_earliest`; coarse integration | S_init result reference and fixed shortlist |
| d = [z_caption, log1p(n)], stable S_init tail | `whoweave/evidence/candidate_bank.py:pack_candidate_bank` | `whoweave/__init__.py:bank_schema` | `test_whoweave.py::test_direct_score_from_gallery_to_loss_and_val` | No reference–candidate assignment. GT and grounder solvers retained |
| Public normalization, plural semantics, EOS, unmasked final position, FP16 sentence | `whoweave/public_text.py`, `whoweave/evidence/condition_sentences.py` | `architecture.token_length` | `test_whoweave_pass2.py::test_direct_sentence_export_without_fit` | Membership swap tests singleton invariance |
| Joint uncentred trace-normalized Gram; U = leading eigenvectors; projected scene coordinates | `whoweave/evidence/scene_tokens.py:fit_scene_basis,scene_token_vectors`; `whoweave/rerank/evidence.py:SceneTokenCache` | `evidence.scene_tokens.*`, `architecture.scene_basis_rank` | `test_whoweave_pass2.py::test_joint_basis_really_uses_patch_crop_and_text` | `scene-coordinates-zero` fixed-basis use probe; each-source superiority remains untested |
| TRAIN Std of frozen pair channels and two image features | `whoweave/rerank/train.py:StreamingMoments,fit_normalization_moments` | `rerank.train.normalization_batch_size`; fixed population pair/sample image std, floor 1e-6 | `test_whoweave_pass2.py::test_full_train_probe_order_chunk_direct_and_no_rng_sampling` | `neutral-train-moments` fixed-checkpoint sensitivity, no refit or re-selection |
| APSI position/text selection in projected coordinates | `whoweave/rerank/model.py:AdaptivePersonSceneInteraction.selection,context` | `rerank.model.apsi.*` | `test_whoweave_pass4.py::test_position_free_selection_and_crop_only_never_reads_patches` | `without-position-logits`, `with-appearance-affinity`, `next-candidate-scene`; paired reranker fits |
| Body crop/scene adaptive share; head stays crop | same APSI `.mix` | `rerank.model.apsi.initial_crop_share` | `test_whoweave_pass4.py::test_global_fixed_gate_scope_gradient_and_missing_scene` | `without-apsi`, `global-crop-share`, `fixed-crop-share`, `separate-scene-channel`; gate coverage/distribution probe |
| Bilinear identity-conditioned condition reader | `whoweave/rerank/model.py:IdentityBoundPairReader` | `rerank.model.condition_reader_rank` | `test_whoweave_pass4.py::test_every_reranker_arm_initialization_rng_batches_gradients_and_repeat` | `without-bilinear-reader`; reassignment and membership-swap fixed-checkpoint probes |
| Same-detection phi(a_ij,c_ij); sum/(n+1), max, member mean | `whoweave/rerank/model.py:PersonEvidencePooling,IdentityBoundReranker.features` | `rerank.model.person_evidence_dim`, `person_hidden_dim` | `test_whoweave_pass4.py::test_unbound_chunked_forward_backward_bruteforce`; subject pooling formula tests | `unbound-pooling`, `without-max-pooling`, `subject-balanced-pooling`, `subject-nonempty-pooling`; collision proxy |
| S_final = rho([z_person, normalize_TRAIN(d)]), listwise softplus objective | `whoweave/rerank/model.py:ResidualFusion`; `whoweave/rerank/metrics.py:listwise_loss` | `rerank.model.residual_hidden_dim`, `rerank.train.*` | `test_whoweave_protocol.py::test_reranker_validation_and_resume_are_bit_exact`; empty-branch backward tests | `without-image-features`; all paired arms reuse loss/budget |
| Full-gallery AP and ID-filtered head+tail; Macro; seed SD; album CI | `evaluation/{evaluate,metrics,statistics}.py`; `whoweave/rerank/metrics.py`; `whoweave/rerank/results.py` | `rerank.evaluate.*`; fixed bootstrap 8000/94, ddof=1 | `test_evaluation_statistics.py`; `test_whoweave_results.py` | same-ranking relevance perturbation; independent expanded-cluster bootstrap reference |
| Strict input/seed/hash guards, immutable artifacts, TEST verify→public inference→label join | `common/{protocol,official,json_views}.py`; `whoweave/rerank/evidence.py:scoring_run,public_evidence,evaluator_run` | `pipeline.*`, runtime paths/lock, explicit TEST gates | `test_whoweave_pass3.py`; three-seed CPU flow | wrong-artifact/label-perturbation/forbidden-fit probes on synthetic fixture; no extra score term |

## Owner flags: do not infer effectiveness or remove main components

All registered code paths have synthetic tests, but fresh real paired VAL is
pending. Main TRAIN/VAL is authorized for a separate GPU session; this pass does
not run it. Missing scientific evidence is not a dead-code classification.

- Identity projection training, and caption shortlist mixture
  lack end-to-end isolated VAL evidence. The registered fixed-input probes cover
  use/sensitivity only; they do not justify removing a component.
- Joint basis per-source quality, inherited crop-prefix/sampling caps and rank
  choice still need owner-scoped VAL experiments before a superiority claim.
- Full-TRAIN normalization is a bug fix; neutral-moment sensitivity is not a
  retrained normalization ablation. Initial weights and detector 0.6
  rationale remain inherited/unknown, not proven tuned optima.
- A replay cannot establish equivalence on a newly selected upstream.
  CUDA determinism/cost, strong external baseline selection/assets, real detection
  coverage and rights/licence/reviewer asset delivery remain owner/reviewer tasks.
- Prior TEST exposures on 2026-12-05 and 2026-12-12 remain disclosed. Locking does
  not restore independence. G6 person-anchored reference scene is optional and
  absent; no person/person-vs-scene superiority claim is supported.

## Removed and test-only items

BHC calibration/hybrid context/parser/prompts/confidence/context terms and
`calibration.pt` dependency are deleted; retired config fields fail with migration.
Prefix `normalization_query_limit`, unused `RESULTS_DIR`, production `album_bucket`
and unimplemented query batch key are removed. Historical moments/reassignment
remain in the test adapter only, where they protect immutable golden tensors.
Every active reranker arm is registered (15, retaining 10 historical controls),
grounding arms G1–G5 are registered separately, and diagnostics live in evaluation
tooling. `ablation all` never means the priority subset or a TEST run.

## Declaration, configuration and artifact census

| Kind | Component / anchor | Classification | Test or call-graph evidence | Flag |
| --- | --- | --- | --- | --- |
