# WhoWeave component inventory

Generated from `tools/audit/component_inventory.py`. The census covers every
module, declaration (including methods/nested functions), schema leaf, derived
key and literal artifact reference in `src/rcr/{whoweave,common,evaluation}`.
The matrix below maps main mathematical components to their single defining path,
configuration, executable test and registered ablation or evaluation probe.
Protocol/IO/runtime support inherits the formula of its consumer; it introduces
no scoring term. A symbol occurrence in a test is only a pointer, not proof of
scientific contribution. The generated symbol index below reflects the frozen main snapshot. See [the study](sigir_matrix.md) for extensions.

The main score uses the stable initial order, frozen Subject views and direct rho.
Immutable regression math is confined to `tests/historical_rerank.py`.
The reserved initialization draws are part of the deterministic parameter
initialization and are covered by shared-parameter and RNG parity tests.

## Main formula → code → config → test → control

Paths below are relative to `src/rcr/` or `tests/`. Full formulas and fallbacks
are in `docs/whoweave_method.md`; statistical definitions are in
`docs/benchmark_protocol.md`.

| Main component / formula | Single defining code path | Config key / fixed contract | Test | Ablation / probe and scope |
| --- | --- | --- | --- | --- |
| Frozen body/head/global x = normalize(f(pixels)); public native text | `whoweave/features/{build,encoders,crops,image_features}.py` | `detector.*`, `image_encoder.*`, `cache.*`, `architecture.token_length` | `test_coarse.py::test_cache_build_train_retrieve_evaluate`; `test_whoweave_pass3.py::test_default_cache_build_never_opens_test_pixels_or_private_values` | `tools/data/audit.py --detection-cache`: detector alignment/coverage; missing head/scene gate diagnostics; no backbone superiority claim |
| Grounding native + learned text/person logits | `whoweave/grounding/model.py:ReferenceSetGrounder.logits` | `grounding.matching_rank`, `grounding.matching_logit_scale` | `test_whoweave_pass4.py::test_grounding_arms_isolate_contribution_loss_and_backward` | `without-learned-matching`; grounding fit/VAL |
| Direct text geometry and person/person context | same grounder `.logits` | `grounding.geometry_dropout` and fixed geometry dimensions | same arm isolation test; `test_whoweave_consistency.py` padding/empty tests | `without-text-geometry`, `without-person-context`; standalone grounding only |
| Membership CE + count NLL + set contrast; MAP M with exclusivity | `whoweave/grounding/model.py:membership_loss,decode_member_sets` | `grounding.*`, fixed count bins 1…5,6+ | `test_whoweave_pass2.py::test_count_target_is_aligned_detection_count`; `test_whoweave_pass4.py::test_no_count_decoder_exact_exclusivity_nonempty_and_no_cap` | `without-count-prior`, `without-within-set-contrast`; oracle membership VAL existing-detection probe |
| Full + OOF M; aligned-subject F1 and full-ID coverage | `whoweave/grounding/train.py:train_grounding,_report` | `grounding.num_folds`, `epochs`, `validation_epochs`, `selection` | `test_whoweave_protocol.py::test_identity_album_fold_isolation`; `test_whoweave_pass2.py::test_group_alignment_is_not_full_identity_coverage` | `tools/probes.py --kind oracle-membership`; detector-vs-model coverage diagnostic |
| Learned identity body/head cosine and fallback | `whoweave/coarse/identity.py:crop_representation,identity_similarity` | `coarse.train.identity.*`, fixed 256-D projection | `test_coarse.py::test_cache_build_train_retrieve_evaluate`; `test_whoweave_pass4.py::test_every_reranker_arm_initialization_rng_batches_gradients_and_repeat` | `identity-body-zero`, `identity-head-zero` in `main-components`: reader sensitivity only |
| Gallery population z; S_init = .25 z_id + .75 z_caption; stable Top-500 | `whoweave/coarse/scores.py:gallery_population_zscore`; `whoweave/coarse/ranking.py:initial_retrieval_order` | `coarse.scoring.initial_weights`, `shortlist_size` | `test_whoweave_pass2.py::test_coarse_selection_uses_unrounded_recall_and_earliest`; coarse integration | S_init result reference and fixed shortlist |
| d = [z_caption, log1p(n)], stable S_init tail | `whoweave/evidence/candidate_bank.py:pack_candidate_bank` | `whoweave/__init__.py:bank_schema` | `test_whoweave.py::test_direct_score_from_gallery_to_loss_and_val` | No reference–candidate assignment. GT and grounder solvers retained |
| Shared Subject anonymization, EOS, unmasked final position, FP16 sentence | `whoweave/features/public_text.py`, `whoweave/evidence/condition_sentences.py` | `architecture.token_length` | `test_whoweave_pass2.py::test_direct_sentence_export_without_fit` | Public text and mention-offset parity |
| Role attention, v_k = s ± (r_1 − r_2)/2; OOF TRAIN, full-TRAIN VAL/TEST | `whoweave/reader/{model,fit,stage,views}.py` | `role_reader.*`; shared `common/crossfit.py` folds | `test_whoweave_reader.py`; three-seed flow | Frozen snapshots shared across arms. See A1/A3/A4/B3 in [controls](whoweave_controls.md) |
| Joint uncentred trace-normalized Gram; U = leading eigenvectors; projected scene coordinates | `whoweave/evidence/scene_tokens.py:fit_scene_basis,scene_token_vectors`; `whoweave/rerank/evidence.py:SceneTokenCache` | `evidence.scene_tokens.*`, `architecture.scene_basis_rank` | `test_whoweave_pass2.py::test_joint_basis_really_uses_patch_crop_and_text` | `scene-coordinates-zero` fixed-basis use probe; each-source superiority remains untested |
| TRAIN Std of frozen pair channels and two image features | `whoweave/rerank/train.py:StreamingMoments,fit_normalization_moments` | `rerank.train.normalization_batch_size`; fixed population pair/sample image std, floor 1e-6 | `test_whoweave_pass2.py::test_full_train_probe_order_chunk_direct_and_no_rng_sampling` | `neutral-train-moments` fixed-checkpoint sensitivity, no refit or re-selection |
| APSI position/text selection in projected coordinates | `whoweave/rerank/model.py:AdaptivePersonSceneInteraction.selection,context` | `rerank.model.apsi.*` | `test_whoweave_pass4.py::test_position_free_selection_and_crop_only_never_reads_patches` | `without-position-logits`, `with-appearance-affinity`, `next-candidate-scene`; paired reranker fits |
| Body crop/scene adaptive share; head stays crop | same APSI `.mix` | `rerank.model.apsi.initial_crop_share` | `test_whoweave_pass4.py::test_global_fixed_gate_scope_gradient_and_missing_scene` | `without-apsi`, `global-crop-share`, `fixed-crop-share`, `separate-scene-channel`; gate coverage/distribution probe |
| Bilinear identity-conditioned condition reader | `whoweave/rerank/model.py:IdentityBoundPairReader` | `rerank.model.condition_reader_rank` | `test_whoweave_pass4.py::test_every_reranker_arm_initialization_rng_batches_gradients_and_repeat` | `without-bilinear-reader`; reassignment and membership-swap fixed-checkpoint probes |
| Same-detection phi(a_ij,c_ij); sum/(n+1), max, member mean | `whoweave/rerank/model.py:PersonEvidencePooling,IdentityBoundReranker.features` | `rerank.model.person_evidence_dim`, `person_hidden_dim` | `test_whoweave_pass4.py::test_unbound_chunked_forward_backward_bruteforce`; subject pooling formula tests | `unbound-pooling`, `without-max-pooling`, `subject-balanced-pooling`, `subject-nonempty-pooling`; collision proxy |
| S_final = rho([z_person, normalize_TRAIN(d)]), listwise softplus objective | `whoweave/rerank/model.py:DirectFusion`; `whoweave/rerank/metrics.py:listwise_loss` | `rerank.model.fusion_hidden_dim`, `rerank.train.*` | `test_whoweave_protocol.py::test_reranker_validation_and_resume_are_bit_exact`; empty-branch backward tests | `without-image-features`; all paired arms reuse loss/budget |
| Full-gallery AP and ID-filtered head+tail; Macro; seed SD; album CI | `evaluation/{evaluate,metrics,statistics}.py`; `whoweave/rerank/metrics.py`; `whoweave/rerank/results.py` | `rerank.evaluate.*`; fixed bootstrap 8000/94, ddof=1 | `test_evaluation_statistics.py`; `test_whoweave_results.py` | same-ranking relevance perturbation; independent expanded-cluster bootstrap reference |
| Strict input/seed/hash guards, immutable artifacts, TEST verify→public inference→label join | `common/{protocol,official,json_views}.py`; `whoweave/rerank/evidence.py:scoring_run,public_evidence,evaluator_run` | `pipeline.*`, runtime paths/lock, explicit TEST gates | `test_whoweave_pass3.py`; three-seed CPU flow | wrong-artifact/label-perturbation/forbidden-fit probes on synthetic fixture; no extra score term |

## Owner flags: do not infer effectiveness or remove main components

All registered code paths have synthetic tests, but fresh real paired VAL is
pending. Main TRAIN/VAL is authorized for a separate GPU session; CPU verification does
not measure it. Missing scientific evidence is not a dead-code classification.

- Identity projection training, and caption shortlist mixture
  lack end-to-end isolated VAL evidence. The registered fixed-input probes cover
  use/sensitivity only; they do not justify removing a component.
- Joint basis per-source quality, inherited crop-prefix/sampling caps and rank
  choice still need owner-scoped VAL experiments before a superiority claim.
- Full-TRAIN normalization uses TRAIN statistics; neutral-moment sensitivity is not a
  retrained normalization ablation. Initial weights and detector 0.6
  rationale remain inherited/unknown, not proven tuned optima.
- A replay cannot establish equivalence on a newly selected upstream.
  CUDA determinism/cost, strong external baseline selection/assets, real detection
  coverage and rights/licence/reviewer asset delivery remain owner/reviewer tasks.
- Prior TEST exposures on 2026-12-05 and 2026-12-12 remain disclosed. Locking does
  not restore independence. G6 person-anchored reference scene is optional and
  absent; no person/person-vs-scene superiority claim is supported.

## Registry and regression contracts

Every active reranker arm is registered, grounding arms are registered separately,
and fixed-checkpoint diagnostics live in evaluation tooling. `ablation all` uses
the complete registry and never authorizes TEST. Historical moments and
reassignment are confined to the immutable golden-fixture adapter in tests.

## Declaration, configuration and artifact census

| Kind | Component / anchor | Classification | Test or call-graph evidence | Flag |
| --- | --- | --- | --- | --- |
| module | src/rcr/common/__init__.py | main |  |  |
| module | src/rcr/common/albums.py | main |  |  |
| declaration | src/rcr/common/albums.py:6 `album` | main | tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/albums.py:10 `album_components` | main | tests/test_whoweave_results.py, tests/test_whoweave_pass3.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/albums.py:22 `album_components.root` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_annotation_imports.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| module | src/rcr/common/bpjdet.py | main |  |  |
| declaration | src/rcr/common/bpjdet.py:22 `validate_config` | main | tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/bpjdet.py:40 `prepare` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_annotation_imports.py, tests/test_whoweave_pass3.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/bpjdet.py:90 `load_model` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/bpjdet.py:107 `_iou_one` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/bpjdet.py:121 `_contains` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/bpjdet.py:125 `_link_heads` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/bpjdet.py:163 `person_slots` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/bpjdet.py:194 `detect_persons` | main | tests/test_coarse.py |  |
| artifact reference | src/rcr/common/bpjdet.py:17 `ch_head_s_1536_e150_best_mMR.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/common/campaign.py | main |  |  |
| declaration | src/rcr/common/campaign.py:11 `campaign_path` | main | tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/campaign.py:15 `main_manifest_path` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/campaign.py:22 `campaign_record` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/campaign.py:40 `register_seed` | main | tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/campaign.py:52 `lock_seed` | main | tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/campaign.py:105 `verify_seed` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/campaign.py:135 `seeds_report` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/common/campaign.py:12 `campaign.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/campaign.py:18 `f'main-manifest-seed-{pipeline_seed(cfg)}.json'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/campaign.py:69 `f'seed-{seed}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/campaign.py:18 `.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/campaign.py:69 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/campaign.py:82 `manifest.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/common/config.py | main |  |  |
| declaration | src/rcr/common/config.py:14 `_read` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/config.py:15 `_read.UniqueLoader` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:18 `_read.mapping` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/config.py:39 `_structure` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:69 `_merge` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:76 `_expand` | main | tests/test_evaluation_statistics.py |  |
| declaration | src/rcr/common/config.py:106 `_reject_retired` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:122 `load_config` | main | tests/test_coarse.py, tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/config.py:154 `_merge_science_runtime` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:164 `_project` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/config.py:174 `scientific_config` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:179 `runtime_config` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:183 `_validate_resolved_keys` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:195 `_validate_resolved_keys.walk` | main | tests/test_dataset.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/config.py:219 `save_config` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/config.py:225 `override_config` | main | tests/test_coarse.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/config.py:252 `parse_overrides` | main | tests/test_coarse.py |  |
| declaration | src/rcr/common/config.py:264 `validate_config` | main | tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/config.py:360 `validate_config.numeric_limits` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:390 `supervision_settings` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:406 `training_operation_settings` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/config.py:428 `validate_training_schedule` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/common/config.py:11 `configs/runtime/local.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/config.py:95 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/config.py:10 `config_schema.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/common/crossfit.py | main |  |  |
| declaration | src/rcr/common/crossfit.py:9 `crossfit_folds` | main | tests/test_whoweave.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/crossfit.py:15 `crossfit_folds.find` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_annotation_imports.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| module | src/rcr/common/data.py | main |  |  |
| declaration | src/rcr/common/data.py:18 `RCRInputs` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/data.py:30 `RCRInputs.image_path` | main | tests/test_dataset.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/data.py:35 `RCRData` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/data.py:41 `inference_sample` | main | tests/test_dataset.py |  |
| declaration | src/rcr/common/data.py:59 `inference_samples` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/data.py:63 `inference_data` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/data.py:81 `load_rcr_inputs` | main | tests/test_dataset.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/data.py:94 `_load_split_ids` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/data.py:110 `load_rcr_data` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_naming_contracts.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/data.py:123 `_load_data` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/data.py:202 `split_inputs` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/data.py:211 `split_samples` | main | tests/test_dataset.py, tests/test_naming_contracts.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/data.py:236 `sample_selection_texts` | main | tests/test_dataset.py |  |
| declaration | src/rcr/common/data.py:243 `subject_identity_ids` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/data.py:249 `required_identity_ids` | main | tests/test_dataset.py |  |
| declaration | src/rcr/common/data.py:254 `split_image_ids` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/data.py:265 `split_fingerprint` | main | tests/test_whoweave_pass3.py |  |
| artifact reference | src/rcr/common/data.py:164 `samples.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/data.py:165 `images.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/data.py:155 `gallery.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/data.py:196 `head_boxes.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/data.py:161 `manifest.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/common/detection.py | main |  |  |
| declaration | src/rcr/common/detection.py:22 `_validate_boxes` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/detection.py:34 `_cache_id` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/detection.py:54 `_source` | main | tests/test_whoweave_config.py, tests/test_whoweave.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/detection.py:58 `_validate_heads` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/detection.py:72 `DetectionCache` | main | tests/test_coarse.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/detection.py:75 `DetectionCache.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/detection.py:127 `DetectionCache.validate_gallery` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/detection.py:131 `DetectionCache.check_config` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/detection.py:137 `DetectionCache.load_geometry` | main | tests/test_coarse.py |  |
| declaration | src/rcr/common/detection.py:147 `build_detection_cache` | main | tests/test_whoweave_pass3.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/detection.py:170 `_build` | main | tests/test_coarse.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_campaign.py |  |
| artifact reference | src/rcr/common/detection.py:180 `.build.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/detection.py:157 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/detection.py:203 `f'{i}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/detection.py:203 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/common/geometry.py | main |  |  |
| declaration | src/rcr/common/geometry.py:6 `letterbox_geometry` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/geometry.py:21 `boxes_to_letterbox` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/geometry.py:37 `relative_detection_geometry` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/geometry.py:66 `normalized_detection_geometry` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/common/io.py | main |  |  |
| declaration | src/rcr/common/io.py:17 `iter_jsonl` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/io.py:26 `load_jsonl` | main | tests/test_coarse.py, tests/test_dataset.py |  |
| declaration | src/rcr/common/io.py:32 `index_unique` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/io.py:43 `atomic_write_text` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/io.py:52 `write_jsonl` | main | tests/test_dataset.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/io.py:67 `image_relative_path` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/io.py:84 `coarse_output_directory` | main | tests/test_naming_contracts.py |  |
| declaration | src/rcr/common/io.py:89 `write_json` | main | tests/test_dataset.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/common/io.py:93 `write_coarse_summary` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/io.py:104 `sha256_file` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_golden_trace.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/io.py:112 `save_coarse_rankings` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/common/io.py:94 `summary.csv` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/io.py:123 `rankings.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/io.py:124 `run.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/io.py:120 `metrics.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/common/json_views.py | main |  |  |
| declaration | src/rcr/common/json_views.py:10 `value_end` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/json_views.py:39 `object_spans` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/json_views.py:74 `project_object` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/json_views.py:80 `public_sample` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/json_views.py:104 `selected_jsonl` | main | tests/test_whoweave_pass3.py, tests/test_whoweave_reader.py |  |
| module | src/rcr/common/official.py | main |  |  |
| declaration | src/rcr/common/official.py:23 `official_methods` | main | tests/test_coarse.py, tests/test_sigir.py, tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/official.py:52 `paper_inputs` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/official.py:60 `paper_inputs.bundle` | main | tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/official.py:127 `method_config` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/official.py:137 `manifest_path` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/official.py:147 `dataset_hashes` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/official.py:161 `locked_runtime_config` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/official.py:174 `locked_runtime` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/official.py:188 `validate_official_roots` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/official.py:210 `_record` | main | tests/test_coarse.py, tests/test_whoweave_results.py, tests/test_golden_trace.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/official.py:241 `lock_official_manifest` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/official.py:257 `verify_official_manifest` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/common/official.py:306 `verify_locked_pipeline` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/official.py:347 `verify_training_completion` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/official.py:457 `validate_official_schedule` | main | tests/test_whoweave_protocol.py |  |
| artifact reference | src/rcr/common/official.py:20 `configs/sigir_matrix.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:118 `report.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:144 `official-manifest.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:151 `manifest.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:152 `samples.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:153 `images.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:154 `gallery.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:155 `head_boxes.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:445 `outer/last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:58 `docs/whoweave_test_history.md` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:73 `metrics.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:73 `per-query.npz` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:317 `pipeline-lock.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:429 `f'inner-{entry['fold']}/last.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:119 `f'oracle-membership-seed-{s}.npz'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:359 `reference-grounder.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:360 `best.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:361 `f'seed-{seed}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:389 `last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:429 `/last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:90 `val-cost.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:119 `.npz` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:361 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:408 `f'epoch-{best['epoch']}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:364 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/official.py:375 `validation.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/common/protocol.py | main |  |  |
| declaration | src/rcr/common/protocol.py:10 `pipeline_seeds` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/protocol.py:21 `pipeline_seed` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/protocol.py:28 `active_seeds` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/protocol.py:33 `seed_config` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/protocol.py:67 `validation_epochs` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/protocol.py:81 `selection_key` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/protocol.py:87 `_selection_key` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/protocol.py:104 `pipeline_lock` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/protocol.py:221 `require_locked_upstream` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/common/protocol.py:245 `test_gate_record` | main | tests/test_whoweave_results.py |  |
| declaration | src/rcr/common/protocol.py:257 `require_training` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/protocol.py:281 `require_test_access` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/protocol.py:319 `test_access_scope` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/protocol.py:327 `test_access_scope.scoped` | main | tests/test_dataset.py |  |
| artifact reference | src/rcr/common/protocol.py:226 `pipeline-lock.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:41 `grounding/reference-memberships.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:49 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:52 `condition-sentences.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:53 `condition-sentence-index.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:54 `scene-tokens.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:55 `detection-patch-boxes.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:58 `coarse/best.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:121 `reference-memberships.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:122 `reference-grounder.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:123 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:124 `folds.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:125 `best.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:126 `selected.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:128 `f'seed-{seed}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:148 `.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:128 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:165 `f'candidate-bank-seed-{seed}-{split}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:235 `f'seed-{pipeline_seed(cfg)}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:167 `gallery-geometry.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/protocol.py:191 `*.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/common/provenance.py | main |  |  |
| declaration | src/rcr/common/provenance.py:14 `source_digest` | main | tests/test_whoweave_results.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/provenance.py:41 `config_digest` | main | tests/test_whoweave_results.py, tests/test_naming_contracts.py, tests/test_whoweave_config.py, tests/test_tracking.py |  |
| declaration | src/rcr/common/provenance.py:52 `artifact_provenance` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/provenance.py:105 `pretrained_hashes` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/provenance.py:123 `record_artifact` | main | tests/test_whoweave_pass3.py, tests/test_whoweave_campaign.py |  |
| artifact reference | src/rcr/common/provenance.py:30 `configs/whoweave.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/provenance.py:31 `configs/sigir_matrix.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/provenance.py:33 `src/rcr/common/config_schema.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/provenance.py:34 `requirements/whoweave-environment.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/provenance.py:58 `samples.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/provenance.py:69 `manifest.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/provenance.py:70 `images.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/provenance.py:71 `gallery.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/provenance.py:72 `head_boxes.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/provenance.py:127 `.provenance.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/common/runtime.py | main |  |  |
| declaration | src/rcr/common/runtime.py:15 `resolve_device` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/runtime.py:30 `configure_determinism` | main | tests/test_whoweave_protocol.py |  |
| declaration | src/rcr/common/runtime.py:55 `seed_everything` | main | tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_pass4.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/runtime.py:63 `rng_state` | main | tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/runtime.py:80 `restore_rng_state` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/runtime.py:95 `isolated_evaluation` | main | tests/test_whoweave_protocol.py |  |
| declaration | src/rcr/common/runtime.py:110 `seed_feature_extraction` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/runtime.py:115 `check_environment` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/common/runtime.py:158 `numerical_runtime` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/common/torch_io.py | main |  |  |
| declaration | src/rcr/common/torch_io.py:12 `tensor_bytes` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/torch_io.py:16 `tensor_bytes.visit` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/torch_io.py:31 `require_disk_space` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/torch_io.py:44 `save_torch` | main | tests/test_whoweave_protocol.py, tests/test_tracking.py |  |
| declaration | src/rcr/common/torch_io.py:56 `remove_shards` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/torch_io.py:64 `tensor_digest` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/torch_io.py:68 `tensor_digest.visit` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/torch_io.py:91 `epoch_checkpoint` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/torch_io.py:108 `resume_epoch` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/common/tracking.py | main |  |  |
| declaration | src/rcr/common/tracking.py:30 `isolated_tracking` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/tracking.py:39 `authenticated` | main | tests/test_tracking.py |  |
| declaration | src/rcr/common/tracking.py:51 `flatten` | main | tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/tracking.py:63 `optimizer_metrics` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/tracking.py:74 `gpu_metrics` | main | tests/test_tracking.py |  |
| declaration | src/rcr/common/tracking.py:94 `Tracker` | main | tests/test_coarse.py, tests/test_tracking.py |  |
| declaration | src/rcr/common/tracking.py:103 `Tracker.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/tracking.py:205 `Tracker._persist` | main | tests/test_dataset.py |  |
| declaration | src/rcr/common/tracking.py:208 `Tracker._connect` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/tracking.py:288 `Tracker._flush` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/tracking.py:317 `Tracker._close_failed` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/tracking.py:325 `Tracker._record` | main | tests/test_coarse.py, tests/test_whoweave_results.py, tests/test_golden_trace.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/tracking.py:348 `Tracker._csv_rows` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/tracking.py:358 `Tracker.epoch` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/tracking.py:368 `Tracker.step` | main | tests/test_coarse.py, tests/test_sigir.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/tracking.py:380 `Tracker.event` | main | tests/test_tracking.py |  |
| declaration | src/rcr/common/tracking.py:383 `Tracker.summary` | main | tests/test_coarse.py, tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/tracking.py:386 `Tracker.table` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_annotation_imports.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/common/tracking.py:389 `Tracker.selection` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/tracking.py:420 `Tracker.state_dict` | main | tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/common/tracking.py:423 `Tracker.check_resume` | main | tests/test_tracking.py |  |
| declaration | src/rcr/common/tracking.py:427 `Tracker.provenance` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/common/tracking.py:440 `Tracker.finish` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_tracking.py, tests/test_review_bundle.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/common/tracking.py:453 `Tracker.__enter__` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/tracking.py:456 `Tracker.__exit__` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/tracking.py:460 `fitted_metrics` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/common/tracking.py:499 `track_evaluation_summary` | main | tests/test_tracking.py |  |
| declaration | src/rcr/common/tracking.py:549 `_evaluation_scalars` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/common/tracking.py:112 `state.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/tracking.py:113 `scalars.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/tracking.py:187 `config.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/tracking.py:334 `scalars.csv` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/tracking.py:115 `last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/tracking.py:115 `full/last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/tracking.py:396 `f'epoch-{row['epoch']}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/common/tracking.py:396 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/evaluation/__init__.py | main |  |  |
| module | src/rcr/evaluation/evaluate.py | main |  |  |
| declaration | src/rcr/evaluation/evaluate.py:22 `selection_metrics` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/evaluate.py:33 `evaluate_retrieval_output` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/evaluate.py:55 `evaluate_retrieval_output.decode` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/evaluation/evaluate.py:93 `_identity_image_index` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/evaluation/evaluate.py:102 `_identity_positive_set` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/evaluate.py:110 `validate_gallery` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/evaluate.py:118 `validate_ranking` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/evaluate.py:128 `positive_sets` | main | tests/test_dataset.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/evaluation/evaluate.py:141 `_mean` | main | tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/evaluation/evaluate.py:145 `_aggregate_overall` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/evaluate.py:180 `_aggregate_cases` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/evaluate.py:197 `evaluate_rankings` | main | tests/test_evaluation_statistics.py |  |
| module | src/rcr/evaluation/metrics.py | main |  |  |
| declaration | src/rcr/evaluation/metrics.py:13 `masked_average_precision` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/metrics.py:25 `_positive_set` | main | tests/test_dataset.py |  |
| declaration | src/rcr/evaluation/metrics.py:32 `average_precision` | main | tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/evaluation/metrics.py:48 `average_precision_at_ranks` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/metrics.py:58 `recall_at_k` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/metrics.py:72 `candidate_recall_at_k` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/evaluation/provenance.py | main |  |  |
| declaration | src/rcr/evaluation/provenance.py:37 `digest_json` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/provenance.py:43 `benchmark_metadata` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/provenance.py:78 `retrieval_metadata` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/provenance.py:115 `git_snapshot` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/provenance.py:119 `git_snapshot.git` | main | tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/evaluation/provenance.py:137 `runtime_metadata` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/evaluation/report.py | main |  |  |
| declaration | src/rcr/evaluation/report.py:35 `ReportError` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/report.py:39 `default_runs` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/report.py:44 `_read` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/evaluation/report.py:54 `_integer` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/report.py:60 `_metric` | main | tests/test_coarse.py, tests/test_sigir.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/evaluation/report.py:71 `_hash` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/report.py:77 `_close` | main | tests/test_coarse.py, tests/test_sigir.py, tests/test_whoweave_config.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/evaluation/report.py:85 `load_run` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/report.py:220 `table_rows` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/report.py:249 `_latex_escape` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/report.py:265 `render_table` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/report.py:325 `generate_report` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/evaluation/report.py:94 `run.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/evaluation/report.py:95 `metrics.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/evaluation/report.py:149 `f'{label}: metrics.json belongs to a different run.json'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/evaluation/report.py:149 `: metrics.json belongs to a different run.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/evaluation/runner.py | main |  |  |
| declaration | src/rcr/evaluation/runner.py:13 `save_evaluation` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/evaluation/runner.py:30 `evaluate_run` | main | tests/test_naming_contracts.py, tests/test_whoweave.py |  |
| artifact reference | src/rcr/evaluation/runner.py:44 `run.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/evaluation/runner.py:22 `metrics.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/evaluation/runner.py:57 `rankings.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/evaluation/statistics.py | main |  |  |
| declaration | src/rcr/evaluation/statistics.py:8 `album_bootstrap` | main | tests/test_evaluation_statistics.py |  |
| declaration | src/rcr/evaluation/statistics.py:37 `album_bootstrap.means` | main | tests/test_evaluation_statistics.py |  |
| declaration | src/rcr/evaluation/statistics.py:46 `album_bootstrap.entry` | main | tests/test_annotation_imports.py, tests/test_whoweave.py |  |
| module | src/rcr/whoweave/__init__.py | main |  |  |
| declaration | src/rcr/whoweave/__init__.py:8 `bank_schema` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/__init__.py:18 `scorer_schema` | main | tests/test_whoweave_results.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/__init__.py:50 `sentence_schema` | main | tests/test_whoweave_consistency.py, tests/test_whoweave.py |  |
| module | src/rcr/whoweave/ablation/__init__.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/__init__.py:80 `reranker_class` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/__init__.py:113 `build_reranker` | registered ablation or probe | tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/ablation/__init__.py:118 `reranker_evidence_class` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/__init__.py:123 `load_reranker_evidence` | registered ablation or probe | tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/ablation/__init__.py:130 `normalization_probe` | registered ablation or probe | tests/test_whoweave_pass4.py, tests/test_whoweave_pass2.py |  |
| module | src/rcr/whoweave/ablation/fixed_crop_share.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/fixed_crop_share.py:7 `FixedCropShare` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/fixed_crop_share.py:8 `FixedCropShare.make_scene_interaction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/global_crop_share.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/global_crop_share.py:9 `GlobalCropInteraction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/global_crop_share.py:10 `GlobalCropInteraction.__init__` | registered ablation or probe | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/ablation/global_crop_share.py:16 `GlobalCropInteraction.mix` | registered ablation or probe | tests/test_whoweave_results.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/ablation/global_crop_share.py:31 `GlobalCropShare` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/global_crop_share.py:32 `GlobalCropShare.make_scene_interaction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/image_level_fusion.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/image_level_fusion.py:11 `ImageLevelFusion` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_level_fusion.py:14 `ImageLevelFusion.make_person_encoder` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_level_fusion.py:17 `ImageLevelFusion.make_pair_reader` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_level_fusion.py:20 `ImageLevelFusion.make_scene_interaction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_level_fusion.py:23 `ImageLevelFusion.make_fusion` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_level_fusion.py:34 `ImageLevelFusion.forward` | registered ablation or probe | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| module | src/rcr/whoweave/ablation/image_sentence_context.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/image_sentence_context.py:20 `ImageVectorEvidence` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_sentence_context.py:21 `ImageVectorEvidence.load_context` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_sentence_context.py:33 `ImageVectorEvidence.context_files` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_sentence_context.py:38 `ImageSentenceFusion` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_sentence_context.py:41 `ImageSentenceFusion.inputs` | registered ablation or probe | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/ablation/image_sentence_context.py:58 `ImageSentenceContext` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/image_sentence_context.py:61 `ImageSentenceContext.make_fusion` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/independent_pooling.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/independent_pooling.py:9 `IndependentPooling` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/independent_pooling.py:10 `IndependentPooling.make_person_encoder` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/independent_pooling.py:23 `IndependentPooling.pool_person_features` | registered ablation or probe | tests/test_sigir.py, tests/test_whoweave_reader.py |  |
| module | src/rcr/whoweave/ablation/next_candidate_scene.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/next_candidate_scene.py:12 `NextCandidateSceneInteraction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/next_candidate_scene.py:13 `NextCandidateSceneInteraction.candidate_images` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/ablation/next_candidate_scene.py:18 `NextCandidateScene` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/next_candidate_scene.py:19 `NextCandidateScene.make_scene_interaction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/reassigned_conditions.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/reassigned_conditions.py:12 `ReassignedConditionRows` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/reassigned_conditions.py:13 `ReassignedConditionRows.condition_rows` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/ablation/reassigned_conditions.py:22 `ReassignedPairReader` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/reassigned_conditions.py:26 `ReassignedCosineReader` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/reassigned_conditions.py:30 `ReassignedConditions` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/reassigned_conditions.py:31 `ReassignedConditions.make_pair_reader` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/reassigned_conditions.py:35 `ReassignedConditions.make_normalization_pair_reader` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/separate_scene_channel.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/separate_scene_channel.py:18 `SeparateSceneContext` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/separate_scene_channel.py:19 `SeparateSceneContext.mix` | registered ablation or probe | tests/test_whoweave_results.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/ablation/separate_scene_channel.py:35 `SeparateSceneChannel` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/separate_scene_channel.py:36 `SeparateSceneChannel.make_person_encoder` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/separate_scene_channel.py:45 `SeparateSceneChannel.make_scene_interaction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/separate_scene_channel.py:49 `SeparateSceneChannel.make_normalization_context` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/shared_initialization.py | main |  |  |
| declaration | src/rcr/whoweave/ablation/shared_initialization.py:12 `SharedInitializationAblation` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/shared_initialization.py:13 `SharedInitializationAblation.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| module | src/rcr/whoweave/ablation/subject_balanced_pooling.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/subject_balanced_pooling.py:6 `SubjectBalancedPooling` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/subject_balanced_pooling.py:7 `SubjectBalancedPooling.pool_person_features` | registered ablation or probe | tests/test_sigir.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/ablation/subject_balanced_pooling.py:24 `subject_balanced_pool` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| module | src/rcr/whoweave/ablation/subject_nonempty_pooling.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/subject_nonempty_pooling.py:6 `SubjectNonemptyPooling` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/subject_nonempty_pooling.py:7 `SubjectNonemptyPooling.pool_person_features` | registered ablation or probe | tests/test_sigir.py, tests/test_whoweave_reader.py |  |
| module | src/rcr/whoweave/ablation/unbound_pooling.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/unbound_pooling.py:9 `unbound_pool` | registered ablation or probe | tests/test_sigir.py, tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/ablation/unbound_pooling.py:27 `unbound_pool.reduce` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/unbound_pooling.py:66 `segmented_unbound` | registered ablation or probe | tests/test_sigir.py |  |
| declaration | src/rcr/whoweave/ablation/unbound_pooling.py:87 `segmented_unbound.reduce` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/unbound_pooling.py:113 `UnboundPersonPooling` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/unbound_pooling.py:114 `UnboundPersonPooling.forward` | registered ablation or probe | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/ablation/unbound_pooling.py:118 `UnboundPooling` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/unbound_pooling.py:119 `UnboundPooling.make_person_pooling` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/unbound_pooling.py:122 `UnboundPooling.pool_person_features` | registered ablation or probe | tests/test_sigir.py, tests/test_whoweave_reader.py |  |
| module | src/rcr/whoweave/ablation/with_appearance_affinity.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:16 `AppearanceAffinityEvidence` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:17 `AppearanceAffinityEvidence.load_context` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:33 `AppearanceSceneInteraction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:34 `AppearanceSceneInteraction._init_selection` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:40 `AppearanceSceneInteraction.reader_parameters` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:44 `AppearanceSceneInteraction.selection` | registered ablation or probe | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:61 `AppearanceSceneInteraction.selection.add_person` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:79 `AppearanceSceneInteraction.person_query` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:87 `AppearanceSceneInteraction.person_query.person_query` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:107 `WithAppearanceAffinity` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/with_appearance_affinity.py:110 `WithAppearanceAffinity.make_scene_interaction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/without_apsi.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/without_apsi.py:13 `CropRerankerEvidence` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_apsi.py:14 `CropRerankerEvidence.load_context` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_apsi.py:19 `CropRerankerEvidence.context_files` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_apsi.py:24 `WithoutApsi` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_apsi.py:27 `WithoutApsi.make_scene_interaction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/without_bilinear_reader.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/without_bilinear_reader.py:11 `WithoutBilinearReader` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_bilinear_reader.py:12 `WithoutBilinearReader.make_pair_reader` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/without_image_features.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/without_image_features.py:13 `ZeroImageFeatureFusion` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_image_features.py:14 `ZeroImageFeatureFusion.image_features` | registered ablation or probe | tests/test_dataset.py, tests/test_sigir.py, tests/test_whoweave_consistency.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/ablation/without_image_features.py:19 `WithoutImageFeatures` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_image_features.py:20 `WithoutImageFeatures.make_fusion` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/without_max_pooling.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/without_max_pooling.py:13 `SumOnlyPersonPooling` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_max_pooling.py:14 `SumOnlyPersonPooling.maximum` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/ablation/without_max_pooling.py:19 `WithoutMaxPooling` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_max_pooling.py:20 `WithoutMaxPooling.make_person_pooling` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/ablation/without_position_logits.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/ablation/without_position_logits.py:18 `PositionFreeSceneInteraction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_position_logits.py:19 `PositionFreeSceneInteraction.__init__` | registered ablation or probe | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/ablation/without_position_logits.py:28 `PositionFreeSceneInteraction.selection` | registered ablation or probe | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/ablation/without_position_logits.py:40 `WithoutPositionLogits` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/ablation/without_position_logits.py:41 `WithoutPositionLogits.make_scene_interaction` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/coarse/__init__.py | main |  |  |
| module | src/rcr/whoweave/coarse/conditions.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/conditions.py:6 `caption_prompt` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/coarse/conditions.py:11 `query_prompts` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/coarse/contracts.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/contracts.py:22 `_finite` | main | tests/test_dataset.py, tests/test_whoweave_consistency.py |  |
| declaration | src/rcr/whoweave/coarse/contracts.py:26 `scoring_values` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/contracts.py:59 `checkpoint_fingerprint` | main | tests/test_coarse.py |  |
| declaration | src/rcr/whoweave/coarse/contracts.py:64 `validate_checkpoint_contract` | main | tests/test_coarse.py, tests/test_naming_contracts.py |  |
| declaration | src/rcr/whoweave/coarse/contracts.py:119 `contracts_record` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/coarse/identity.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/identity.py:32 `identity_similarity` | main | tests/test_coarse.py |  |
| declaration | src/rcr/whoweave/coarse/identity.py:47 `crop_representation` | main | tests/test_coarse.py |  |
| declaration | src/rcr/whoweave/coarse/identity.py:68 `identity_training_settings` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/identity.py:92 `identity_training_pools` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/identity.py:111 `train_identity_projections` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/coarse/identity.py:142 `train_identity_projections.compute_loss` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/coarse/membership.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/membership.py:20 `ReferenceMembership` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/coarse/membership.py:28 `ReferenceMembershipPredictions` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/coarse/membership.py:36 `ReferenceMembershipPredictions.from_config` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/coarse/membership.py:76 `ReferenceMembershipPredictions.test_extension` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/coarse/membership.py:98 `ReferenceMembershipPredictions.member_sets` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/coarse/membership.py:153 `ReferenceMembershipPredictions.check_checkpoint` | main | tests/test_coarse.py |  |
| declaration | src/rcr/whoweave/coarse/membership.py:176 `ReferenceMembershipPredictions.check_evidence` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/membership.py:192 `load_reference_membership` | main | tests/test_coarse.py, tests/test_whoweave.py |  |
| artifact reference | src/rcr/whoweave/coarse/membership.py:82 `reference-memberships-test.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/membership.py:45 `.provenance.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/membership.py:91 `reference-grounder.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/coarse/model.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/model.py:20 `CoarseRetrievalModel` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/coarse/model.py:28 `CoarseRetrievalModel.from_checkpoint` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/coarse/model.py:49 `build_checkpoint` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/coarse/ranking.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/ranking.py:32 `IdentityTable` | main | tests/test_coarse.py |  |
| declaration | src/rcr/whoweave/coarse/ranking.py:41 `identity_table` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/ranking.py:59 `reference_member_indices` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/ranking.py:65 `initial_retrieval_components` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/ranking.py:100 `initial_retrieval_order` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/ranking.py:111 `retrieve_rankings` | main | tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| module | src/rcr/whoweave/coarse/retrieve.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/retrieve.py:49 `load_checkpoint` | main | tests/test_coarse.py |  |
| declaration | src/rcr/whoweave/coarse/retrieve.py:60 `check_checkpoint_inputs` | main | tests/test_coarse.py |  |
| declaration | src/rcr/whoweave/coarse/retrieve.py:88 `check_validation_selection` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/retrieve.py:104 `retrieve` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/coarse/retrieve.py:202 `run_coarse_evaluation` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/retrieve.py:208 `run_coarse_evaluation.stage` | main | tests/test_coarse.py, tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_golden_trace.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| artifact reference | src/rcr/whoweave/coarse/retrieve.py:196 `rankings.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/retrieve.py:196 `run.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/retrieve.py:198 `f'Saved {directory}/rankings.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/retrieve.py:205 `run_config.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/retrieve.py:198 `/rankings.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/retrieve.py:218 `metrics.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/coarse/schema.py | main |  |  |
| module | src/rcr/whoweave/coarse/scores.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/scores.py:9 `gallery_population_zscore` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/scores.py:18 `subject_weights` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/scores.py:27 `gallery_identity_score` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/coarse/selection.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/selection.py:34 `_write_selection` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/selection.py:49 `validate_candidate` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/coarse/selection.py:175 `ensure_selection` | main | tests/test_whoweave_pass3.py |  |
| artifact reference | src/rcr/whoweave/coarse/selection.py:193 `best.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/selection.py:194 `selected.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/selection.py:94 `metrics.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/selection.py:112 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/selection.py:151 `validation.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/selection.py:109 `f'epoch-{epoch}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/selection.py:109 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/selection.py:211 `rankings.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/selection.py:211 `run.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/coarse/supervision.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:24 `_head_boxes` | main | tests/test_dataset.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:31 `_head_centers_inside` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:40 `match_heads_to_persons` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:105 `head_identity` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:111 `head_box_iou` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:128 `_match_observed_heads` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:167 `head_alignment` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:184 `align_identities` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:192 `TrainIdentityLabels` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:195 `TrainIdentityLabels.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:226 `TrainIdentityLabels.__call__` | main | tests/test_coarse.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:241 `TrainIdentityLabels.save` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_golden_trace.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:259 `identity_codes` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/supervision.py:273 `prepare_train_supervision` | main | tests/test_whoweave_pass3.py, tests/test_whoweave_campaign.py |  |
| module | src/rcr/whoweave/coarse/train.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/train.py:64 `_training_config` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/train.py:81 `train_slot_labels` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/train.py:98 `train` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_golden_trace.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/coarse/train.py:116 `_train` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/coarse/train.py:235 `_fit_stages` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/train.py:252 `_fit_stages.candidate` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/coarse/train.py:306 `_fit_stages.fit_identity_stage` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/whoweave/coarse/train.py:72 `best.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:72 `last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:186 `config.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:187 `runtime.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:189 `provenance.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:195 `training_data.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:287 `f'epoch-{epoch}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:336 `selected.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:337 `validation.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:338 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:287 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/train.py:339 `epoch-*.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/coarse/training_run.py | main |  |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:31 `TrainingInterrupted` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:35 `TrainingRun` | main | tests/test_naming_contracts.py, tests/test_whoweave_protocol.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:38 `TrainingRun.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:65 `TrainingRun._restore` | main | tests/test_whoweave_protocol.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:96 `TrainingRun.epoch` | main | tests/test_coarse.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:100 `TrainingRun.__enter__` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:106 `TrainingRun._interrupt` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:111 `TrainingRun.__exit__` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:117 `TrainingRun.start_tracking` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:136 `TrainingRun.track_best` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:146 `TrainingRun.restore_logs` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:154 `TrainingRun.save` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_golden_trace.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:194 `TrainingRun.finish_stage` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:204 `TrainingRun.stage` | main | tests/test_coarse.py, tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_golden_trace.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:213 `TrainingRun.check_interrupt` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:220 `FitLoop` | main | tests/test_coarse.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:223 `FitLoop.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:242 `FitLoop._restore` | main | tests/test_whoweave_protocol.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:259 `FitLoop._snapshot` | main | tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:287 `FitLoop.optimize_epoch` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:327 `FitLoop._step` | main | tests/test_coarse.py, tests/test_tracking.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:351 `FitLoop.finish_epoch` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:417 `require_new_run` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:429 `training_lock` | main | tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:440 `stage_path` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:445 `load_stage` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/coarse/training_run.py:462 `save_stage` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/whoweave/coarse/training_run.py:442 `f'{name}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/training_run.py:44 `last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/training_run.py:419 `best.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/training_run.py:419 `selected.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/training_run.py:420 `*.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/training_run.py:442 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/training_run.py:149 `history.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/training_run.py:152 `performance.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/coarse/training_run.py:180 `training_status.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/evidence/__init__.py | main |  |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:26 `load_crop_vectors` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:38 `load_condition_index` | main | tests/test_naming_contracts.py |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:52 `load_evidence_artifact` | main | tests/test_naming_contracts.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:62 `save_evidence_artifact` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:71 `permitted_splits` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:80 `requested_splits` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:86 `validate_splits` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:107 `validate_bank_features` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:136 `load_candidate_bank_split` | main | tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:171 `build_frozen_evidence` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:193 `_build` | main | tests/test_coarse.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/evidence/__init__.py:387 `fit_evidence` | main | tests/test_whoweave_pass3.py |  |
| artifact reference | src/rcr/whoweave/evidence/__init__.py:29 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/__init__.py:141 `f'candidate-bank-seed-{seed}-{split}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/__init__.py:141 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/__init__.py:275 `evidence-state.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/__init__.py:337 `gallery-geometry.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/__init__.py:346 `f'candidate-bank-seed-{s}{suffix}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/evidence/candidate_bank.py | main |  |  |
| declaration | src/rcr/whoweave/evidence/candidate_bank.py:54 `partition_album_components` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/evidence/candidate_bank.py:82 `candidate_labels` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/candidate_bank.py:140 `pack_candidate_bank` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/candidate_bank.py:187 `native_prompts` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/candidate_bank.py:208 `build_candidate_banks` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/candidate_bank.py:417 `load_coarse_checkpoints` | main | tests/test_whoweave.py |  |
| artifact reference | src/rcr/whoweave/evidence/candidate_bank.py:241 `gallery-geometry.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/candidate_bank.py:255 `f'candidate-bank-seed-{seed}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/candidate_bank.py:255 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/candidate_bank.py:405 `f'candidate-bank-seed-{seed}-{split}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/candidate_bank.py:443 `selected.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/candidate_bank.py:244 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/candidate_bank.py:446 `bank requires the coarse stage's validation-selected selected.yaml` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/evidence/checks.py | main |  |  |
| declaration | src/rcr/whoweave/evidence/checks.py:22 `agreement` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/checks.py:33 `gap` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/checks.py:44 `compare_candidate_banks` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/checks.py:132 `compare_condition_sentences` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/checks.py:171 `compare_scene_tokens` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/checks.py:216 `compare` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_golden_trace.py, tests/test_whoweave.py |  |
| artifact reference | src/rcr/whoweave/evidence/checks.py:144 `condition-sentence-index.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/checks.py:52 `gallery-geometry.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/checks.py:205 `detection-patch-boxes.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/checks.py:178 `scene-tokens.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/checks.py:78 `f'candidate-bank-seed-{seed}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/checks.py:139 `condition-sentences.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/checks.py:78 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/evidence/condition_sentences.py | main |  |  |
| declaration | src/rcr/whoweave/evidence/condition_sentences.py:27 `SentenceEncoder` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/evidence/condition_sentences.py:30 `SentenceEncoder.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/evidence/condition_sentences.py:34 `SentenceEncoder.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/evidence/condition_sentences.py:41 `load_condition_text_encoder` | main | tests/test_whoweave_protocol.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/evidence/condition_sentences.py:51 `tokenize` | main | tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/evidence/condition_sentences.py:67 `encode_sentences` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/evidence/condition_sentences.py:84 `load_sentences` | main | tests/test_whoweave_consistency.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/condition_sentences.py:114 `training_sentence_digest` | main | tests/test_whoweave_protocol.py |  |
| declaration | src/rcr/whoweave/evidence/condition_sentences.py:134 `build_condition_sentences` | main | tests/test_whoweave.py |  |
| module | src/rcr/whoweave/evidence/fitted.py | main |  |  |
| declaration | src/rcr/whoweave/evidence/fitted.py:26 `validate_image_moments` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/fitted.py:45 `phase_path` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/evidence/fitted.py:54 `phase_config_digest` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/fitted.py:65 `publish_phase` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/evidence/fitted.py:109 `_track_phase` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/fitted.py:153 `load_phase` | main | tests/test_whoweave_protocol.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/fitted.py:222 `export_coarse_phases` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/evidence/fitted.py:254 `verify_evidence_phases` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/whoweave/evidence/fitted.py:51 `f'{phase}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/fitted.py:158 `.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/fitted.py:50 `normalization.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/fitted.py:51 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/fitted.py:238 `reference-grounder.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/fitted.py:243 `reference-memberships.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/fitted.py:244 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/fitted.py:245 `folds.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/evidence/scene_inputs.py | main |  |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:27 `candidate_inventory` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:75 `missing_image_ids` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:85 `write_image_inventory` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:93 `list_missing_images` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:105 `letterbox_image` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:113 `validate_jpeg_quality` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:119 `jpeg_bytes` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:126 `read_scene_input` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:153 `export_scene_inputs` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/scene_inputs.py:196 `export_scene_inputs.write` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_golden_trace.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| artifact reference | src/rcr/whoweave/evidence/scene_inputs.py:44 `gallery-geometry.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/scene_inputs.py:54 `f'candidate-bank-seed-{seed}-{split}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/scene_inputs.py:184 `images.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/scene_inputs.py:54 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/evidence/scene_tokens.py | main |  |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:42 `load_scene_encoder` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:60 `scene_token_vectors` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:72 `scene_input_processor` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:79 `scene_input_processor.encode` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:97 `detection_patch_boxes` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:117 `fit_scene_basis` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:202 `extend_scene_tokens_for_test` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:279 `fit_scene_projection` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:337 `native_scene_units` | main | tests/test_whoweave_protocol.py |  |
| declaration | src/rcr/whoweave/evidence/scene_tokens.py:394 `build_scene_token_cache` | main | tests/test_whoweave.py |  |
| artifact reference | src/rcr/whoweave/evidence/scene_tokens.py:309 `f'candidate-bank-seed-{pipeline_seed(cfg)}-train.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/scene_tokens.py:309 `-train.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/evidence/scene_tokens.py:370 `units.bin` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/features/__init__.py | main |  |  |
| module | src/rcr/whoweave/features/build.py | main |  |  |
| declaration | src/rcr/whoweave/features/build.py:33 `cache_paths` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/build.py:50 `cache_coverage` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/build.py:63 `split_prompts` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/build.py:72 `build_feature_caches` | main | tests/test_whoweave_pass3.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/features/build.py:164 `prepare_encoders` | main | tests/test_whoweave_campaign.py |  |
| artifact reference | src/rcr/whoweave/features/build.py:126 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/features/crops.py | main |  |  |
| declaration | src/rcr/whoweave/features/crops.py:39 `_geometry_key` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/crops.py:49 `CropCache` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/crops.py:52 `CropCache.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/crops.py:111 `CropCache.validate_detections` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/crops.py:121 `CropCache.require` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_config.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/features/crops.py:131 `_source_vectors` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/crops.py:165 `_encode` | main | tests/test_coarse.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/features/crops.py:170 `_encode.flush` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/crops.py:207 `_load_encoder` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/crops.py:226 `build_crop_cache` | main | tests/test_whoweave_campaign.py |  |
| artifact reference | src/rcr/whoweave/features/crops.py:54 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/features/encoders.py | main |  |  |
| declaration | src/rcr/whoweave/features/encoders.py:39 `check_encoder_config` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/encoders.py:53 `FrozenImageEncoder` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/encoders.py:56 `FrozenImageEncoder.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/encoders.py:62 `FrozenImageEncoder.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/encoders.py:69 `_native_tokenizer_model` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/encoders.py:87 `encode_native_text` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/encoders.py:123 `PooledTextCache` | main | tests/test_coarse.py, tests/test_whoweave_pass3.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/features/encoders.py:126 `PooledTextCache.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/encoders.py:155 `PooledTextCache.from_vectors` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/encoders.py:169 `PooledTextCache.__contains__` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/encoders.py:172 `PooledTextCache.missing` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/features/encoders.py:176 `PooledTextCache.get` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_annotation_imports.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/features/encoders.py:188 `build_pooled_text_cache` | main | tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/features/encoders.py:225 `image_encoder_record` | main | tests/test_coarse.py |  |
| artifact reference | src/rcr/whoweave/features/encoders.py:128 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/features/image_features.py | main |  |  |
| declaration | src/rcr/whoweave/features/image_features.py:33 `scene_regions` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/image_features.py:90 `ImageFeatureCache` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/image_features.py:93 `ImageFeatureCache.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/image_features.py:139 `ImageFeatureCache.validate_gallery` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/image_features.py:144 `ImageFeatureCache.validate_detections` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/image_features.py:152 `ImageFeatureCache.load_global_features` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/image_features.py:156 `ImageFeatureCache.require` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_config.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/features/image_features.py:171 `build_image_feature_cache` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/image_features.py:306 `_LetterboxProcessor` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/features/image_features.py:307 `_LetterboxProcessor.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/image_features.py:311 `_LetterboxProcessor.__call__` | main | tests/test_coarse.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/image_features.py:323 `_prepare_scene` | main | tests/test_whoweave_campaign.py |  |
| artifact reference | src/rcr/whoweave/features/image_features.py:212 `.build.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/features/image_features.py:300 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/features/image_features.py:227 `f'{i}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/features/image_features.py:227 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/features/pretrained.py | main |  |  |
| declaration | src/rcr/whoweave/features/pretrained.py:9 `_tokenizer_eos` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/pretrained.py:29 `read_pretrained_constants` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/features/pretrained.py:85 `record_pretrained_constants` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/whoweave/features/pretrained.py:35 `config.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/features/pretrained.py:38 `tokenizer_config.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/features/pretrained.py:40 `tokenizer.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/features/public_text.py | main |  |  |
| declaration | src/rcr/whoweave/features/public_text.py:11 `condition_body` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/public_text.py:17 `condition_spans` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/public_text.py:45 `canonical_condition` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/public_text.py:50 `condition_prompt` | main | tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| module | src/rcr/whoweave/features/store.py | main |  |  |
| declaration | src/rcr/whoweave/features/store.py:16 `gallery_cache_options` | main | tests/test_coarse.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/features/store.py:26 `GalleryCache` | main | tests/test_coarse.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/features/store.py:29 `GalleryCache.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/store.py:63 `GalleryCache.signature` | main | tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/features/store.py:74 `GalleryCache.validate_gallery` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/store.py:78 `GalleryCache.require` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_config.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/features/store.py:88 `GalleryCache.slots` | main | tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/features/store.py:95 `GalleryCache.crop_vectors` | main | tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/store.py:99 `GalleryCache.global_features` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/features/store.py:103 `GalleryCache.geometry` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_whoweave_config.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/store.py:107 `GalleryCache.positions` | main | tests/test_whoweave_config.py |  |
| artifact reference | src/rcr/whoweave/features/store.py:55 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/features/test_inputs.py | main |  |  |
| declaration | src/rcr/whoweave/features/test_inputs.py:10 `InferenceConfig` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/features/test_inputs.py:13 `InferenceConfig.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/features/test_inputs.py:18 `test_input_config` | main | tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/features/test_inputs.py:88 `extend_test_features` | main | tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/features/test_inputs.py:117 `verify_test_features` | main | tests/test_whoweave_pass3.py |  |
| artifact reference | src/rcr/whoweave/features/test_inputs.py:109 `extension.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/features/test_inputs.py:145 `f'{name}/index.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/features/test_inputs.py:69 `index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/features/test_inputs.py:145 `/index.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/features/test_inputs.py:141 `*.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/grounding/__init__.py | main |  |  |
| module | src/rcr/whoweave/grounding/ablation.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/grounding/ablation.py:10 `WithoutLearnedMatching` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/ablation.py:14 `WithoutTextGeometry` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/ablation.py:18 `WithoutPersonContext` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/ablation.py:22 `WithoutCountPrior` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/ablation.py:26 `WithoutWithinSetContrast` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/ablation.py:39 `build_grounder` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/grounding/ablation.py:43 `grounding_variant_config` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| module | src/rcr/whoweave/grounding/model.py | main |  |  |
| declaration | src/rcr/whoweave/grounding/model.py:16 `geometry_features` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/model.py:28 `ReferenceSetGrounder` | main | tests/test_naming_contracts.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/grounding/model.py:35 `ReferenceSetGrounder.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/grounding/model.py:63 `ReferenceSetGrounder.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/grounding/model.py:96 `ReferenceSetGrounder.learned_matching_score` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/grounding/model.py:104 `ReferenceSetGrounder.text_geometry_score` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/grounding/model.py:112 `ReferenceSetGrounder.person_context_score` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/grounding/model.py:148 `ReferenceSetGrounder.logits` | main | tests/test_naming_contracts.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/grounding/model.py:156 `membership_loss` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/grounding/model.py:201 `decode_member_sets` | main | tests/test_whoweave_consistency.py |  |
| declaration | src/rcr/whoweave/grounding/model.py:247 `decode_without_count` | main | tests/test_whoweave_pass4.py |  |
| module | src/rcr/whoweave/grounding/oracle.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/grounding/oracle.py:24 `oracle_memberships` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/grounding/oracle.py:35 `extend_oracle_scene` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/oracle.py:67 `oracle_membership_probe` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| artifact reference | src/rcr/whoweave/grounding/oracle.py:46 `gallery-geometry.pt` | registered ablation or probe | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/grounding/paper.py | main |  |  |
| declaration | src/rcr/whoweave/grounding/paper.py:33 `folder` | main | tests/test_dataset.py, tests/test_tracking.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/grounding/paper.py:38 `ground_files` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/paper.py:107 `report_arrays` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/paper.py:129 `evaluate_grounders` | main | tests/test_whoweave_protocol.py |  |
| artifact reference | src/rcr/whoweave/grounding/paper.py:184 `reference-grounder.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/paper.py:46 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/paper.py:47 `folds.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/paper.py:49 `reference-memberships.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/paper.py:50 `grounding-report.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/paper.py:158 `reference-memberships-test.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/paper.py:54 `last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/paper.py:54 `f'epoch-{epoch}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/paper.py:54 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/grounding/train.py | main |  |  |
| declaration | src/rcr/whoweave/grounding/train.py:53 `load_grounding_inputs` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:64 `alignment_supervision` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:86 `annotated_supervision` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/train.py:98 `cache_description_token_states` | main | tests/test_whoweave_protocol.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:137 `cache_description_vectors` | main | tests/test_whoweave_protocol.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:157 `collate_grounding_queries` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:201 `fit_grounder` | main | tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:360 `predict_member_sets` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:398 `_report` | main | tests/test_sigir.py, tests/test_whoweave_protocol.py, tests/test_evaluation_statistics.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:437 `_report.mean` | main | tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:465 `aligned_subject_mean_f1` | main | tests/test_whoweave_protocol.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:484 `grounding_folds` | main | tests/test_whoweave_protocol.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:491 `_grounding_items` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/train.py:601 `train_grounding` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:618 `_train_grounding` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/grounding/train.py:692 `_train_grounding.evaluate` | main | tests/test_coarse.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/grounding/train.py:831 `predict_test_grounding` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/whoweave/grounding/train.py:839 `reference-grounder.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:843 `reference-memberships-test.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:682 `folds.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:720 `f'epoch-{epoch}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:727 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:806 `grounding-report.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:261 `f'epoch-{first}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:578 `description-vectors.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:582 `description-token-states.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:720 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:249 `last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:264 `history.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/grounding/train.py:352 `f'epoch-{epoch + 1}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/reader/__init__.py | main |  |  |
| module | src/rcr/whoweave/reader/data.py | main |  |  |
| declaration | src/rcr/whoweave/reader/data.py:18 `strict_slots` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/data.py:36 `inputs_digest` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/data.py:48 `load_targets` | main | tests/test_whoweave_reader.py |  |
| artifact reference | src/rcr/whoweave/reader/data.py:55 `context_pairs.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/data.py:41 `samples.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/reader/fit.py | main |  |  |
| declaration | src/rcr/whoweave/reader/fit.py:28 `bind_json` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/fit.py:36 `choose_epoch` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/fit.py:55 `snapshot_reader` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/fit.py:65 `fit_readers` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/fit.py:187 `assemble_views` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/fit.py:207 `train_role_reader` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/whoweave/reader/fit.py:257 `f'candidate-bank-seed-{pipeline_seed(cfg)}-train.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/fit.py:150 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/fit.py:257 `-train.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/fit.py:176 `f'inner-{entry['fold']}/epoch-{epoch}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/fit.py:225 `folds.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/fit.py:140 `f'inner-{entry['fold']}/epoch-{e}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/fit.py:176 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/reader/model.py | main |  |  |
| declaration | src/rcr/whoweave/reader/model.py:27 `reader_tokens` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/model.py:54 `distance_buckets` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/model.py:67 `load_condition_text_encoder` | main | tests/test_whoweave_protocol.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/reader/model.py:80 `RoleReader` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/model.py:81 `RoleReader.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/reader/model.py:97 `RoleReader.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/reader/model.py:164 `role_margin` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/model.py:168 `role_loss` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/model.py:172 `SubjectConditionReader` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/model.py:173 `SubjectConditionReader.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/reader/model.py:178 `SubjectConditionReader.resources` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/model.py:181 `SubjectConditionReader.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| module | src/rcr/whoweave/reader/pairs.py | main |  |  |
| declaration | src/rcr/whoweave/reader/pairs.py:28 `normalized` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/pairs.py:36 `flip` | main | tests/test_coarse.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/pairs.py:37 `flip.replace` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_naming_contracts.py, tests/test_whoweave_pass3.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/pairs.py:46 `clauses` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/pairs.py:70 `role_only` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/pairs.py:93 `swap_memberships` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/pairs.py:104 `replace_conditions` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/pairs.py:131 `role_accuracy` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/pairs.py:136 `median_interval` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/pairs.py:148 `summarize_records` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/pairs.py:202 `pair_records` | main | tests/test_whoweave_reader.py |  |
| artifact reference | src/rcr/whoweave/reader/pairs.py:212 `context_pairs.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/reader/public.py | main |  |  |
| declaration | src/rcr/whoweave/reader/public.py:8 `public_samples` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/public.py:24 `verified_pairs` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/public.py:53 `training_samples` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/whoweave/reader/public.py:15 `samples.jsonl` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/reader/stage.py | main |  |  |
| declaration | src/rcr/whoweave/reader/stage.py:18 `public_row` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/stage.py:26 `cached_vectors` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/stage.py:35 `batches` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/reader/stage.py:43 `measure` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/stage.py:63 `stage` | main | tests/test_coarse.py, tests/test_whoweave_results.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_golden_trace.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| artifact reference | src/rcr/whoweave/reader/stage.py:87 `last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/stage.py:153 `history.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/stage.py:140 `f'epoch-{epoch + 1}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/stage.py:95 `f'epoch-{epoch}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/reader/stage.py:140 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/reader/views.py | main |  |  |
| declaration | src/rcr/whoweave/reader/views.py:8 `ViewTable` | main | tests/test_whoweave_consistency.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/views.py:9 `ViewTable.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/reader/views.py:13 `ViewTable.batch` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/views.py:24 `ViewTable.reencode` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/views.py:29 `read_views` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/views.py:43 `FrozenReader` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/reader/views.py:46 `FrozenReader.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/reader/views.py:49 `FrozenReader.load` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_golden_trace.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/reader/views.py:62 `FrozenReader.resources` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/reader/views.py:65 `FrozenReader.__call__` | main | tests/test_coarse.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/reader/views.py:70 `attach_views` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/rerank/__init__.py | main |  |  |
| module | src/rcr/whoweave/rerank/evaluate.py | main |  |  |
| declaration | src/rcr/whoweave/rerank/evaluate.py:46 `post_apsi_scores` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/evaluate.py:77 `prefix_metrics` | main | tests/test_sigir.py |  |
| declaration | src/rcr/whoweave/rerank/evaluate.py:93 `score_shortlist` | main | tests/test_sigir.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/evaluate.py:128 `_checkpoints` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/evaluate.py:136 `_load_model` | main | tests/test_naming_contracts.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/evaluate.py:223 `evaluate_reranker` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/evaluate.py:487 `aligned_reference` | main | tests/test_whoweave.py |  |
| artifact reference | src/rcr/whoweave/rerank/evaluate.py:131 `f'seed-{s}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/evaluate.py:299 `f'{split}-cost.json'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/evaluate.py:131 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/evaluate.py:299 `-cost.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/evaluate.py:480 `manifest.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/rerank/evidence.py | main |  |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:27 `_load` | main | tests/test_dataset.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:31 `validate_condition_sentence_rows` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:41 `gather_condition_sentences` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:52 `SceneTokenCache` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:66 `SceneTokenCache.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:133 `RerankerEvidence` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:136 `RerankerEvidence.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:220 `RerankerEvidence.load_context` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:241 `RerankerEvidence.context_files` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:248 `RerankerEvidence._pack` | main | tests/test_dataset.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:372 `scoring_run` | main | tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:377 `evaluator_run` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:397 `evaluator_run.local` | main | tests/test_coarse.py, tests/test_sigir.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_review_bundle.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/evidence.py:417 `public_evidence` | main | tests/test_whoweave.py |  |
| artifact reference | src/rcr/whoweave/rerank/evidence.py:161 `gallery-geometry.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/rerank/metrics.py | main |  |  |
| declaration | src/rcr/whoweave/rerank/metrics.py:17 `listwise_loss` | main | tests/test_whoweave_config.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/metrics.py:38 `_validate` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/metrics.py:118 `per_query_gallery_metrics` | main | tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/metrics.py:188 `summarize` | main | tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/metrics.py:215 `paired_album_bootstrap` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/rerank/model.py | main |  |  |
| declaration | src/rcr/whoweave/rerank/model.py:25 `reassign_condition_rows` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:54 `FrozenCosinePairReader` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:57 `FrozenCosinePairReader.identity` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_evaluation_statistics.py, tests/test_review_bundle.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:74 `FrozenCosinePairReader.reader_parameters` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:78 `FrozenCosinePairReader.condition_rows` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:94 `FrozenCosinePairReader.conditions` | main | tests/test_naming_contracts.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:108 `FrozenCosinePairReader.scene_value` | main | tests/test_whoweave_consistency.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:113 `IdentityBoundPairReader` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:116 `IdentityBoundPairReader.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:127 `IdentityBoundPairReader.reader_parameters` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:131 `IdentityBoundPairReader.conditions` | main | tests/test_naming_contracts.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:152 `IdentityBoundPairReader.scene_value` | main | tests/test_whoweave_consistency.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:159 `CropConditionContext` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:164 `CropConditionContext.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:181 `CropConditionContext.reader_parameters` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:185 `CropConditionContext.diagnostics` | main | tests/test_dataset.py, tests/test_whoweave_consistency.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:190 `AdaptivePersonSceneInteraction` | main | tests/test_whoweave_consistency.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:193 `AdaptivePersonSceneInteraction.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:212 `AdaptivePersonSceneInteraction._init_selection` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:216 `AdaptivePersonSceneInteraction.candidate_images` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:220 `AdaptivePersonSceneInteraction.condition_views` | main | tests/test_whoweave_consistency.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:224 `AdaptivePersonSceneInteraction.selection` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:238 `AdaptivePersonSceneInteraction.selection.add_position` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:244 `AdaptivePersonSceneInteraction.context` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:271 `AdaptivePersonSceneInteraction.context.attend` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:297 `AdaptivePersonSceneInteraction.mix` | main | tests/test_whoweave_results.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:327 `AdaptivePersonSceneInteraction.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:346 `AdaptivePersonSceneInteraction.diagnostics` | main | tests/test_dataset.py, tests/test_whoweave_consistency.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:354 `PersonEvidencePooling` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:357 `PersonEvidencePooling.maximum` | main | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:364 `PersonEvidencePooling.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:380 `rho_input_layer` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:402 `DirectFusion` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:407 `DirectFusion.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:420 `DirectFusion.image_features` | main | tests/test_dataset.py, tests/test_sigir.py, tests/test_whoweave_consistency.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:426 `DirectFusion.inputs` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_results.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_evaluation_statistics.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:432 `DirectFusion.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:441 `IdentityBoundReranker` | main | tests/test_whoweave_consistency.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:444 `IdentityBoundReranker.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:453 `IdentityBoundReranker.make_person_encoder` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:462 `IdentityBoundReranker.make_scene_interaction` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:466 `IdentityBoundReranker.make_fusion` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:470 `IdentityBoundReranker.make_pair_reader` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:474 `IdentityBoundReranker.make_person_pooling` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:478 `IdentityBoundReranker.condition_views` | main | tests/test_whoweave_consistency.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:482 `IdentityBoundReranker.make_normalization_context` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:486 `IdentityBoundReranker.make_normalization_pair_reader` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/model.py:491 `IdentityBoundReranker.normalization_probe` | main | tests/test_whoweave_pass4.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:505 `IdentityBoundReranker.parameter_groups` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:526 `IdentityBoundReranker.features` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_sigir.py, tests/test_naming_contracts.py, tests/test_whoweave_protocol.py, tests/test_whoweave_config.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:631 `IdentityBoundReranker.forward` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/model.py:646 `IdentityBoundReranker.pool_person_features` | main | tests/test_sigir.py, tests/test_whoweave_reader.py |  |
| module | src/rcr/whoweave/rerank/probes.py | registered ablation or probe |  |  |
| declaration | src/rcr/whoweave/rerank/probes.py:21 `component_probe_inputs` | registered ablation or probe | tests/test_evaluation_statistics.py |  |
| declaration | src/rcr/whoweave/rerank/probes.py:52 `main_component_probes` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/probes.py:73 `pooling_population` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/probes.py:91 `paired_probe_summary` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/probes.py:102 `membership_swap_probe` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/probes.py:147 `collision_proxy` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/probes.py:201 `gate_probe` | registered ablation or probe | tests/test_whoweave_pass4.py |  |
| declaration | src/rcr/whoweave/rerank/probes.py:239 `reassignment_probe` | registered ablation or probe | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/rerank/provenance.py | main |  |  |
| declaration | src/rcr/whoweave/rerank/provenance.py:22 `evidence_fingerprint` | main | tests/test_whoweave_results.py, tests/test_whoweave.py |  |
| artifact reference | src/rcr/whoweave/rerank/provenance.py:38 `gallery-geometry.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/rerank/results.py | main |  |  |
| declaration | src/rcr/whoweave/rerank/results.py:56 `metric_values` | main | tests/test_whoweave_results.py, tests/test_evaluation_statistics.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:97 `seed_statistics` | main | tests/test_whoweave_results.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:112 `comparison_config` | main | tests/test_whoweave_results.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:121 `evaluation_manifest` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/results.py:157 `selection_tables` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/results.py:167 `_npz_bytes` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/results.py:173 `write_bundle` | main | tests/test_whoweave_results.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:220 `fit_seed_directory` | main | tests/test_whoweave_results.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:227 `_load_group` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/results.py:343 `_validate_query` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/results.py:370 `_aligned` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:384 `paired_comparison` | main | tests/test_evaluation_statistics.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:417 `paired_delta` | main | tests/test_whoweave_results.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:422 `_compatible` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/results.py:450 `_same_pipeline` | main | indirect integration; no direct symbol reference |  |
| declaration | src/rcr/whoweave/rerank/results.py:459 `aggregate_results` | main | tests/test_whoweave_results.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_evaluation_statistics.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:643 `_format` | main | tests/test_naming_contracts.py, tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/results.py:647 `_write_summary` | main | indirect integration; no direct symbol reference |  |
| artifact reference | src/rcr/whoweave/rerank/results.py:178 `f'{prefix}metrics.json'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:181 `f'{prefix}per-query.npz'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:189 `f'{prefix}manifest.json'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:160 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:178 `metrics.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:181 `per-query.npz` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:189 `manifest.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:233 `seed-*/manifest.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:772 `summary.md` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:773 `summary.csv` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:775 `summary.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/results.py:632 `**/seed-*/manifest.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| module | src/rcr/whoweave/rerank/subset.py | main |  |  |
| declaration | src/rcr/whoweave/rerank/subset.py:25 `subset_run` | main | indirect integration; no direct symbol reference |  |
| module | src/rcr/whoweave/rerank/train.py | main |  |  |
| declaration | src/rcr/whoweave/rerank/train.py:55 `_device` | main | tests/test_whoweave.py |  |
| declaration | src/rcr/whoweave/rerank/train.py:63 `reranker_config_digest` | main | tests/test_naming_contracts.py |  |
| declaration | src/rcr/whoweave/rerank/train.py:70 `StreamingMoments` | main | tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/train.py:73 `StreamingMoments.__init__` | main | tests/test_coarse.py, tests/test_naming_contracts.py, tests/test_tracking.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/train.py:77 `StreamingMoments.update` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_whoweave_protocol.py, tests/test_tracking.py, tests/test_whoweave_consistency.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py, tests/test_whoweave_campaign.py |  |
| declaration | src/rcr/whoweave/rerank/train.py:95 `StreamingMoments.finish` | main | tests/test_coarse.py, tests/test_dataset.py, tests/test_tracking.py, tests/test_review_bundle.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/train.py:114 `fit_normalization_moments` | main | tests/test_sigir.py, tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave.py, tests/test_whoweave_pass2.py, tests/test_whoweave_reader.py |  |
| declaration | src/rcr/whoweave/rerank/train.py:175 `fit_reranker` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py, tests/test_whoweave_pass4.py, tests/test_whoweave_pass2.py |  |
| declaration | src/rcr/whoweave/rerank/train.py:395 `fit_normalization_phase` | main | tests/test_whoweave_protocol.py, tests/test_whoweave_pass3.py |  |
| declaration | src/rcr/whoweave/rerank/train.py:437 `train_reranker` | main | tests/test_whoweave_pass3.py, tests/test_whoweave.py |  |
| artifact reference | src/rcr/whoweave/rerank/train.py:233 `f'epoch-{first}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:481 `config.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:506 `f'seed-{seed}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:507 `last.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:508 `selection.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:233 `.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:248 `history.json` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:426 `f'candidate-bank-seed-{pipeline_seed(cfg)}-train.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:509 `epoch-*.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:240 `f'epoch-{best['epoch']}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:379 `f'epoch-{epoch + 1}.pt'` | main | producer/consumer at anchor | input or output; includes temporary files |
| artifact reference | src/rcr/whoweave/rerank/train.py:426 `-train.pt` | main | producer/consumer at anchor | input or output; includes temporary files |
| config science | schema | main | strict resolver + integration |  |
| config science | pipeline.seeds | main | strict resolver + integration |  |
| config science | method | main | strict resolver + integration |  |
| config science | detector.model | main | strict resolver + integration |  |
| config science | detector.image_size | main | strict resolver + integration |  |
| config science | detector.body_threshold | main | strict resolver + integration |  |
| config science | detector.head_threshold | main | strict resolver + integration |  |
| config science | detector.body_iou | main | strict resolver + integration |  |
| config science | detector.head_iou | main | strict resolver + integration |  |
| config science | detector.head_inside | main | strict resolver + integration |  |
| config science | image_encoder.model | main | strict resolver + integration |  |
| config science | image_encoder.revision | main | strict resolver + integration |  |
| config science | image_encoder.input_size | main | strict resolver + integration |  |
| config science | cache.image_storage_dtype | main | strict resolver + integration |  |
| config science | cache.splits | main | strict resolver + integration |  |
| config science | cache.crop_batch_size | main | strict resolver + integration |  |
| config science | cache.image_batch_size | main | strict resolver + integration |  |
| config science | cache.text_batch_size | main | strict resolver + integration |  |
| config science | supervision.head_iou_threshold | main | strict resolver + integration |  |
| config science | supervision.unmatched_score_offset | main | strict resolver + integration |  |
| config science | coarse.scoring.shortlist_size | main | strict resolver + integration |  |
| config science | coarse.scoring.initial_weights | main | strict resolver + integration |  |
| config science | coarse.train.identity.epochs | main | strict resolver + integration |  |
| config science | coarse.train.identity.validation_epochs | main | strict resolver + integration |  |
| config science | coarse.train.identity.lr | main | strict resolver + integration |  |
| config science | coarse.train.identity.temperature | main | strict resolver + integration |  |
| config science | coarse.train.identity.weight_decay | main | strict resolver + integration |  |
| config science | coarse.train.identity.max_identities_per_step | main | strict resolver + integration |  |
| config science | coarse.train.identity.crops_per_identity | main | strict resolver + integration |  |
| config science | coarse.validation.enabled | main | strict resolver + integration |  |
| config science | coarse.validation.selection | main | strict resolver + integration |  |
| config science | grounding.num_folds | main | strict resolver + integration |  |
| config science | grounding.epochs | main | strict resolver + integration |  |
| config science | grounding.validation_epochs | main | strict resolver + integration |  |
| config science | grounding.selection | main | strict resolver + integration |  |
| config science | grounding.batch_size | main | strict resolver + integration |  |
| config science | grounding.lr | main | strict resolver + integration |  |
| config science | grounding.weight_decay | main | strict resolver + integration |  |
| config science | grounding.matching_weight_decay | main | strict resolver + integration |  |
| config science | grounding.matching_rank | main | strict resolver + integration |  |
| config science | grounding.matching_logit_scale | main | strict resolver + integration |  |
| config science | grounding.matching_dropout | main | strict resolver + integration |  |
| config science | grounding.geometry_dropout | main | strict resolver + integration |  |
| config science | evidence.candidate_bank.train_gallery_partitions | main | strict resolver + integration |  |
| config science | evidence.candidate_bank.query_chunk_size | main | strict resolver + integration |  |
| config science | evidence.candidate_bank.reference_capacity | main | strict resolver + integration |  |
| config science | evidence.candidate_bank.text_batch_size | main | strict resolver + integration |  |
| config science | evidence.condition_sentences.batch_size | main | strict resolver + integration |  |
| config science | evidence.scene_tokens.basis_source | main | strict resolver + integration |  |
| config science | evidence.scene_tokens.jpeg_quality | main | strict resolver + integration |  |
| config science | evidence.scene_tokens.batch_size | main | strict resolver + integration |  |
| config science | evidence.scene_tokens.projection_batch_size | main | strict resolver + integration |  |
| config science | evidence.scene_tokens.image_sampling_draws | main | strict resolver + integration |  |
| config science | evidence.scene_tokens.max_sampled_patches | main | strict resolver + integration |  |
| config science | evidence.scene_tokens.max_crop_images | main | strict resolver + integration |  |
| config science | evidence.scene_tokens.max_sampled_crops | main | strict resolver + integration |  |
| config science | rerank.model.person_evidence_dim | main | strict resolver + integration |  |
| config science | rerank.model.person_hidden_dim | main | strict resolver + integration |  |
| config science | rerank.model.fusion_hidden_dim | main | strict resolver + integration |  |
| config science | rerank.model.condition_reader_rank | main | strict resolver + integration |  |
| config science | rerank.model.apsi.grid_size | main | strict resolver + integration |  |
| config science | rerank.model.apsi.appearance_rank | main | strict resolver + integration |  |
| config science | rerank.model.apsi.initial_position_decay | main | strict resolver + integration |  |
| config science | rerank.model.apsi.initial_text_scale | main | strict resolver + integration |  |
| config science | rerank.model.apsi.initial_crop_share | main | strict resolver + integration |  |
| config science | rerank.train.epochs | main | strict resolver + integration |  |
| config science | rerank.train.validation_epochs | main | strict resolver + integration |  |
| config science | rerank.train.selection | main | strict resolver + integration |  |
| config science | rerank.train.batch_size | main | strict resolver + integration |  |
| config science | rerank.train.lr | main | strict resolver + integration |  |
| config science | rerank.train.condition_reader_lr | main | strict resolver + integration |  |
| config science | rerank.train.weight_decay | main | strict resolver + integration |  |
| config science | rerank.train.normalization_batch_size | main | strict resolver + integration |  |
| config science | rerank.evaluate.batch_size | main | strict resolver + integration |  |
| config science | rerank.evaluate.diagnostics | main | strict resolver + integration |  |
| config science | ablation | main | strict resolver + integration |  |
| config science | architecture.token_length | main | strict resolver + integration |  |
| config science | architecture.scene_basis_rank | main | strict resolver + integration |  |
| config science | role_reader.epochs | main | strict resolver + integration |  |
| config science | role_reader.batch_size | main | strict resolver + integration |  |
| config science | role_reader.lr | main | strict resolver + integration |  |
| config science | role_reader.weight_decay | main | strict resolver + integration |  |
| config science | role_reader.rank | main | strict resolver + integration |  |
| config runtime | pipeline.seed | main | strict resolver + integration |  |
| config runtime | pipeline.output_root | main | strict resolver + integration |  |
| config runtime | pipeline.results_root | main | strict resolver + integration |  |
| config runtime | split | main | strict resolver + integration |  |
| config runtime | data.final_dir | main | strict resolver + integration |  |
| config runtime | data.image_root | main | strict resolver + integration |  |
| config runtime | data.detection_cache | main | strict resolver + integration |  |
| config runtime | data.crop_cache | main | strict resolver + integration |  |
| config runtime | data.image_feature_cache | main | strict resolver + integration |  |
| config runtime | data.pooled_text_cache | main | strict resolver + integration |  |
| config runtime | supervision.cache_path | main | strict resolver + integration |  |
| config runtime | coarse.checkpointing.interval_steps | main | strict resolver + integration |  |
| config runtime | wandb.enabled | main | strict resolver + integration |  |
| config runtime | wandb.project | main | strict resolver + integration |  |
| config runtime | wandb.group | main | strict resolver + integration |  |
| config runtime | wandb.mode | main | strict resolver + integration |  |
| config runtime | wandb.log_every_steps | main | strict resolver + integration |  |
| config runtime | runtime.environment_lock | main | strict resolver + integration |  |
| config runtime | runtime.device | main | strict resolver + integration |  |
| config runtime | runtime.deterministic | main | strict resolver + integration |  |
| config runtime | runtime.hf_home | main | strict resolver + integration |  |
| config runtime | runtime.shared_features_read_only | main | strict resolver + integration |  |
| config runtime | grounding.device | main | strict resolver + integration |  |
| config runtime | grounding.threads | main | strict resolver + integration |  |
| config runtime | grounding.predict_splits | main | strict resolver + integration |  |
| config runtime | evidence.splits | main | strict resolver + integration |  |
| config runtime | evidence.allow_test | main | strict resolver + integration |  |
| config runtime | evidence.threads | main | strict resolver + integration |  |
| config runtime | evidence.scene_tokens.prepared_image_dir | main | strict resolver + integration |  |
| config runtime | evidence.comparison.crop_vectors_path | main | strict resolver + integration |  |
| config runtime | evidence.comparison.detection_patch_boxes_path | main | strict resolver + integration |  |
| config runtime | rerank.evaluate.split | main | strict resolver + integration |  |
| config runtime | rerank.evaluate.checkpoints | main | strict resolver + integration |  |
| config runtime | rerank.evaluate.reference_npz | main | strict resolver + integration |  |
| config runtime | rerank.evaluate.allow_test | main | strict resolver + integration |  |
| config runtime | cache.crop_sources | main | strict resolver + integration |  |
| derived config | text_encoder | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | pipeline.seed | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | grounding.predictions_path | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | grounding.token_length | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | coarse.output_dir | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | coarse.checkpoint | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.candidate_bank.top_k | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.coarse_checkpoint_template | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.candidate_bank_dir | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.crop_vectors_path | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.condition_sentences_path | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.condition_sentence_index_path | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.scene_tokens_path | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.detection_patch_boxes_path | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.scene_tokens.basis_rank | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.scene_tokens.image_size | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.scene_tokens.native_grid_size | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.scene_tokens.patch_size | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | evidence.condition_sentences.token_length | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | rerank.model.apsi.basis_rank | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
| derived config | rerank.output_dir | main | common/config.py:_expand; common/protocol.py:seed_config | not a scientific toggle |
