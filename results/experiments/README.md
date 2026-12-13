# Experiment results

This folder preserves historical experiments and architecture comparisons. Each entry
points to the full record, so any number can be traced back to its run.

| File | Contents |
| --- | --- |
| [research_log.md](research_log.md) | Full research log (Vietnamese): every hypothesis, registration, result and decision, E001–E090, in order |
| [report_sigir.md](report_sigir.md) | Consolidated report of the G-core architecture and its ablations |
| [apsi_design.md](apsi_design.md) | Design and pre-registered hypotheses of the APSI operator |
| [ledger.jsonl](ledger.jsonl) | Machine-readable event ledger (one JSON object per result or decision) |
| [specs/](specs) | Arm specifications (`r*.json`, `v*.json`) of the experiment lab |
| [outputs/](outputs) | Result files: `outputs/<file>` (local), `outputs/gpu1/…`, `outputs/gpu3/…` (from the two GPU servers) |

The experiment code that produced these files was removed from the working tree
when the final architecture moved into `src/`. It remains in git history at
commit `ca89b63` (`scripts/experiments/`). Historical files that are absent from this checkout
are kept as code references in the log; available specifications and outputs
are linked to their archived locations.

## Protocol

- Metrics are percentages. Full mAP covers the complete gallery: the Top-500
  plus the coarse tail.
- Δ is a paired difference with a 95% bootstrap CI over albums (8,000 draws).
- Model selection used TRAIN album cross-fit (5 folds, 2 stage-1 seeds) only.
- In the archived architecture experiments below, canonical VAL was read once
  per locked candidate and TEST had not been read. The current-data TEST run is
  recorded in the next section.

## Previous architecture (selector coarse grounding)

The dataset snapshot is `samples.jsonl` MD5
`0cbfa66ce9835ecb71021169ba24aef3`. The run used one RTX 4060 (8 GB).
Both coarse seeds (0 and 21) were trained and used in every stage-2 score. At
the user's request, **only reranker fit seed 0** was trained; the reported
stage-2 score is averaged over the two coarse seeds, not over fit seeds 0/7/21.
The locked model and hyperparameters were unchanged. VAL was evaluated for
seed 0 at 2026-12-12 06:59 UTC. TEST was evaluated once, after VAL, at
2026-12-12 07:19 UTC. The seed-0 checkpoint's TRAIN evidence fingerprint was
identical before and after the full TRAIN/VAL/TEST patch cache build; VAL was
not evaluated again. The original three-fit-seed result remains unmeasured.

Coarse VAL selection finished for both seeds. These are the selected coarse
checkpoint Full mAP values; the S_D rows below use the frozen Top-500 stage-2
bank and the complete-gallery coarse tail.

| Coarse seed | Selected epoch | Selected VAL Full mAP |
| --- | ---: | ---: |
| 0 | 19 | 54.601 |
| 21 | 11 | 53.958 |

### VAL

| Model | Full | Macro | IND | GROUP | DUAL | REL | Same-ID AP | ID-R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S_D, mean of coarse seeds 0/21 | 61.153 | 55.365 | 64.289 | 56.293 | 49.647 | 51.232 | 70.268 | 82.796 |
| APSI, fit seed 0 | **71.203** | **65.052** | 74.608 | 64.059 | 64.584 | 56.956 | 79.859 | 86.381 |

### TEST

TEST was evaluated once for this previous architecture (2026-12-12 07:19 UTC).
At the owner's decision (2026-12-13), its metrics and per-query outputs were
removed from the repository and from `runs/`; a path/size/SHA-256 record of the
deleted files is kept outside the repository. The exposure itself is recorded
in `docs/whoweave_test_history.md` and must be disclosed; no TEST number from
this run may be used for any decision or reported as a result.

| Diagnostic, Full AP points | VAL |
| --- | ---: |
| APSI minus S_D | +10.050 [7.529, 11.673] |
| Bound minus moved | +4.114 [3.109, 5.318] |
| Bound minus swapped | +0.223 [−0.068, 0.605] |

Learned grounding used out-of-fold TRAIN predictions. Exact-set accuracy is
shown beside the old-data research reference (which is not a target for this
run):

| TRAIN grounding cohort | Current data | Old-data reference |
| --- | ---: | ---: |
| Overall, n=5,375 | 83.20 | 83.10 |
| IND, size 1, n=3,340 | 87.63 | 87.50 |
| DUAL, size 1, n=724 | 87.02 | 87.70 |
| REL, size 1, n=864 | 88.08 | 88.00 |
| GROUP, size 2–3, n=374 | 39.04 | 37.70 |

The scene cache was rebuilt on the GPU from the current originals: 30,552
gallery global features and 6,826 query ROI shards were validated, with zero
missing gallery shards and a matching detection-cache ID. The crop cache was
extended to the 7,739 missing TEST gallery images; all 30,552 gallery images
then had crops, and the retained old vectors matched bitwise. Both coarse
seeds' TRAIN/VAL/TEST banks have Top-500 rows for 4,893 / 1,799 / 2,307
queries. All 30,482 distinct candidate images have APSI patches (100%
coverage, finite vectors). The 7,840 newly needed JPEG-95 letterboxed images
were checked by MD5 after transfer.

Approximate GPU stage times: scene 16 min; coarse seed 0 and 21, 47 min each;
grounding 24 min; crop extension 17 min; bank 7 min; TRAIN/VAL patch cache
5 min 48 s; reranker seed 0 fit 9 min 34 s (20 epochs); VAL evaluation 42 s;
full patch cache 9 min 25 s; TEST evaluation 62 s. Transfer and staging
time is separate. Only one GPU job and one reranker fit seed ran at a time.

The commands used the then-locked `configs/proposed.yaml` (now renamed
to `configs/whoweave.yaml`) with these run-control
overrides (the seed-list override implements the user's one-fit-seed scope):

```text
data.image_root=/workspace/rcr-originals
evidence.apsi_cache.image_dir=/workspace/rcr-inputs/lb256
evidence.allow_test=true
evidence.splits=[train,val,test]
grounding.predict_splits=[val,test]
rerank.evaluate.allow_test=true
rerank.train.seeds=[0]
wandb.mode=offline
```

The first patch build and fit used the default TRAIN/VAL evidence split; the
full patch build added TEST candidates before the single TEST evaluation.
`rerank.train.seeds=[0]` was used only for the reranker commands, and the
coarse seed list stayed `[0,21]`. The copied local artifacts are under
`runs/proposed/stage2/apsi/` (`val-metrics.json` and `val-per-query.npz`; the
TEST outputs were deleted, see above), `checkpoints/coarse/seed-{0,21}/selected.yaml` and
`runs/proposed/stage2/grounding/membership-report.json`.

## Coarse grounding unified with SetMembership (2026-12-12)

Verified on one RTX 4060, **VAL only**, with coarse seeds 0/21 and reranker fit
seed 0. The data snapshot matches the previous architecture above:
`samples.jsonl` MD5 `0cbfa66ce9835ecb71021169ba24aef3`.

| Stage-2 VAL | Full | Macro | IND | GROUP | DUAL | REL | Same-ID AP | ID-R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared SetMembership coarse | 71.204 | 65.057 | 74.606 | 64.149 | 64.519 | 56.953 | 79.863 | 86.354 |
| Previous selector coarse | 71.203 | 65.052 | 74.608 | 64.059 | 64.584 | 56.956 | 79.859 | 86.381 |

Paired album bootstrap (5,000 draws): ΔFull **+0.001**, 95% CI
**[−0.027, +0.046]**. Of 1,799 queries, 177 changed (101 up, 76 down).
Moved Full was 67.079 vs 67.089; swapped Full was 70.997 vs 70.981.
Bank S_D VAL Full was 61.153, identical between architectures.

| Standalone coarse VAL Full | Seed 0 | Seed 21 | Selection |
| --- | ---: | ---: | --- |
| Shared SetMembership | 61.68 | 61.72 | Single calibrated checkpoint validated once |
| Previous selector | 54.601 | 53.958 | Best of scheduled VAL epochs |

Coarse and stage 2 now share the same membership file, model/weights and set
decoding: TRAIN uses five album folds out of fold, VAL/TEST use the full-TRAIN
model. Checkpoints record `membership_sha256` and refuse another file.
The end-to-end score is nearly unchanged because the previous stage-2 bank
already substituted SetMembership sets; only A4 eligibility/confidence changed
for a few queries. **TEST was not run for the final architecture.** These
measurements do not replace the [pending final unified run](../whoweave/README.md).

## Archived architecture: APSI-np (locked 2026-12-11)

G-core with the person body-condition channel replaced by the APSI operator
(grid 8×8, basis R = 128, locality prior 1.0, no person-appearance term).
VAL is fitted on all of TRAIN with fit seeds 0/7/21; scores are averaged.

| canonical VAL | Full | Macro | IND | GROUP | DUAL | REL | Same-ID AP | ID-R@1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D+A4 (stage 1, same bank) | 61.18 | 54.03 | 65.08 | 51.19 | 48.51 | 51.35 | – | 82.05 |
| G-core | 70.19 | 64.75 | 73.20 | 63.32 | 64.47 | 58.00 | 79.74 | 85.28 |
| **APSI-np** | **70.84** | **65.43** | 73.86 | 63.00 | **66.44** | 58.43 | 80.61 | 84.61 |
| Δ APSI-np − G-core | **+0.65 [0.13, 1.20]** | +0.68 | +0.65 [−0.03, 1.36] | −0.31 | **+1.97 [0.73, 4.45]** | +0.43 | **+0.87 [0.57, 1.23]** | −0.67 |

- Full mAP per fit seed: 70.84 / 70.70 / 70.98.
- Binding on VAL: moving the condition evidence to another person lowers Full by
  4.55 [3.39, 6.00]; DUAL falls from 66.44 to 54.73.
- TRAIN (3 fit seeds): Full +0.63 [0.30, 0.94] over G-core.
- Record: research log §13 and §17; `outputs/gpu3/e017x/v5a.out.json`.

## Reproduction in the repository (stage 2)

`src/rcr/whoweave/rerank` re-implements the reranker for the main pipeline and trains by
epochs (20 epochs of batch 96 ≈ the lab's 1,000 steps). On the same evidence bank
and data snapshot as the lab, VAL gives Full 71.05 / Macro 65.43 (fit seeds
70.93 / 71.10 / 71.11; lab 70.84 / 65.43), Full +0.86 [0.40, 1.50] over the lab's
G-core, bound − moved +4.43. The stage-1 score evaluates to 61.79, as in the lab.

## Ablations of the archived architecture

**G-core components** (one component removed per arm; research log, final G-core
section; report §5):

| arm | TRAIN ΔFull | VAL Full | VAL Macro | VAL DUAL | VAL REL | VAL bound − moved |
| --- | --- | --- | --- | --- | --- | --- |
| G-core | – | 70.19 | 64.75 | 64.47 | 58.00 | +4.00 |
| sentence vector instead of Subject views (SGTS) | −0.10 | 69.93 | 64.24 | 59.79 | 60.52 | +3.69 |
| no reader residual (rank 0) | −1.34 | 67.82 | 61.20 | 58.86 | 54.85 | +3.67 |
| mean pooling only (no max over people) | −0.38 | 69.12 | 62.85 | 58.99 | 56.81 | +3.01 |
| no D image scores in ρ | −1.44 | 69.28 | 64.20 | 63.40 | 57.26 | +5.61 |
| binding destroyed (condition from another person) | −0.90 | 68.23 | 61.56 | 57.13 | 56.55 | −0.24 |

**APSI** (TRAIN cross-fit, seed 0, against APSI-np 71.78 unless noted):

| arm | TRAIN Full | Δ | Reading |
| --- | --- | --- | --- |
| scene tokens of another image | 71.08 | **−0.70 [−1.16, −0.20]** | the gain needs the candidate's own scene |
| context as a separate φ input (no convex mixture) | 71.85 (vs G-core) | +0.07 vs G-core; DUAL role probe −4.0 | the mixture keeps role binding; the channel breaks it |
| person-appearance term in token selection (A8gl) | ≈71.06 | ≈ −0.72 | text and position are enough; appearance corrupts the gate |
| evidence-strength term fixed to 0 (κ = 0) | 71.56 | −0.22 [−0.46, 0.03] | minor contribution |
| image-level scene score in ρ (S-rho-raw) | VAL 70.50 | VAL vs APSI-np: DUAL −2.35, GROUP +1.64 | the two context routes help different cases |

## Diagnostics used in the paper

| ID | Question | Result |
| --- | --- | --- |
| E066 | Where is AP lost? | Wrong-identity negatives about 9.9 AP, right-identity wrong-condition about 9.0; Top-500 recall ceiling 97.7 |
| E081 | Is query-side membership the bottleneck? | Oracle membership adds only +1.3 Full |
| E085 | Is the reranker under-trained? | 2000 instead of 1000 steps: Full −2.64 (overfits) |
| E087/E090 | Does retrieval use binding? | AP lost when binding is destroyed: G-core 2.87, APSI-np 3.43 (seed 0); binding-mediated gain mainly in IND |
| E089 | Can the frozen backbone read roles when they are marked? | No: REL AUC 0.885 → 0.806 with role marks; role sensitivity 0.45 |

## Rejected directions (same protocol)

Learned token attribution (E044/E045), SubjectGrounding for every Subject
(E040), shared text–person alignment (E053), person-anchored global views
(E048/E049), pair-union crops (E031), relation factors (E024–E030), soft set
membership (E081/E084), condition-aware identity (E082/E084), identity
pseudo-relevance feedback (E083), binding-gated scene evidence (E088). Numbers
and interpretations are in the research log under each ID.
