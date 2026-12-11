# Experiment results

This folder preserves the evidence behind the final architecture. Each entry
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
commit `ca89b63` (`scripts/experiments/`).

## Protocol

- Metrics are percentages. Full mAP covers the complete gallery: the Top-500
  plus the coarse tail.
- Δ is a paired difference with a 95% bootstrap CI over albums (8,000 draws).
- Model selection used TRAIN album cross-fit (5 folds, 2 stage-1 seeds) only.
- Canonical VAL was read once per locked candidate. TEST has not been read.

## Final architecture: APSI-np (locked 2026-12-11)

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

`src/rcr/rerank` re-implements the reranker for the main pipeline and trains by
epochs (20 epochs of batch 96 ≈ the lab's 1,000 steps). On the same evidence bank
and data snapshot as the lab, VAL gives Full 71.05 / Macro 65.43 (fit seeds
70.93 / 71.10 / 71.11; lab 70.84 / 65.43), Full +0.86 [0.40, 1.50] over the lab's
G-core, bound − moved +4.43. The stage-1 score evaluates to 61.79, as in the lab.

## Ablations of the final architecture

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
