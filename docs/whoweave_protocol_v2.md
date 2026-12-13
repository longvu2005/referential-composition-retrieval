# Protocol v2 migration and provenance

This document supersedes BHC and first-prefix-normalization descriptions in the
2026-12-12 audit. No historical score is an official result under this protocol.
Scientific defaults are `whoweave-config-4`; output and result roots are
`runs/official/whoweave-v2` and `results/official/whoweave-v2`. The three seeds must start a fresh
chain. Never edit a historical hash or place a dummy calibration file.

| Contract | Previous | Current |
|---|---|---|
| Scientific schema | whoweave-config-3 | whoweave-config-4 |
| Coarse checkpoint / score schema | 4 / 11 | 5 / 12 |
| Frozen evidence | whoweave-frozen-evidence-2 | whoweave-frozen-evidence-4 |
| Fitted phase | whoweave-fitted-phase-1 | whoweave-fitted-phase-2 |
| Reranker checkpoint | whoweave-residual-reranker-5 | whoweave-residual-reranker-7 |
| Reranker evaluation cohort | whoweave-evaluation-3 | whoweave-evaluation-4 |
| Pipeline lock | implicit | whoweave-pipeline-3 |
| Evaluation protocol | rcr-id-full-v1 | rcr-id-full-v2 (metric definitions unchanged) |

The validator rejects BHC keys even in resolved snapshots before projection can
discard them. Remove `coarse.train.calibration`,
`coarse.scoring.confidence_weight/context_weight` and
`rerank.train.normalization_query_limit`. `calibrate-coarse` was removed. A
previous checkpoint/phase/evidence format is rejected, not adapted into main.

| Change | Artifacts to rebuild |
|---|---|
| Grounding padding/empty fixes from pass 1 | All full + OOF grounder fits, selected epoch, memberships; entire downstream chain |
| Remove BHC, select coarse by base | Coarse epoch evaluations, selected checkpoint/config/table, candidate banks; ownership, views, basis, moments, reranker, locks and results |
| Public plurality, shared token eligibility/visibility | Caption text entries if normalized text changes; all condition views, ownership fit, joint basis, patches projected on new basis, moments, reranker, locks/results |
| Full-TRAIN FP64 normalization | Per-arm normalization and reranker fits/checkpoints/selection/locks/results; no identity or grounding refit solely for this change |
| New versions/source digest | All learned/fitted/evidence run artifacts must be newly produced; no manual hash migration |
| Frozen cache reuse | Only when encoder SHA/revision, preprocessing, image/detection IDs, offsets, slot order, masks, coverage and consumed bytes are proven compatible; otherwise rebuild |

The immutable dependency chain is grounding → identity → ownership → scene-basis
→ normalization → reranker. Pretrained constants bind config/weight file SHA.
Ownership binds identity, the same-seed TRAIN bank and TRAIN annotation inputs.
Normalization binds the immutable TRAIN bank and fitted phases recursively; its
signed details hash consumed TRAIN crop/view/patch rows. That content is checked
on load. Hashing a whole extensible view/patch file would incorrectly invalidate
TRAIN when a later split appends rows, so the content signature covers used rows.
Wrong seed, changed upstream bytes, source/config or consumed TRAIN values are
rejected. `calibration.pt` is never produced, loaded, exported or locked.

# Values inherited at the audit boundary

These are provenance categories, not claims of tuning. `unknown` means the
available history does not establish a selection experiment. There is no new
detector or retuning in this pass.

| Value / artifact | Category | Source and status at audit | Owner-level selection evidence |
|---|---|---|---|
| S_init coefficients 0.25, 0.75 | hyperparameter | configs/whoweave.yaml coarse.scoring.initial_weights; inherited canonical recipe | unknown |
| S_base coefficients 0.5, 1, 1, 0.5 | hyperparameter | coarse.scoring.correspondence_weights; inherited canonical recipe | unknown |
| Matching strict >0.30; private NULL | hyperparameter / algorithm | coarse.scoring.assignment_threshold; coarse/matching.py; unchanged | unknown |
| BPJDet head_inside=0.6 | detector hyperparameter | detector.head_inside in canonical YAML; common/bpjdet.py pairs only when intersection area > 0.6 × head area | unknown; do not claim optimized |
| Projection, reader, gate and ownership initial values | initialization | seeded constructors and explicit initial_* YAML values; zero residual output | design history incomplete; unknown selection rationale |
| BPJDet-S-CrowdHuman-head | pretrained | configured detector, weight/cache SHA records | exact original training/selection history unknown here |
| SigLIP 2 Base/16-256 | pretrained | google/siglip2-base-patch16-256 @ 3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab | inherited pinned backbone; no new selection |
| Identity and grounding weights | learned parameters | new same-seed TRAIN/full+OOF checkpoints; VAL-selected epoch | no values from another seed/history imported |
| Nine ownership weights, nuisance head/scale | learned auxiliary parameters | TRAIN, same seed, 150 updates, binding_weight=0.0 | reconstruction described in method; exact historical SGTS fit unknown |
| Scene basis and normalization | fitted statistics | TRAIN bank of same seed; joint patch/crop/text; full-TRAIN moments | historical values are incompatible with protocol v2 |
| SigLIP exp(logit_scale), EOS | pretrained constants | read from pinned local safetensors/config and SHA-bound | not fitted or hand-tuned coefficients |
| Detection/crop/image frozen caches | frozen input cache | formats and source signatures in feature_contracts.md; layout/consumed-byte checks required | original per-file construction run unknown unless its manifest proves it |
| Caption pooled-text cache | frozen input cache | current canonical text keys and pinned native-text policy | old BHC prompt rows are unused; rebuild changed/missing caption keys |
| Condition views, candidate banks, scene tokens | seed-dependent derived cache | rebuild from new same-seed chain; evidence format 3 | old cache bytes cannot be relabeled |
| Device, paths, threads, W&B | runtime | separate resolved runtime manifest; W&B disabled by default | numerical changes still bound; no online opt-in implied |

# VAL replay status and commands

Real replay is **CHƯA CHẠY**. No complete three-seed chain exists at the canonical
`runs/whoweave/seed-*` or new v2 root on this checkout. The historical runs are not
substitutes for matching seed/snapshot/epoch evidence. No real model training,
TEST label read or archive deserialization was performed for this decision.

A reviewer can export historical **VAL-only** outputs at the same epochs using
the archived source and existing frozen inputs (no training), if total CPU cost
is below about 30 minutes. Never use TEST. Export a replay `.pt` plus `.json`
manifest in a new external directory. Then:

```bash
PYTHONPATH=src:. python tools/audit/coarse_selection_replay.py \
  --input /Volumes/T9/whoweave-sigir-work/pass2/val-replay/seed-0.pt \
  --output /Volumes/T9/whoweave-sigir-work/pass2/val-replay/seed-0-comparison.json
```

Repeat for seeds 7 and 21. Input manifest fields are `format:
whoweave-coarse-val-replay-1`, `split: val`, `seed`, `snapshot_sha256`, `sha256`.
The tool verifies VAL and SHA before opening tensor labels. Payload fields are
`split`, `seed`, `correspondence_weights`, `epochs`. Each epoch has `epoch`,
`initial_rankings`, `shortlist_indices`, `correspondence_components`,
`historical_coarse_scores`, `full_gallery_positive_mask`, and optional stored
`reranker_base_scores`. Gallery columns must use the identical signed ID order,
exclude reference relevance, and contain all Full positives. The report includes
old/new chosen epoch, unrounded recall/AP, fixed-epoch head/tail changes and base
agreement if provided. Synthetic tests show the old and new rules can choose
different epochs; no quality-equivalence claim follows.

After explicit authorization for real training, use a new runtime output root:

```bash
PYTHON=.venv-whoweave/bin/python bash scripts/whoweave.bash train
PYTHON=.venv-whoweave/bin/python bash scripts/whoweave.bash val
```

Complete all three seeds, run paired ablations/probes on VAL, decide architecture
with the owner, rebuild dependents if needed, then lock. TEST requires a later
explicit final inference/evaluation authorization; it is not part of this pass.
