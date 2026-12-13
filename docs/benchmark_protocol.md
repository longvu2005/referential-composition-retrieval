# RCR benchmark protocol

Inference receives reference pixels, public selection/condition text and Subject
slots. Evaluator labels (identity IDs, GT heads, target, positives, case) are
excluded from scoring interfaces. See the [TEST boundary](whoweave_test_boundary.md).

Each query ranks its complete split gallery, excluding the reference. Every
eligible image occurs once. Gallery order breaks initial ties; original S_init
shortlist order breaks base and reranker ties. The tail retains S_init order.
Partial Hungarian matching with private NULLs and a strict cosine >0.30 belongs
to S_base. The reranker pools all people softly; it guarantees no distinct-person
assignment. No BHC term or fitted calibration is used.

ID positives contain every required identity. Full positives satisfy the full
reviewed query and must be a subset of ID positives. Projection to the query
split happens in memory; stored annotations are never rewritten.

| Quantity | Definition / implementation |
| --- | --- |
| Full-mAP | Mean query AP on complete gallery, complete Full-positive denominator; `evaluation/metrics.py:average_precision` and packed `masked_average_precision` |
| Macro Full-mAP | Equal mean of INDIVIDUAL, GROUP, DUAL, RELATIONAL mAP; all four required for reported Macro inference |
| Per-type mAP | Full AP mean within each of the four types, with n |
| ID-R@1 | At least one ID positive at rank 1 |
| CandidateRecall@500 | Fraction of all Full positives in the original S_init first 500 |
| success@500 | At least one Full positive in those 500; distinct from fraction retained |
| ID-filtered Full-mAP | Keep ID positives from both head and tail in ranking order, then AP against all Full positives |
| ID-negative subset | Queries with at least one ID-positive/Full-negative image; Full-mAP and n. Includes semantic errors beyond binding |
| TRAIN usable lists | Both positive and negative in shortlist; report usable fraction and counts skipped for either missing side in bank metadata |

Saved per-query vectors use fractions; displayed tables use percentage points.
Missing cases are absent, never zeros. Tiny fixtures may select on available-case
means for testing the unchanged selection code; official cohorts must cover all
four cases. No reporting change alters a training selection rule.

Grounding fits TRAIN full + five connected-album OOF folds for 15 epochs, selects
5/10/15 by aligned-subject mean F1 (each Subject has at least one aligned detection),
and applies the same selected epoch to OOF. This is not full-ID coverage.
Coarse completes 10 sampling epochs and selects 3/7/10 lexicographically by
CandidateRecall@500, base Full-mAP, earlier epoch. Ownership/basis/moments fit TRAIN
only. Reranker completes 20 epochs and selects 5/10/15/20 by mean Full and Macro
Full-mAP, earlier epoch on an unrounded tie. All seeds 0,7,21 are independent
complete pipelines. The [method](whoweave_method.md) defines losses and fallbacks.

Report every learned seed and mean ± sample SD (`ddof=1`). A deterministic
baseline has one actual run and no invented training SD or cloned seeds.
For paired inference, join exact sample IDs and verify cases, gallery/data
snapshot and connected album components. Compute per-query AP differences,
average across the three paired fit seeds, then sample album components with
replacement 8,000 times using NumPy RNG seed 94. Every draw keeps every query in
each sampled component and its multiplicity. Full and each type are recomputed
on that draw. Macro is the equal mean of the four draw-specific type mAPs;
draws missing a type are excluded only from Macro. Report valid/invalid counts,
excluded fraction and cluster count (including zero valid draws). CI endpoints
are 2.5/97.5 percentiles, never averages of CI endpoints. Implementation:
`evaluation/statistics.py:album_bootstrap`; independent expanded-query reference:
`tests/test_evaluation_statistics.py`. Cluster CIs condition on the fitted seeds;
training SD measures a different source of variability. Few clusters, many
invalid draws or small affected populations limit inference.

Ablation Δ = variant − main; fixed-checkpoint probe Δ = main − perturbed. A CI
containing zero is not evidence of equivalence. The equivalence margin remains
an owner decision before seeing real VAL. See [pre-registration](whoweave_preregistration.yaml).

The reusable audit command accepts TRAIN/VAL only. It checks structure,
TRAIN/VAL identity disjointness, Full ⊆ ID and review scope per query; evaluator
tests cover duplicates, self exclusion, ties, tail and denominators. Without
review catalog/decisions, semantic coverage is unknown. Catalog completeness
does not prove every semantic judgment correct. No code infers or edits labels.

TEST requires explicit later permission, driver gate and the complete official
seed × required-method manifest, frozen budgets, checkpoint selections and SHA
closure, before public extension or evaluator labels. No fit or selection runs
in TEST. Neither `all` nor default training/smoke opens real TEST. Disclose both
[prior exposures](whoweave_test_history.md); locks do not restore an unseen holdout.
Historical numbers never enter protocol-v2 official tables. Current result paths
and exports are in the [results guide](whoweave_results.md).
