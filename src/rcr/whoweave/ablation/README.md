# Reranker ablations

`ablation: null` selects the validated WhoWeave main model. Run
`bash scripts/whoweave.bash ablation <name|all>` to train and validate the
23 [registered arms](../../../../configs/sigir_matrix.json). The
[study queue](../../../../docs/sigir_matrix.md) adds diagnostics and locked TEST.
See [controls](../../../../docs/whoweave_controls.md) for each intervention.

Each arm replaces one named component, retaining the rest of the new main.
`shared_initialization.py` preserves the main RNG and matching parameter bytes.
`views.py` supplies shared/unanchored conditions before TRAIN normalization.
The pair and role branches remain unless explicitly removed; old pooling
controls do not imply whole-score slot-swap ties.

Main uses text-only APSI and one scalar beta on the mean of separately
TRAIN-standardized body/head role channels. The role controls are `without-role-term`, `joint-role-coefficient`,
`swap-gradient-role-coefficient` and `non-antisymmetric-role-term`.
H18 uses an explicit `swap=True` loss pass; retrieval detaches beta.
Appendix `with-position-bias` (C2) restores the previous main adjustment,
replacing `without-position-bias` (formerly `without-position-logits`).
Only its APSI component adds position parameters; all shared weights match main.
`without-swap-loss` sets the effective swap weight to zero.
`without-position-reader` removes pair parameters and its score only.

`unary-position` and `sentence-free-position` fit local position artifacts with
the shared five-fold engine, unchanged budgets/selection. `position_controls.py`
is the single dispatch from the main position phase; changed text uses the
replacement reader too. The unary branch reads normalized per-person geometry;
the constant reader reads mention order only. No keyword rule is an arm.

`refit-views` uses a full-TRAIN role refit outside TRAIN while keeping TRAIN OOF.
`without-cross-fitting` (A4) uses it on TRAIN too, replacing the provisional
fold-mean A4. `refit_views.py` fits that shared local artifact once at the main
selected role epoch and routes both ordinary and changed text. Main never fits
it. All local artifacts bind configuration, inputs, source and extension digests
and enter normalization, checkpoint and lock provenance.
