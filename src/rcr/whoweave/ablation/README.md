# Reranker ablations

[The matrix](../../../../configs/sigir_matrix.json) registers the final study.
[Run instructions](../../../../docs/sigir_matrix.md) and the
[control definitions](../../../../docs/whoweave_controls.md) cover its
three-seed queue, fixed-checkpoint diagnostics and reporting.

`ablation: null` selects WhoWeave. A single registered name resolves the
scorer and its evidence class. `TRAINED_METHODS` includes the separate
`image-level-fusion` baseline. The exploratory `ablation all` driver uses
`ABLATION_REGISTRY`, while `ablation priority` uses the study rerankers.
Both commands stop on VAL. Only the locked matrix can authorize arm TEST.

`views.py` changes the frozen condition table before fitting TRAIN moments.
A1 and B3 broadcast the sentence. A3 replays the selected fold snapshots
on TRAIN and the outer reader elsewhere, checks the stored anchored views
with absolute tolerance 1e-5, and returns the normalized roles. A4 substitutes
outer-reader anchored views on TRAIN. Changed-text calls use the same policy.
A1, A3 and A4 instantiate the main scorer. B3 instantiates B1. All architecture
replacements preserve shared draws through `shared_initialization.py`.

The matrix omits `image-sentence-context`, `reassigned-conditions`,
`next-candidate-scene`, `separate-scene-channel`, `with-appearance-affinity`,
`subject-nonempty-pooling` and `fixed-crop-share`. They remain available
for separate experiments. The fixed after-APSI row reassignment in the
study uses selected weights without fitting a reassignment model.
