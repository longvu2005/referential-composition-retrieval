# Locked training and evaluator boundaries

The production entry point is `tools/run.py`; Python guards also protect direct
stage functions. `ALLOW_TEST=1` never authorizes fitting. Main TRAIN/VAL works without a
TEST annotation export or TEST split file. Canonical cache splits remain
`[train, val]`; even detection extraction follows these splits.

| Stage | Fit input | Completed budget | VAL selection |
| --- | --- | --- | --- |
| Grounding | TRAIN, five identity-and-album-disjoint OOF fits plus full TRAIN | 15 epochs for full and every fold | Full-model aligned-subject membership F1 at 5/10/15; earliest unrounded tie; every fold predicts at the same selected epoch |
| Identity | TRAIN body/head objective | 10 sampling epochs; actual updates recorded | CandidateRecall@K at 3/7/10, earliest epoch on an unrounded tie |
| Subject reader | Strict TRAIN pairs in five identity/album-disjoint folds | 30 epochs per fold; OOF TRAIN and selected fold-mean public views (F1) | None; E minimizes pair-weighted held-out TRAIN role loss |
| Position reader | Strict verified TRAIN geometry in the same five folds | 40 epochs per fold, then full TRAIN E-epoch inference fit | None; E minimizes pair-weighted held-out TRAIN position loss |
| Role term | Verified TRAIN margins with selected reranker frozen | Two-coefficient post-hoc logistic fit | None |
| Joint basis | TRAIN, same upstream seed | Frozen TRAIN basis with shared sentences | No split-specific refitting |
| Reranker | TRAIN lists containing positive and negative candidates | 20 epochs | Mean of Full-mAP and Macro Full-mAP at 5/10/15/20; earliest unrounded tie |

Seeds 0, 7 and 21 are separate complete pipelines, with no ensemble. Existing
resume checks retain RNG, optimizer, sampler, input signature and batch progress.
`require_training` rejects TEST splits, TEST permission flags and the active TEST
gate before IO. This applies to train, resume, fit, normalization publication and
selection producers. Pure verification of an already locked VAL table cannot
publish a checkpoint or invoke a fit function.

After every required arm has completed TRAIN/VAL, run the separate `lock` stage.
`official_methods()` checks the exact retrieval list in [the SIGIR registration](../configs/sigir_matrix.json).
The [paper queue](sigir_matrix.md) also binds all standalone grounders and VAL bundles. An evaluation subset cannot shrink this list.
A pipeline lock binds the variant, seed, scientific configuration, source,
selected checkpoints, full selection tables, complete full/OOF epoch budgets,
fitted phases and their recursively validated input closure. The official
manifest binds the entire seed × method matrix, environment-lock bytes, runtime,
annotation-file hashes and split/gallery-file hashes. Opaque byte hashing does
not decode annotations. Verification checks the saved locks and every input SHA
before any TEST evidence or evaluator label access; a missing seed/arm is an
error, never a request to train it. SHA reads are deduplicated within one matrix
check; each evaluator-label boundary performs a fresh check. Runtime environment
comparison excludes transient in-process thread/determinism switches; their
stage-specific configurations and actual checkpoint runtimes remain locked.

The main-only seed driver prepares TEST evidence in this order. The
ablation queue instead requires all these artifacts and binds their hashes
before any fit. Its final driver verifies the official manifest, uses the
existing seed-local public feature parent, scores only new arms and writes
diagnostics outside the original bundles. The seed lock alone cannot
authorize an ablation. Verified pairs and oracle membership never enter
the registered TEST workflow.

```text
verify the main-only seed or complete official matrix manifest
  → extend public frozen TEST features if absent
  → predict TEST membership with the locked full grounder
  → build label-free TEST bank, condition sentences and scene projections
  → score with locked same-seed/variant models and TRAIN normalization
  → verify the selected manifest scope again, join evaluator labels, compute metrics
```

TEST public features use frozen pretrained towers and detector, with no learned
parameter, basis, normalization or checkpoint selection update. A
complete compatible public cache can be reused; otherwise the extension lives
under a separate output-root public-feature directory, with a parent-manifest SHA and
checksums for index and shard files. TEST evidence always has separate paths:
`candidate-banks/test/`, and `*-test.pt` / `*-test.json` sentence and scene files.
TRAIN/VAL cache indices, banks, sentences and projections remain immutable. No TEST
labels are written to a candidate bank. The evaluator joins by sample ID and
canonical gallery image ID, validating the complete head and tail.

`json_views.py` scans structural value spans in the immutable combined JSONL
files. Only requested TRAIN/VAL rows are deserialized for supervision. Public
sample decoding allowlists image ID, text and Subject IDs; private nested Subject
values are skipped without deserialization. Head annotations are opened only by
the annotated loader and only requested image records are decoded. Split files
are public routing metadata. No dataset files are rewritten. `scoring_run` and `public_evidence` form the
model boundary: positive masks, case labels, album components, GT identity/boxes
and target IDs cannot enter the scorer. The tensor-cache view also omits the
label-bank container, so labels are absent from both model arguments. TRAIN loss and VAL metrics retain their
separate supervision view. The label-perturbation fixtures deliberately bypass
file provenance for the pure scoring comparison; a separate test confirms that
edited source annotation bytes are rejected by official provenance.

Output namespaces have distinct roots. The defaults are
`runs/official/whoweave-shared-anonymized-v2` and `results/official/whoweave-shared-anonymized-v2`. Other work must use separate roots. The official lock rejects a different namespace or nested run/result
roots.
Copying a metric file does not create a compatible official lock. An oracle
membership diagnostic remains VAL-only and cannot be promoted to an official arm.

See [the queue commands](sigir_matrix.md) for explicit authorization and
the [exposure history](whoweave_test_history.md) before making any
independence claim. The driver rejects a TEST stage without `ALLOW_TEST=1`.
A direct TEST call also requires the matching driver gate and verified lock.

For `seed <s>`, TEST requires that seed's main-only manifest, verified pipeline
closure, immutable campaign source/config/runtime and the driver gate. The
all-method workflow retains its complete matrix manifest. Public TEST source
caches are reused read-only when covered; extensions use a seed-local output
folder and are bound to the seed manifest.
