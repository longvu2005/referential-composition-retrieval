# Package layout and reachability

The public commands in `tools/run.py` use the packages below. Names omit the
`.py` suffix; each package includes `__init__.py`.

```text
rcr/
  common/
    albums, bpjdet, config, data, detection, geometry, io, runtime, torch_io
  dataset/
    audit, cases, clip_rerank, context_pairs, finalize, gallery, handoff,
    positive_audit, positives, review, selection, text
  evaluation/
    evaluate, metrics, provenance, report, runner
  proposed/
    features/
      build, crops, encoders, scene, store
    coarse/
      calibration, conditions, context, contracts, grounding, identity,
      matching, model, ownership, ranking, retrieve, scores, selection,
      selector, supervision, train, training_run
    grounding/
      model, run
    evidence/
      bank, checks, patch_images, patches, views
    rerank/
      evaluate, evidence, metrics, model, provenance, train
    ablation/
      apsi_channel, binding_moved, image_context, initialization, no_apsi,
      no_image_scores, no_position, person_term, pool_mean, reader_rank0,
      scene_shuffled, sentence_views
```

## Entry points

| Entry point | Reached implementation |
| --- | --- |
| `prepare` | `common.bpjdet.prepare`, `features.build.prepare_encoders` |
| `build-cache` | Detection, crops, scene, token text and pooled text builders |
| `prepare-supervision` | `coarse.supervision` and shared data contracts |
| `train`, `calibrate` | Coarse grounding, identity, selector, TRAIN calibration and VAL selection |
| `retrieve`, `run` | Ownership, matching, D scores, A4 context and full-gallery retrieval |
| `evaluate`, `tools/report.py` | Canonical evaluation, provenance and reporting |
| `train-grounding` | Membership fitting, out-of-fold prediction and MAP decoding |
| `build-evidence`, `export-patch-images` | Banks, Subject views, patches, export and comparisons |
| `train-rerank`, `evaluate-rerank` | Packed evidence, APSI, content provenance, metrics and registered ablations |
| `tools/data/*` | Dataset construction, review, normalization, finalization and audit |

## Shared contracts

`common.albums.album_components` defines connected reference, target and
positive albums for grounding folds, bank partitions, TRAIN calibration and
bootstrap groups. Gallery albums without links remain singleton components.
`common.runtime` applies determinism to coarse and stage-2 workflows.

Evidence construction and canonical evaluation share Full/Same-ID positive
sets and complete, unique gallery validation in `evaluation.evaluate`.
Stage-2 AP uses the FP64 packed reduction in `evaluation.metrics`, preserving
its numerical order. Metrics require Full to be a subset of Same-ID, a complete
coarse tail, matching total-positive counts and unique eligible image indices.
TRAIN banks use partitions without tails, so stage-2 TRAIN evaluation refuses.

Builders retain multi-split banks for patch construction and comparisons, and
write per-split banks for the reranker. Fitting opens TRAIN banks and their
TRAIN label metadata only. `rerank.provenance` hashes the TRAIN slices actually
used; evaluation verifies content while permitting added VAL/TEST slices.

## Model construction

Ablations remain separate modules because the registry exposes one replacement
per name. `ablation.initialization` copies shared initial parameters from the
unchanged main construction; new parameters use a seed-derived RNG stream.
Main-model construction still includes its historical discarded APSI random
draw because removing it would change the validated initialization.

The main golden tensors are unchanged. The `no-apsi`, `image-context`,
`apsi-channel` and `person-term` references were regenerated after initialization
fairness passed. Runtime and archive hashes are recorded in
`tests/data/rerank_golden.json`.

## Validation

Use Python 3.11 or 3.12. The exact CPU reference environment is Python 3.12.2,
`torch==2.5.1` and `torchvision==0.20.1`; see the [run guide](proposed_runs.md)
for environment setup. Tests use exact comparison when the torch version
matches the recorded version; otherwise they use `rtol=1e-5, atol=1e-6` and
print both versions. Transformer-dependent tests may skip when unavailable;
the CUDA check requires explicit opt-in.

```bash
PYTHONPATH=src:. python3 -m pytest -q -p no:cacheprovider tests
python3 -m ruff check src tools tests labelstudio
python3 -m ruff format --check src tools tests labelstudio
git diff --check
```
