# Archived architecture: `siglip2-subject-aligned` (score schema 7)

This directory preserves the production implementation that preceded the
SigLIP 2 D + A4 merge on 2026-12-06, including the uncommitted worktree changes
on top of commit `3c0fc8d`: FAFA identity head and native FDA coarse scores,
SigLIP 2 SubjectGrounding, the FineReasoner context model, the Subject-Bound
and Subject Pointer pilot modules, their configs, tests and tools.

| Path | Contents |
| --- | --- |
| `src/rcr/` | The complete `rcr` package as used by the A–D, Subject-Bound, bound-reader, grounded-context and synchronized-arms harnesses |
| `tests/` | The schema-7 test suite |
| `configs/` | `proposed.yaml`, `person_encoder.yaml`, `calibration.yaml` of schema 7 |
| `tools/`, `methods/` | CLI, FAFA worker (`cache_fafa.py`), GPU diagnostics and Modal tools |
| `requirements/person-encoder.txt`, `download_fafa.py` | FAFA runtime and downloader |
| `docs/` | Method, run, cache and contract guides of schema 7 |

Run historical harnesses in `scripts/experiments/` (or the snapshot stored in
each run directory) with this package first on the path:

```bash
PYTHONPATH=archive/siglip2-subject-aligned/src:scripts/experiments/grounded_context:scripts/experiments/bound_reader:scripts/experiments/subject_bound \
  python scripts/experiments/grounded_context/synchronized_arms.py replay --output runs/rcr-synchronized-arms-20261206 --batch held --cohorts confirm extra
```

Schema-7 checkpoints and rankings are rejected by the production
`siglip2-d-a4` loader; the D + A4 import (`tools/run.py train --import-locked`)
extracts only the frozen `grounding.*` weights of the seed's checkpoint.
