# Subject-bound context pilot

The experiment uses the immutable D+A4 Top-500, candidate assignments, and gallery
order from `runs/rcr-context-reasoner-20261206`. Its artifacts are in
`runs/rcr-context-binding-20261207`. The [report](../../../docs/context_binding_report.vi.md)
describes the comparisons, training labels, equations, and eligibility criteria.

| Stage | Entry point | Primary output |
| --- | --- | --- |
| Matched S3H, SGTS and A4 replay | `replay.py` | `phase1/factorial.json`, frozen scores and rankings |
| Ownership intervention and fixed-H diagnostics | `oracle_gpu.py`, `diagnose.py`, `integration.py` | `phase1/ownership-factorial.json`, `phase1/integration.json` |
| Supervision and evidence packing | `prepare.py`, `geometry.py`, `album_split.py` | `supervision.json`, `train-verified.json`, `geometry/`, `album-holdout.pt` |
| CUDA selector, text, and energy head | `ownership_fit.py`, `encode_role.py`, `train_gpu.py` | `screen/`, `role-evidence/`, `seed-replicates/`, `album-fold/` |
| TRAIN calibration and locked replay | `eval_new.py`, `identity_conditioning.py` | Per-arm calibration, metrics, paired intervals, and reranked galleries |
| Review queue and run ledger | `annotation_queue.py`, `collect.py`, `save_run.py` | `annotation-queue/`, `leaderboard.csv`, `metrics.json`, `run.json`, `rankings.pt` |

## Replay available artifacts

Use a Python environment with the repository's evaluation dependencies from the
repository root. Give each replay a fresh output directory or round name.

```bash
export PYTHONPATH=src:.
python -m scripts.experiments.context_binding.eval_new \
  --tag role-evidence --arms roles-0 --cohorts dev confirm extra \
  --locked runs/rcr-context-binding-20261207/locks/role-evidence-train-calibration.json \
  --round replay-check
python -m scripts.experiments.context_binding.collect
python -m scripts.experiments.context_binding.save_run
```

`factorial.json` includes all scale, normalization, and gate grids. Each learned
arm stores its grid and the selected TRAIN parameters. Files under `eval-*/`
include full ordered galleries and per-query metrics through the repository
evaluator. Git ignores run artifacts. Transfer the run folder and its referenced
inputs when moving workspaces.

## CUDA refit

The assigned RTX 4060 workspace contains the pinned SigLIP 2 checkpoint and the
original region banks. The new run uses `rcr-context-general-20261207/plan/`,
`rcr-context-optim-20261207/{views-768,mirror-views}.pt`, the single-Subject plan
under `single/`, and the `geometry/`, supervision, and selector artifacts from
the table. `run.json` binds their provenance. The GPU Python environment is
`/workspace/runs/rcr-v12-rtx4060-20261205/.venv/bin/python`.

From the GPU workspace, set `RCR_BIND_RUN` to the new experiment directory and
use a new `--tag` for a refit. `--album-holdout` uses the fixed purged TRAIN fold.

```bash
python "$RCR_BIND_RUN/train_gpu.py" "$RCR_BIND_RUN" \
  --arms joint roles mirrors roles_mirrors --seeds 0 7 21 --tag refit
```

## Review units

`annotation-queue/review.jsonl` contains two target images and two conditions per
unit. Image and condition order vary independently. Show the reference, public
description, and annotated Subject head boxes. Record four separate labels in
`labels.csv` using `true`, `false`, `ambiguous`, or `unobservable`. Record
whether exchanging the physically grounded roles changes truth on each image.
Keep `provenance.jsonl` apart from the review display. It links each unit to its
previously verified sentence pair and controlled TRAIN album component. Assign a
second reviewer to disagreements or ambiguous visibility before treating any
cell as supervision.
