# Independent offline reproduction and anonymous review

Use Python 3.11/3.12. `requirements/whoweave-environment.json` is the verified
official GPU environment lock, not a promise that the CPU test environments
match it. Its numerical pins are retained in the review bundle. Local tests run
on macOS CPU torch 2.5.1 and 2.2.2; official pinned CUDA execution must be checked
by the reviewer. BLAS/LAPACK, torch, GPU kernels, decoder and thread counts can
change FP32 last bits. The recorded historical golden remains immutable.

The commands below need only installed CPU test packages: torch, numpy, scipy,
Pillow, PyYAML, pytest and torchvision. Tiny synthetic encoders replace downloaded
towers. An optional integration test uses installed transformers. No model is
downloaded. W&B is disabled even with credentials, and the miniature subprocess
removes the API key and TEST environment gate.

```bash
export PYTHONPATH=src:. WANDB_MODE=disabled WANDB_DISABLED=true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset WANDB_API_KEY ALLOW_TEST WHOWEAVE_TEST_GATE
python tools/reproduce.py miniature --output reproduction/miniature-new
```

This runs the real stage orchestration, optimizers, TRAIN moments, main and all
15 arms over seeds 0,7,21 on small synthetic frozen tensors. It also tests
fixed-checkpoint probes, immutable table export, resume, wrong-artifact rejection
and simulated TEST locking. Reduced schedules and the official-lock test double
exist only inside tests; no config flag can authorize a short official run.
All TEST values in this command are synthetic. No real TEST is part of the
default, smoke or `all` flows. Output includes the pytest log and retained
synthetic fixture files under the fresh output root. For a second independent
run use another fresh root; compare numeric metrics/model state rather than
timestamps, absolute paths or serialization bytes with nondeterministic headers.

Rebuild VAL tables from saved immutable results, without inference or log sends:

```bash
python tools/reproduce.py tables --root results/official/whoweave-shared-anonymized-v1 \
  --output reproduction/val-tables-new
```

The miniature also saves synthetic cohorts at
`miniature-new/fixture/test_three_seed_cpu_flow0/official/published/`; use that as
`--root` to test table reconstruction without benchmark inputs. Only VAL arrays
are read by this command; source results remain immutable.

Re-evaluate permitted saved coarse VAL predictions without training or inference:

```bash
python tools/reproduce.py reevaluate --config configs/whoweave.yaml \
  --runtime reproduction/runtime.yaml --seed 0 \
  --output reproduction/reevaluated-val-seed-0-new
```

The runtime supplies lawful input paths and the existing run root. The default
input is the selected coarse `selected/val/` directory; `--predictions-dir` can
name another existing VAL prediction directory. Saved `rankings.pt`/`run.json` must match the current VAL split fingerprint and ordered
sample/gallery IDs. Reproduction output records prediction/run SHA, separate
from official metrics. Missing input is an error. The miniature already retains the selected coarse VAL ranking under its
`official/pipelines/seed-0/coarse/selected/val/` directory.
For real runs use the official pinned environment and source snapshot; never
substitute a CPU miniature checkpoint into official locks.

The deterministic [baseline adapter](whoweave_baselines.md) has its own public
feature contract and one run. The benchmark audit supports only TRAIN/VAL:

```bash
python tools/data/audit.py --splits train val --output reproduction/audit-new.json
```

In the development checkout, the anonymous builder reads exact files from `configs/review_allowlist.json`:

```bash
python tools/review_bundle.py --output reproduction/review-bundle-new
python tools/review_bundle.py --output reproduction/review-bundle-new --scan-only
```

It never copies Git, data, real weights/results, caches, credentials, internal
logs or local runtime/server files. It scans text, JSON/YAML/TOML and synthetic
tensor metadata, rejects identity paths/unknown URLs/secrets/unfinished markers,
and verifies local Markdown link files. Approved upstream BPJDet attribution and
the W&B service URL remain in code; external reachability cannot be checked
offline. The source exposure ledger stays internal; a concise anonymous account
of both TEST exposures is derived for review. No licence is selected.

`review-manifest.json` records exact source and derived SHA per allowed file.
The official environment's internal absolute source paths are replaced with
source digests, preserving numerical pins and the original lock SHA. Original
internal manifests/checkpoints are never rewritten or rehashed to pass guards.
The anonymous tree has a different source digest and must use a separate
reproduction manifest/output root. A post-run anonymous package is a verified
derivative, not byte-identical official source. The [asset guide](review_assets.md)
describes legitimate access and rights still requiring owner clearance.

Offline install attempt, using only already installed packages, can use:

```bash
python -m venv --system-site-packages reproduction/offline-venv
reproduction/offline-venv/bin/python -m pip install --no-index --no-deps \
  --no-build-isolation ./path-to-review-source-copy
```

Use a throwaway copy of the bundle for build metadata, preserve the original
bundle inventory, set TMPDIR on a filesystem with enough space, and write
environment/package manifests externally. `--no-deps` is a reproduction-only
attempt to reuse installed packages, not proof that the official GPU extras are
satisfied. Run `pip check` and record mismatches. Without required installed build
or runtime packages, mark installation/smoke CHƯA CHẠY rather than access the
network or relax the official lock. CUDA smoke and real performance/effectiveness
remain separate reviewer/VAL tasks.
