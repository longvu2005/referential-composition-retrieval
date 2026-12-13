# Historical golden runtime and divergence tracing

`tests/data/rerank_golden.pt` and `.json` remain immutable. The new
`rerank_golden.runtime.json` sidecar scopes bit-exact comparison to the recording
runtime: macOS 13.7.8 x86_64, anaconda torch 2.5.1, BLAS_INFO=open, the recorded
build digest, and **two intra-op threads**. Version strings alone are insufficient.

The reviewer compared the pass-1 snapshot on Mac and Linux torch 2.5.1+cpu/2.2.2:
all RNG states, sampler order and batches were equal at 32 trace points. The first
difference was fixture `normalize(linear(v,W))` (~2.7e-7, BLAS GEMM), then moments
(~1.5e-8) and linear-algebra-based initialization (~1e-7, LAPACK/BLAS). Training
amplified these differences to ~7.56e-5/1.24e-4 with no changed final query ranks.
The same Mac passes all 12 goldens at two threads but fails at one. This evidence
supports numerical-runtime divergence, not a sampler or logic fix.

The separate-scene-channel torch 2.2.2 failure also remains visible in pass-2
trace output: first difference is the packed TRAIN identity input, max abs
2.682209e-7, before moments; trained error 5.006790e-6 exceeds the historical
rtol=1e-5/atol=1e-6 and ranks remain identical. It is handled by the same runtime
policy, not a widened tolerance or a hidden expected failure.

The recorded runtime compares all historical tensors bit-exact. Elsewhere the
**existing** tolerance applies to fresh scores and frozen moments. Historical
trained/perturbed score bytes are reported by the trace tool, not required to
match across BLAS builds. Always-run production tests cover same-machine repeat
bit identity, resume identity, finite backward, chunk/rank behavior, and all 11
historical registry arms plus eight new controls with full-TRAIN normalization. The old two-bank/prefix
normalization exists only in `tests/historical_rerank.py`; production uses one
same-seed bank. New production behavior does not update historical golden bytes.
Linux CI therefore validates portable production contracts and the frozen part
of the historical fixture; it does not claim to exercise the recording-runtime
trained-byte contract. CI green is not asserted from local tests.

With existing offline test dependencies:

```bash
export PYTHONPATH=src:.
export WANDB_MODE=disabled WANDB_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset WANDB_API_KEY
python tools/audit/golden_trace.py dump --output /absolute/new/external/trace --threads 1
python tools/audit/golden_trace.py compare /absolute/trace-mac /absolute/trace-linux
```

`--threads` is explicit and optional; omitting it preserves the runtime default.
Use `--threads 2` for the recording runtime. Repeat `--arm NAME` to restrict
capture. Outputs must be new and outside the repository. No real data, weights,
training, download or tracking is needed.

Each arm records checksummed inputs, RNG digests, moments, initialization, shared
main initialization at the same RNG state, order/picks, component forwards,
losses, first gradients, first Adam state, final model/scores and an unobserved
adapter rerun. The observed and unobserved trained scores must be bit-identical.
`golden-comparison.json` reports max absolute/relative error and rank changes.
Compare validates checksums and reports the first stage/key, preserving signed
zero differences. Exit 0 means identical stages; exit 1 means a measured
mismatch. Numerical manifests remain separate from tensor divergence findings.
