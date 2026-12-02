# GPU performance

Training can prepare the next batch while the current step runs. Frozen features
are transferred in their stored precision, with person inputs packed to contain
only valid detections. See the [method guide](proposed_method.md) for model scoring.

## Settings

Use the experiment YAML for batch sizes and memory budgets. Set `CONFIG` to
that file for the commands below.

| Setting | Effect |
| --- | --- |
| `train.batch_size`, `train.context_batch_size` | Query rows per training batch and maximum context pairs per chunk |
| `train.prefetch_batches` | Number of future training batches to prepare on a CPU worker |
| `retrieval.query_batch_size`, `retrieval.fine_batch_size` | Query/coarse batch size and fine-scoring chunk size |
| `retrieval.prefetch_batches` | Number of future fine-scoring chunks to read on a CPU worker |
| `retrieval.gpu_cache_mib` | Budget for resident gallery identity, mask and global projections |
| `cache.lru_mib`, `cache.native_lru_mib` | Separate CPU budgets for visual and native FAFA shards |
| `cache.text_lru_mib` | CPU budget for frozen CLIP text states before the adapters, or full frozen-tower states with LoRA disabled |

Both prefetch settings accept `0` for serial execution or `1` to prepare the
next batch or chunk. Native target prefetch also has an internal memory cap.

## Training transfers

1. The producer samples candidates using private CPU generators and prepares
   visual inputs/labels. Only query scenes are needed during warmup. Joint
   training reads target scene patches for eligible context pairs.
2. Person features are gathered directly from the packed CPU index. The producer
   does not allocate a dense target-person tensor only to pack it again. One
   batched gather retains crop order, repeated images and stored precision; boxes
   are collated together and remain small padded metadata. Only actual detections
   cross PCIe; their exact zero padding is reconstructed on the device. Target
   identity projection also skips padded detections. It contains no dropout.
   Query membership and identity labels are built in bulk, avoiding a tensor
   assignment for every annotated person/Subject. Public dense cache readers and
   third-party readers retain their existing API and fallback path.
3. With prefetch enabled on CUDA, the worker pins source buffers and copies frozen
   inputs on a separate CUDA stream. The consumer waits on an event and records
   the tensors on its stream. CPU source buffers are retained until consumption.
   Neural forwards, dropout, text adaptation and optimizer work stay on the
   training thread.
   Small masks/labels share pinned transfer packets by dtype; larger visual
   payloads retain their stored precision and bounded buffers. Consumer stream
   lifetimes are recorded once per shared allocation.
4. CPU layout metadata provides eligible pair positions and useful person widths,
   avoiding GPU-to-CPU reads of invariant masks. Assignment remains detached and
   runs once per chunk in its NumPy/SciPy workspace.
5. Native FAFA tokens are gathered using the CPU assignment already computed by
   matching. Only assigned token rows and their positions cross PCIe; null rows
   and person padding are reconstructed on the device before FP32 FDA scoring.
   When enabled, the context token reader reuses those same aligned token rows.
   Backward checkpointing recomputes only the neural context path.

Verified member recovery adds a separate, chunked training context pass for
the candidates of recovered pairs. Its reference membership and target
assignments are rebuilt from conservative train annotations. It can reuse the
native cache, but still adds transfer and compute work for that route; measure
the enabled configuration when estimating training memory and throughput.

Each prefetched batch carries the sampling/identity generator states following
that batch. Checkpoints commit the states of the consumed batch, even when the
worker has already sampled the next one. Cancellation and errors join the worker;
cache shard I/O is performed outside the LRU accounting lock. Native target
prefetch and scene staging are bounded by the batch and configured memory limits.
Prefetch allocates CPU/pinned memory and CUDA input buffers for the next batch.

## Retrieval and calibration

Retrieval preserves query output order and FP32 inference. Mining skips the reasoner and target
scene loading in separated caches for candidates that only need base scores.
Fine scoring uses the same packed assigned-token path as training. Validation
still collects context evidence for coefficient calibration. Gallery residency is
used only when the projections fit both the configured budget and half the
available CUDA memory, including reusable blocks held by the PyTorch allocator.
Coarse scoring uses CPU-backed chunks when the projections exceed that limit.

Fine evaluation loads person geometry first, packs actual detections in their
stored precision and projects each actual person once for semantics and
identity. Candidates are grouped by person count to reduce padding; component
scores are scattered back into the original Top-M order before fusion. The
detached assignment determines which candidates can contribute context. Only
candidates with a match load target scenes and native FAFA rows or enter the
reasoner. An all-missing candidate has exact `H=0`, `C=0` and the configured
negative missing penalty for subject-mean native pooling. This shortcut also
applies during early validation when many predicted assignments are empty.
For matched candidates, evaluation also removes masked reference keys and
masked reasoner rows/keys before attention. Every selected GROUP member,
missing-match member and active ordered pair remains present. Geometry is
gathered on the same person slots. This is the same masked attention population
with less matrix work; training keeps its full layout and dropout path.
Validation still computes raw `H` when its coefficient is zero. Mining computes
H on screened wrong-ID candidates when context rejection mining is active.
It also scores H on the screened same-ID shortlist for eligible queries when
same-ID context replacements are enabled. Each candidate uses one assignment
and one binding pass. Set both `train.sampling.semantic_context_quota` and
`train.sampling.rejection_mining_context_weight` to zero for base-only mining.

Fine-scoring prefetch is bounded to one geometry/packed-person chunk. It runs
no model forward or CUDA kernel on the worker. CUDA sources are pinned there;
cache errors propagate and the worker joins on every exit. `prefetch_batches=0`
uses the same scoring path without a background worker. Lightweight third-party
readers without the separate geometry/scene API retain the public dense scorer.
Normalized detection boxes share the existing visual LRU between matching and
scene loads, avoiding duplicate geometry-shard reads without another cache
format or an additional memory budget.

CPU calibration batches normalization by valid support size and computes AP
from compact positive ranks. The sequential float64 accumulation includes the
fixed coarse tail in official rank order, retaining exact AP values and the
first-candidate tie rule. CPU replay and calibration operate on saved scores.

Retrieval logs wall times for gallery encoding, query/coarse scoring, fine
scoring and ranking, and saves them as `timings_seconds` in `rankings.pt` and
`run.json`. These are elapsed stage times including I/O and synchronization at
output boundaries. Use the profiler for individual CUDA kernel timings.
Calibration prints its candidate count and elapsed CPU time and adds a
`calibration` timing to selected artifacts. To compare serial and prefetched
execution, set `SELECTED_CONFIG` to the same `selected.yaml` and
`BENCHMARK_DIR` to a directory for the results.

```bash
.venv-proposed/bin/python -m tools.run run --config "$SELECTED_CONFIG" \
  --split val --set retrieval.prefetch_batches=0 "output.dir=$BENCHMARK_DIR/serial"
.venv-proposed/bin/python -m tools.run run --config "$SELECTED_CONFIG" \
  --split val --set retrieval.prefetch_batches=1 "output.dir=$BENCHMARK_DIR/prefetch"
```

## Device synchronization

| Stage | Readback policy |
| --- | --- |
| Query box suppression | One packed predicted confidence/geometry read for the CPU suppression workspace; zero/one-person tensors skip suppression/readback. |
| Identity crop mining | Known annotation positions stay on CPU; only the model-dependent hardness vector is read when hard mining is active. |
| Fine matching | One packed similarity/mask/geometry read per chunk for exact SciPy assignment; context flags share that read. CPU assignments also drive native-token gathers. |
| Train checks and metrics | One FP32 packet per step, validated before backward or optimizer updates. Nested losses add device predicates without Python truth-value checks. |
| Gradient logging | Model, text projection and adapter norms share one read at the configured log interval. AMP optimizer overflow checks retain their framework behavior. |
| Coarse retrieval/mining | Identity and state scores share one read per query batch; both use the same CPU shortlist/fusion convention. |
| Fine retrieval/mining | H, C, subject-mean native pooling and pending numerical checks share one read per query. |
| Gallery projection | Residency is decided from CPU masks and the VRAM budget before projection. Resident outputs stay on GPU; the fallback reads identity/state together per chunk. |
| Frozen text cache | The frozen CLIP prefix encodes each uncached text at the encoder's context length in FP32. Adapted blocks follow the active AMP policy in training and use FP32 in evaluation. Misses share a batched transfer and hits upload unique cached rows together. |
| Checkpoints | Commit the consumed training stream, without fencing the independent producer copy stream. Tensor serialization still performs its required state copies. |

CPU annotation layouts replace CUDA boolean-index operations whose output size
would require a host wait. A batch layout checks tensor identity/mutation
versions and falls back when callers edit its supervision. The identity loss
masks unknown observations at fixed size, including the empty/sole-known cases,
without a CUDA nonzero operation. Verified and recovered context annotations
stay on CPU; each route shares its assignment between native binding, coverage
and the neural context scorer.

Standalone score/loss APIs continue to reject invalid inputs before returning.
Training collects their numerical predicates and rejects failures before any
backward/optimizer side effect. CPU metadata checks, necessary assignment reads,
cache persistence and checkpoint serialization remain explicit; removing a
`.tolist()` from CPU-only bookkeeping would not remove a GPU wait.

No new downcast is introduced: FP16 stored features become FP32 model inputs on
the accelerator. FP32 stored features retain FP32 transfer. CUDA training retains
its AMP/GradScaler policy, and FDA/geometry attention retain their FP32 regions.
Packing can change floating-point accumulation through different GEMM shapes;
old and new training trajectories are not promised bitwise identical. Serial and
prefetched execution use the same numerical path and are tested against each other.

## Diagnostics and profiling

Run diagnostics in the same environment and configuration as the workload.
Check the selected GPU, its compute capability and the architectures supported
by the installed PyTorch build. The proposed and FAFA environments have
separate dependency requirements. Compatible feature caches allow training
without loading the FAFA runtime. See the [dependency declarations](../pyproject.toml).

Set `DIAGNOSTICS` to the output JSON path. Pass `--device` when automatic
selection differs from the workload's device.

```bash
.venv-proposed/bin/python tools/diagnose_gpu.py --config "$CONFIG" --output "$DIAGNOSTICS"
```

Without `--cache-batches`, diagnostics only inspect the runtime. The JSON records
PyTorch/CUDA versions, compiled architectures, interpreter, CPU thread counts,
relevant environment variables, source status and an `nvidia-smi` snapshot. A
small CUDA forward/backward smoke catches unsupported kernels even when
`torch.cuda.is_available()` returns true. Failures are saved and return a nonzero
exit status. No weights are downloaded and no caches/checkpoints are modified.

For a cache probe, set `CACHE_BATCHES` to the number of batches to read and
`PROBE_EPOCH` to an epoch in the phase you want to measure. Omitting `--epoch`
chooses the epoch after `train.context_warmup_epochs`. Use a distinct
`DIAGNOSTICS` path for each probe.

```bash
.venv-proposed/bin/python tools/diagnose_gpu.py --config "$CONFIG" \
  --cache-batches "$CACHE_BATCHES" --epoch "$PROBE_EPOCH" --output "$DIAGNOSTICS"
```

The cache probe reads actual seeded candidates, sparse scenes and packed person
inputs, including the configured partial-ID top-up. It uses the same direct
packed readers as training, coarse gallery encoding and fine scoring. It reports
raw visual payload, CPU assembly time, native prefetch bytes
and reader LRU requests. It measures serial visual/query H2D components without
pinning/stream overlap. Because it does not run grounding or matching, it reports
a one-to-one upper bound for matched native-token transfer, rather than claiming
to measure the actual assigned-token H2D path. It excludes label/extra-crop
preparation, text/model forwards, optimizer, mining, validation and checkpoint I/O.
Candidates are sampled before learned hard pools are applied. Use `--repeats`
to control repeated reads and `--threads` to choose the CPU thread count. Both
the reader LRU and the OS file cache can warm between repeats.

To profile context-training kernels on synthetic features, set `PROFILE_DIR`
to the output directory.

```bash
.venv-proposed/bin/python tools/profile_gpu.py --config "$CONFIG" \
  --device cuda --trace --output-dir "$PROFILE_DIR"
```

This profiles the context training phase with frozen matching, packed body/head features,
matching, assigned-token transfer, activation checkpointing and optimizer on
synthetic frozen features. Warmup is excluded from timings. `profile.json`
records synchronized step times, throughput, transferred native person rows,
AMP scaler state and peak VRAM. With `--trace`, `transfer_audit` also counts
explicit transfer calls/source bytes, scalar reads and dynamic-shape operations
by device. The optional `trace.json` is collected after the timing loop so audit
and tracing overhead do not enter reported throughput. The audit runs in a
separate extra step so dispatch instrumentation cannot duplicate trace events.
CUDA runtime synchronization appears in the trace. Source bytes count logical
tensor payloads. The synthetic workload excludes real cache assembly, CLIP text
forwards, producer overlap, mining and validation.

Batch size and candidate count follow the YAML unless set with `--batch-size`
and `--candidates`. Use `--people`, `--warmup`, `--steps` and `--threads`
to match the workload across comparisons. Use `--no-amp` for an FP32 control
or `--device cpu` with a small workload for a functional check.

Collect utilization while the workload runs. Set `POLL_SECONDS` to the sample
interval.

```bash
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,pstate,temperature.gpu,power.draw,power.limit --format=csv -l "$POLL_SECONDS"
```

[NVIDIA defines GPU utilization as time with at least one kernel executing](https://docs.nvidia.com/deploy/nvidia-smi/index.html#utilization).
Low utilization can therefore reflect CPU gaps rather than GPU compute limits.
[PyTorch documents pinned sources and separate streams for copy/compute overlap](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html).
The CUDA producer uses both, with explicit event and buffer lifetimes.

Remaining stage-specific constraints include CPU SciPy assignment per chunk,
individual image/crop processing during build-cache, and CPU calibration of the
configured coefficient combinations. GPU inactivity during calibration is
expected. Use stage timings and traces from the workload when tuning batch
sizes, memory budgets or prefetch.

Regression coverage includes grouped checks/error propagation, fixed-shape
identity loss and CPU layout invalidation, matching metadata piggybacking,
direct gallery residency and coalesced score outputs, packed-vs-dense FDA and subject-mean pooling, null and
duplicate assignments, lazy scene reads outside backward, packed identity loss
and gradients under AMP/FP32, bounded prefetch/error
cleanup, serial-vs-prefetched training state and interrupted resume. CUDA stream
and numerical cases run when CUDA is available and skip on CPU-only hosts.
