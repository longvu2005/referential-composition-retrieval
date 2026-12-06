# Single-GPU execution and measurement

The regular training and retrieval steps read frozen features. Stage A reads
SigLIP reference evidence and FAFA identity crops. Stage B uses precomputed
assignments and reads only the aligned SigLIP target ROIs and their scenes.
Reference and condition representations are shared across candidates.
Text contrasts reuse the image and identity assignment. Context chunks bound
the attention working set and use activation checkpointing during training
when needed.

Coarse retrieval streams native FAFA gallery shards in batches of similar
detection counts. It computes one score per query and gallery image. A
candidate then uses the stored normalized score throughout reranking.
`retrieval.coarse_batch_size`, `retrieval.query_batch_size`, and
`retrieval.fine_batch_size` control retrieval batch sizes.
`train.context_batch_size` bounds the candidate scores per context chunk.
`retrieval.gpu_cache_mib` is the budget for compact projected gallery ID features.

With `train.amp=true`, CUDA training uses BF16 on Ampere and newer GPUs.
Older CUDA GPUs use FP16 with gradient scaling. History records optimizer
steps and skipped FP16 updates.

Use one GPU for each run with `CUDA_VISIBLE_DEVICES`. Keep
`runtime.deterministic=true` and the same inputs, seed, batch sizes, backend
versions and GPU for reproducibility. `train.prefetch_batches=1` overlaps one
CPU batch preparation with training.

```bash
.venv-proposed/bin/python tools/diagnose_gpu.py --config "$CONFIG" --cache-batches 2
.venv-proposed/bin/python tools/profile_gpu.py --config "$RUN_DIR/selected.yaml" --max-queries 16
```

Training reports peak allocated and reserved CUDA bytes in `performance.json`.
Retrieval records coarse, assignment and contextual reranking time in `run.json`.
The profiling tool reports repeated end-to-end retrieval times and CUDA peaks
for the selected split and query limit.
