# Single-GPU execution

Training and retrieval read frozen caches; SigLIP 2 runs only in cache
preparation. Retrieval projects every split-gallery detection once into the learned identity
space and keeps the table on the configured device. Coarse identity compares
each query's owned reference crops with that table and reduces to the best
detection per image with `scatter_reduce`. The caption cosine is one matrix
product against the gallery globals. Inside the Top-500, each query computes
one FP32 identity table against the unique target detections; the partial
Hungarian solver runs on CPU with one transfer per query. Bound Hybrid Context has no parameters
and runs on CPU tensors of the supported candidates.

| Setting | Effect |
| --- | --- |
| `coarse.retrieve.query_batch_size` | Queries per retrieval batch |
| `coarse.retrieve.candidate_batch_size` | Candidates per identity table (500 keeps one table per query) |

Changing batch sizes keeps rankings under the contract; FP32 identity cosines
can differ in the last bit between GEMM shapes, so scores are compared with a
tolerance.

Use one GPU per run with `CUDA_VISIBLE_DEVICES`. Keep
`runtime.deterministic=true` and the same inputs, seed, batch sizes, backend
versions and GPU for bitwise reproducibility.

Retrieval records membership loading, initial retrieval and shortlist scoring time and CUDA peaks in `run.json`.
