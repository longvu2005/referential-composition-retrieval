# Single-GPU execution

Coarse training and retrieval read frozen caches. SigLIP 2 runs during cache
preparation and the separate Subject-reader fit. Reader weights P/R/b learn
through the frozen eager text tower with per-layer checkpointing. After reader
fitting, reranker optimization uses compiled frozen views. Retrieval projects every split-gallery detection once into the learned identity
space and keeps the table on the configured device. Coarse identity compares
each query's owned reference crops with that table and reduces to the best
detection per image with `scatter_reduce`. The caption cosine is one matrix
product against the gallery globals. Only the Top-K enters direct rho scoring.
No reference–candidate assignment or corresponding CPU transfer is needed.

Changing batch sizes keeps rankings under the contract; FP32 identity cosines
can differ in the last bit between GEMM shapes, so scores are compared with a
tolerance.

Use one GPU per run with `CUDA_VISIBLE_DEVICES`. Keep
`runtime.deterministic=true` and the same inputs, seed, batch sizes, backend
versions and GPU for bitwise reproducibility.

Retrieval records membership loading, initial retrieval and shortlist scoring time and CUDA peaks in `run.json`.
