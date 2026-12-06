# Feature and checkpoint contracts

| Store | Contents |
| --- | --- |
| Detection cache | Packed BPJDet-S body/head boxes in original pixels, original image sizes, observed-head masks and immutable slot order |
| FAFA image cache format 8 | Packed pooled body/head features for the existing identity head and projected body tokens for native FDA |
| FAFA query cache | FP32 native composed features keyed by the reference image, public Subject condition, text policy and detection signature |
| SigLIP scene format 4 | Six ROI tokens per body, 64 pooled scene tokens, masks, body/head geometry and 768-dimensional native global vectors |
| SigLIP text cache | Frozen 768-dimensional token features and token offsets for selection descriptions, normalized conditions and verified TRAIN rewrites |

Scene and FAFA image indexes bind their rows to the same detection cache
fingerprint. Image sizes and slot counts must match the finalized gallery. An
ROI can be empty after clipping in original image pixels. Such slots retain
their detection indices and carry an empty ROI mask. Scene shards use the same
letterbox resize and offsets for pixel preprocessing and geometry. Weighted
pooling and RoIAlign exclude padding.

The pinned SigLIP pair uses 64-position text blocks. Long text is encoded in
ordered blocks with up to 63 content tokens, then reconstructed in order.
Only the final EOS is retained. Anonymous Subject markers map back to the
explicit Subject slots using the cached token offsets. The stored text
features have no learned adapter or projection.

The current checkpoint architecture is `siglip2-subject-aligned`. Its SHA-256,
matching settings, feature signatures and score calibration are recorded
with the selected run. Score schema 7 contains native coarse scores and their
z-scores, membership, reference boxes and masks, assignment indices, coverage,
raw context and final scores.
CPU replay verifies the same formula and ranking. Previous architecture
checkpoints, raw full-scene shards and prior ranking schemas require their
original source revision.

Use [cache preparation](detection_cache.md) and the [run guide](proposed_runs.md)
for the current entry points.
