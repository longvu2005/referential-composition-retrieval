# Feature and checkpoint contracts

| Store | Contents |
| --- | --- |
| Detection cache | Packed BPJDet-S body/head boxes in original pixels, original image sizes, observed-head masks and immutable slot order |
| Crop cache `siglip2-person-crops-v1` | FP16 native 768-d `pooler_output` per body and head crop in detection slot order, a per-image coverage mask, the encoder, the crop preprocessing policy and source provenance |
| Image feature cache format 5 | 768-d native image globals for covered images; 2×3 region-of-interest (ROI) tokens, 64 pooled scene tokens, masks and geometry only for reference images (kept for format compatibility; unread) |
| Pooled text cache | L2-normalized 768-d pooled vectors keyed by text: retrieval captions and Bound Hybrid Context role prompts |

Crop and image feature indexes bind their rows to the detection cache ID, image IDs,
offsets and head mask. The crop policy (`bpjdet-pixel-crops-v1`) crops the
original RGB pixels at the BPJDet boxes, letterboxes with BICUBIC to 256×256
and uses the slow SigLIP 2 processor with `do_resize=False`. Builds reuse
current-format crops image by image when the image ID, boxes, head boxes, head
mask and slot order match, and record the source in `sources`. Only detection
layout `bpjdet-body-head-v3`, crop format 1 and image feature format 5 are supported.

Pooled text uses the locked pooling policy: 63 content tokens and EOS per 64-token
block, `pooler_output` per block, length-weighted sum including EOS, L2
normalization; an empty text is zero.

## Checkpoint

The production architecture is `whoweave-reference-grounded-coarse`, checkpoint format 3:

| Field | Contents |
| --- | --- |
| `identity_projections` | Body and head `[256, 768]` projections |
| `scoring` | `shortlist_size`, `initial_weights`, `correspondence_weights`, `assignment_threshold`, `confidence_weight`, `context_weight` |
| `calibration` | Logistic confidence (center/scale/coef/bias), fallback margin, Bound Hybrid Context σ |
| `encoder`, `detector`, `contracts` | Pinned SigLIP 2 towers, BPJDet-S settings, crop and text policies |
| `training`, `provenance` | Mode, stage reports, data and cache signatures, source, runtime and the `membership_sha256` of `grounding.predictions_path` |
| `fingerprint` | Digest of all fields above; any edit is rejected |

Score schema 10 rankings store the coarse order and Top-500, components
`[z_identity, z_caption, coverage, z_matched]`, `S_base`, confidence, complete and
context support, `H_bound`, `H_avg`, centers, `R`, `S_coarse`, membership,
the shared assignment (target slot per reference slot, `-1` for NULL), `grounding_statuses`
and membership posteriors. Checkpoints must satisfy the current architecture,
feature policies and content fingerprint.

Use [cache preparation](detection_cache.md) and the [run guide](whoweave_runs.md)
for the current entry points.

The canonical configuration schema is `whoweave-config-2`; frozen evidence uses
`whoweave-frozen-evidence-2`, reference predictions use
`whoweave-reference-memberships-2`, the reranker uses
`whoweave-residual-reranker-4`, and evaluation uses `whoweave-evaluation-3`.
Readers reject other run formats with “rebuild with the current code”.
Frozen detection, crop, image feature, pooled text and supervision cache formats
and identity strings are unchanged. In those caches the encoder record retains
`scene_size`; `image_encoder.input_size` is compared against that exact record.
