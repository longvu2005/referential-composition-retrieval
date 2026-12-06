# Feature and checkpoint contracts

| Store | Contents |
| --- | --- |
| Detection cache | Packed BPJDet-S body/head boxes in original pixels, original image sizes, observed-head masks and immutable slot order |
| Crop cache `siglip2-person-crops-v1` | FP16 native 768-d `pooler_output` per body and head crop in detection slot order, a per-image coverage mask, the encoder, the crop preprocessing policy and source provenance |
| Scene cache format 5 | 768-d native image globals for covered images; 2×3 ROI tokens, 64 pooled scene tokens, masks and geometry only for reference images |
| Token text cache | Frozen 768-d token features and offsets of Subject selection descriptions (fallback grounding input) |
| Native text cache | L2-normalized 768-d pooled vectors keyed by text: selector prompts, D captions and A4 role prompts |

Crop and scene indexes bind their rows to the detection cache ID, image IDs,
offsets and head mask. The crop policy (`bpjdet-pixel-crops-v1`) crops the
original RGB pixels at the BPJDet boxes, letterboxes with BICUBIC to 256×256
and uses the slow SigLIP 2 processor with `do_resize=False`. The verified
pilot crop index (`crops.py pack/encode`) follows this policy and is accepted
as a legacy layout covering every image of its detection cache. Builds reuse
compatible crops image by image when the image ID, boxes, head boxes, head mask
and slot order match, and record the source in `sources`. Scene format 4
(every image with ROIs) remains readable.

Native text follows the archive pooling: 63 content tokens and EOS per 64-token
block, `pooler_output` per block, length-weighted sum including EOS, L2
normalization; an empty text is zero.

## Checkpoint

The production architecture is `siglip2-d-a4`, checkpoint format 1:

| Field | Contents |
| --- | --- |
| `identity` | Body and head `[256, 768]` projections |
| `selector` | Residual selector state, calibrated NULL, NULL offset and epoch |
| `grounding` | Frozen SubjectGrounding state, its config and source SHA-256 |
| `recipe` | `top_m`, coarse and fine weights, identity threshold, 0.48 and 1.44 |
| `calibration` | Logistic confidence (center/scale/coef/bias), fallback margin, A4 σ |
| `encoder`, `detector`, `contracts` | Pinned SigLIP 2 towers, BPJDet-S settings, crop and text policies |
| `training`, `provenance` | Mode (`trained`, `imported-locked`, `recalibrated`), data and cache signatures, source hashes |
| `fingerprint` | Digest of all fields above; any edit is rejected |

Score schema 8 rankings store the coarse order and Top-500, components
`[z_identity, z_caption, coverage, z_matched]`, `S_D`, confidence, complete and
context support, `H_bound`, `H_unbound`, centers, `R`, `S_final`, membership,
the shared assignment (target slot per reference slot, `-1` for NULL), routes
and selector posteriors. `rcr.proposed.replay` recomputes the formula and the
order on CPU. The previous `siglip2-subject-aligned` checkpoints, FAFA caches
and score schema 7 require the archived source in
`archive/siglip2-subject-aligned`.

Use [cache preparation](detection_cache.md) and the [run guide](proposed_runs.md)
for the current entry points.
