# Feature and checkpoint contracts

| Store | Contents |
| --- | --- |
| Detection cache | Packed BPJDet-S body/head boxes in original pixels, original image sizes, observed-head masks and immutable slot order |
| Crop cache `siglip2-person-crops-v1` | FP16 native 768-d `pooler_output` per body and head crop in detection slot order, a per-image coverage mask, the encoder, the crop preprocessing policy and source provenance |
| Image feature cache format 5 | 768-d native image globals for covered images; 2×3 region-of-interest (ROI) tokens, 64 pooled scene tokens, masks and geometry only for reference images (kept for format compatibility; unread) |
| Pooled text cache | L2-normalized 768-d pooled vectors keyed by text: retrieval captions; retired role prompts are never requested |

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

The production architecture is `whoweave-reference-grounded-coarse`, checkpoint format 6:

| Field | Contents |
| --- | --- |
| `identity_projections` | Body and head `[256, 768]` projections |
| `scoring` | `shortlist_size`, `initial_weights` |
| `encoder`, `detector`, `contracts` | Pinned SigLIP 2 towers, BPJDet-S settings, crop and text policies |
| `training`, `provenance` | Mode, stage reports, data and cache signatures, source, runtime and the `membership_sha256` of `grounding.predictions_path` |
| `fingerprint` | Digest of all fields above; any edit is rejected |

Score schema 14 records `score_config.text_policy` and stores the complete `rankings` in stable S_init order,
`shortlist_indices`, gallery-normalized `z_caption` for the prefix, reference
membership and grounding statuses. The selected checkpoint maximizes
CandidateRecall@K on VAL, with earliest epoch breaking ties.

Within frozen evidence, `whoweave-candidate-bank-2` declares ordered columns
`[z_caption, log1p(n)]`. The FP32 `image_features[Q,K,2]` tensor contains the
FP16-rounded caption and FP32 log count. Counts match gallery offsets.
Normalization stores two TRAIN means and two sample deviations. Selected
checkpoints and result manifests bind the schema, including the default
16+2 input width and direct `rho([z_person; normalize_TRAIN(d)])` formula.
Rebuild incompatible banks and rerankers in a fresh root.

Use [cache preparation](detection_cache.md) and the [run guide](whoweave_runs.md)
for the current entry points.

The canonical configuration schema is `whoweave-config-5`; frozen evidence uses
`whoweave-frozen-evidence-4`, reference predictions use
`whoweave-reference-memberships-2`, the reranker uses
`whoweave-direct-reranker-9`, and evaluation uses `whoweave-evaluation-5` (evaluator protocol `rcr-id-full-v2`).
Readers reject other run formats with “rebuild with the current code”.
The caption cache and coarse checkpoint bind `CAPTION_TEXT_POLICY` including
`text_policy=whoweave-shared-anonymized-v2`. The VAL selection stores
`selected_text_policy`. The same version is required by the bank, sentence
tensor/index, TRAIN basis, scene projection, normalization and reranker.
`T_sel` continues to use the native encoder policy independently.

Frozen detection, crop, image feature and supervision cache formats
and identity strings are unchanged. In those caches the encoder record retains
`scene_size`; `image_encoder.input_size` is compared against that exact record.


The reranker now adds a frozen-position pair branch to Eq. (8), then the fitted
`beta * mean_c R_c` adjustment. Fitted format `whoweave-fitted-phase-2` records:

| Artifact | Contract |
| --- | --- |
| `fitted/role-reader.pt` | Five selected fold states and assignment/digest; OOF TRAIN and arithmetic fold-mean non-TRAIN role views (F1), including changed-text routing |
| `fitted/position-reader.pt` | OOF TRAIN [Q,2,5] vectors, selected full-TRAIN inference state, five fold states and complete histories; strict TRAIN geometry supervision digest |
| `rerank/<arm>/normalization.pt` | Arm-specific TRAIN moments, probe RNG and consumed evidence fingerprint |
| `rerank/<arm>/role-term.pt` | Finite beta `[1]` and sigma `[2]`, TRAIN pair coverage, frozen-margin digest and selected checkpoint/input SHAs |
| `ablation-fitted/role-reader-refit.pt` | Optional shared full-TRAIN role refit used only by F1/A4 controls, with selected epoch, state and history |
| `rerank/<position-control>/position-reader.pt` | Optional local unary or sentence-free position fit; same five-fold selection contract |

Every phase verifies its SHA sidecar and recursively consumed inputs. The refit
and local position artifact enter normalization/calibration provenance, evidence
fingerprints and pipeline locks. Joint-beta checkpoints additionally carry the
two learned coefficients and frozen TRAIN scales; role publication must match
them exactly. Zero-beta controls publish zeros. TEST uses fitted states only.
Historical torch 2.5.1 scorer fixtures remain archived; `tests/golden_runtime.py`
contains the separate validated-main generator, which refuses other torch versions.
