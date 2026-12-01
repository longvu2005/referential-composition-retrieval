# Feature and checkpoint contracts

The proposed method uses frozen visual features and a pinned CLIP text tower
with a trainable token projection and late-block LoRA adapters. Configuration
and cache metadata identify the encoders and preprocessing used by each run.

## Encoder features

| Source | Features |
| --- | --- |
| CLIP image encoder | Scene patches and global image embeddings |
| CLIP text encoder with LoRA | Token and global text embeddings |
| FAFA image encoder | Pooled person features and native target tokens |
| FAFA multimodal encoder | Text-conditioned query person features |

Scene geometry and person boxes must use compatible image transforms. CLIP and
FAFA keep their own text policies, recorded with the extracted features.
Encoder assets are defined in
[configs/person_encoder.yaml](../configs/person_encoder.yaml); experiment
settings are in [configs/proposed.yaml](../configs/proposed.yaml).

## Independent caches

Detection, scene, person-image and person-query caches have distinct directories
and identities. Readers check image order, encoder provenance, preprocessing and
feature compatibility before joining them.

Visual caches contain label-free features. Train annotation alignment is stored
separately and used for supervised learning. Completed compatible caches support
training and retrieval without loading the native FAFA model.

The context token reader reuses the existing FAFA target-token cache; it does
not change cache formats or require re-extraction. The scene remains the same
224 by 224 CLIP ViT-B/32 input and 49 patches. Frozen pooled hidden features and
projected native tokens are separate representations with separate dimensions.

See the [cache guide](detection_cache.md) for construction and reuse.

## Checkpoint compatibility

Checkpoints bind the model architecture, effective settings, encoder metadata
and source cache identities. Retrieval restores the trained matching and pooling
settings. Validation-selected scoring coefficients are frozen for test together
with the checkpoint and validation fingerprints. Matching records the Subject
owner mode, fixed to `crop_log_softmax` for the main architecture.
The text checkpoint records the learned projection and text policy. With LoRA
enabled it also records the adapter settings and weights. Retrieval uses the
checkpoint's text settings, pinned CLIP base weights and sibling `tokenizer/`
files.

The current checkpoint architecture version is `fafa-aligned-pair-cls-v8`. It
stores one identity head for coarse retrieval and fine assignment, plus the
native input dimension for person context tokens. Retrieval checks dimensions
and cache identities before loading the model weights.

Existing v8 checkpoints without text adapters load as frozen-text models. V6
checkpoints require explicit `crop_log_softmax` ownership and `subject_mean`
pooling. V7 checkpoints require exact equality between the saved fine matching
and identity heads. Compatible v6 and v7 checkpoints can restore saved LoRA
weights and retain their original SHA256 and architecture in ranking provenance.
V7 checkpoints with independently fitted matching weights require their original
code to reproduce retrieval.

Saved rankings with compatible `subject_mean` evidence remain usable for CPU
replay and calibration under schemas 4 and 5. Replay uses the original assignments,
raw B/C/H and provenance. Changing the assignment requires fresh retrieval.

Exact resume requires the current architecture and a complete `last.pt` with
optimizer, RNG and progress. Source, configuration, inputs and runtime must
match the interrupted run. See the [run guide](proposed_runs.md) for both workflows.
