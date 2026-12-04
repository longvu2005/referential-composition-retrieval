# Feature and checkpoint contracts

The proposed method uses frozen visual features and a pinned CLIP text tower
with a trainable token projection and late-block LoRA adapters. Configuration
and cache metadata identify the encoders and preprocessing used by each run.

## Encoder features

| Source | Features |
| --- | --- |
| CLIP image encoder | Scene patches and global image embeddings |
| CLIP text encoder with LoRA | Token and global text embeddings |
| FAFA image encoder | Pooled body and observed-head features, plus native body target tokens |
| FAFA multimodal encoder | Text-conditioned query person features |

Scene geometry and person boxes must use compatible image transforms. CLIP and
FAFA keep their own text policies, recorded with the extracted features.
The experiment YAML defines the CLIP configuration and points to the FAFA
assets and preprocessing through `person_encoder.fafa_config`. See
[configs/proposed.yaml](../configs/proposed.yaml) and
[configs/person_encoder.yaml](../configs/person_encoder.yaml).

## Independent caches

Detection, scene, person-image and person-query caches have distinct directories
and identities. Readers check image order, encoder provenance, preprocessing and
feature compatibility before joining them.

Visual caches contain label-free features. Train annotation alignment is stored
separately and used for supervised learning. Completed compatible caches support
training and retrieval without loading the native FAFA model.

FAFA image format 8 stores pooled body and head features followed by a
`head_valid` bit per detection. Missing head features are zero. FAFA image and
query features bind to the detection cache identity. The image cache preserves
the detection slot order and head-valid mask. Query features use the same
reference body slots with the query text. FDA reads native target body tokens.
With `model.context_topk` enabled, context reads the mean of the same native
body tokens selected by FDA and the cached pooled head of the assigned person
when a head is observed. Checkpoints record this flag in the model config.

The pinned CLIP ViT-B/32 pair requires `image_encoder.scene_size` of
`[224, 224]`, giving 49 scene patches, and a text context of 77 positions.

See the [cache guide](detection_cache.md) for construction and reuse.

## Checkpoint compatibility

Checkpoints bind the model architecture, effective settings, encoder metadata
and source cache identities. Retrieval restores the trained matching and pooling
settings. Validation-selected scoring coefficients are frozen for test together
with the checkpoint and validation fingerprints. The selector assigns each crop to its most
probable Subject or background.
The text checkpoint records the learned projection and text policy. With LoRA
enabled it also records the adapter settings and weights. Retrieval uses the
checkpoint's text settings, pinned CLIP base weights and sibling `tokenizer/`
files.

Checkpoint architecture `fafa-aligned-pair-cls-v12` records person-to-query
and person-to-scene target binding. The native feature dimension identifies
the FDA cache. Existing compatible scene, detection and FAFA caches can be reused.
A v11 body/head checkpoint can initialize the frozen matching base for a new
context run as described in the [run guide](proposed_runs.md). Full retrieval
or exact resume from earlier architectures uses their original code revision.

Saved rankings with compatible `subject_mean` evidence remain usable for CPU
replay and calibration under schemas 4 and 5. Replay uses the original assignments,
raw B/C/H and provenance. Changing the crop acceptance threshold or ownership
weights requires fresh retrieval. An export records the ownership background
in `score_config.ownership_background_logit`. Older exports without that field
used the acceptance threshold for the posterior as well. Their stored scores
can still be replayed. Refresh validation before using a historical selection
with a nonzero ownership background for retrieval.

Exact resume requires the current architecture and a complete `last.pt` with
optimizer, RNG and progress. Source, configuration, inputs and runtime must
match the interrupted run. See the [run guide](proposed_runs.md) for both workflows.
