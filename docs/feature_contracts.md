# Feature and checkpoint contracts

The proposed method uses frozen visual features and a pinned SigLIP 2 text tower
with a trainable token projection and late-block LoRA adapters. Configuration
and cache metadata identify the encoders and preprocessing used by each run.

## Encoder features

| Source | Features |
| --- | --- |
| SigLIP 2 image encoder | Scene patches and global image embeddings |
| SigLIP 2 text encoder with LoRA | Token and global text embeddings |
| FAFA image encoder | Pooled body and observed-head features, plus native body target tokens |
| FAFA multimodal encoder | Text-conditioned query person features |

Scene geometry and person boxes must use compatible image transforms. SigLIP 2 and
FAFA keep their own text policies, recorded with the extracted features.
The experiment YAML defines the SigLIP 2 checkpoint and points to the FAFA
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

The pinned `google/siglip2-base-patch16-256` pair uses letterboxed
`[256, 256]` images, 256 scene patches and 768-dimensional global vectors.
The text tower reads lowercased text and attends to all positions in a
right-padded 64-token block. It pools the final position. RCR masks padding
when reading its condition tokens.
Long inputs use ordered blocks with all content tokens retained and their
global vectors averaged by content length. Subject spans retain their
positions in the reconstructed token sequence.

See the [cache guide](detection_cache.md) for construction and reuse.

## Checkpoint compatibility

Checkpoints bind the model architecture, effective settings, encoder metadata
and source cache identities. Retrieval restores the trained matching and pooling
settings. Validation-selected scoring coefficients are frozen for test together
with the checkpoint and validation fingerprints. The selector assigns each crop to its most
probable Subject or background.
The text checkpoint records the learned projection and text policy. With LoRA
enabled it also records the adapter settings and weights. Retrieval uses the
checkpoint's text settings, pinned encoder weights and sibling `tokenizer/`
files.

Checkpoint architecture `fafa-aligned-pair-cls-v12` records person-to-query
and person-to-scene target binding. Start the SigLIP 2 configuration from
scratch and build its scene cache in `cache/scene-siglip2`. The original
CLIP v12 configuration can load its own checkpoint and caches for comparison.
Use the source revision of each earlier architecture for its original retrieval.

Saved rankings with compatible `subject_mean` evidence remain usable for CPU
replay and calibration under schemas 4 through 6. Schema 6 records the effective
context logit center and scale. Replay uses the original assignments,
raw B/C/H and provenance. Changing the crop acceptance threshold or ownership
weights requires fresh retrieval. An export records the ownership background
in `score_config.ownership_background_logit`. Older exports without that field
used the acceptance threshold for the posterior as well. Their stored scores
can still be replayed. Refresh validation before using a historical selection
with a nonzero ownership background for retrieval.

Exact resume requires the current architecture and a complete `last.pt` with
optimizer, RNG and progress. Source, configuration, inputs and runtime must
match the interrupted run. See the [run guide](proposed_runs.md) for both workflows.
